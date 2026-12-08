"""Run independent experiment combinations in isolated Python processes.

Threads here only supervise child processes. NumPy/TensorFlow/R and all Gibbs
updates execute inside a child's own interpreter, never in these threads.
"""

from argparse import Namespace
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
from run_artifacts import artifact_path
import subprocess
import sys
import threading
import time
import traceback
import types
import uuid


REPO_ROOT = Path(__file__).resolve().parents[1]


def parallel_enabled(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"yes", "no"}:
        return value.strip().lower() == "yes"
    raise ValueError('PARALLEL must be True/False or "Yes"/"No".')


def execution_metadata(args):
    return {
        "parallel_requested": args.parallel,
        "mode": getattr(args, "execution_mode", "sequential"),
        "workers": getattr(args, "execution_workers", 1),
        "threads_per_worker": args.threads_per_worker if getattr(args, "execution_mode", "") == "parallel" else None,
        "process_id": os.getpid(),
        "settings_snapshot": getattr(args, "settings_snapshot", None),
    }


def seed_r_for_model(args, *, full):
    """Make R draws independent of worker scheduling and previous models."""
    if full and args.mv_sampler == "rstiefel":
        import rpy2.robjects as ro

        seed = int(args.seed) % (2**31 - 1)
        ro.r["set.seed"](seed)


def _write_json(path, payload):
    path = artifact_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def failed_job(job, error, trace=""):
    outcome = {"status": "failed", "error": error, "traceback": trace}
    _write_json(Path(job["output_dir"]) / "error.json", outcome)
    return outcome


def _child_environment(threads):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        env[name] = str(threads)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    return env


class BatchExecutionError(RuntimeError):
    pass


def run_job_batch(args, jobs, run_serial, on_result, *, worker_script=None):
    """Schedule a bounded number of complete model combinations.

    Only the caller's on_result callback writes aggregate reports. Every child
    has a distinct run directory and log. Fail-fast cancels queued work and
    terminates this batch's own running processes; continue-on-error preserves
    successes and schedules the remaining combinations.
    """
    # Repeated selections must not make workers write to the same run folder.
    unique = {}
    for job in jobs:
        unique.setdefault(str(Path(job["output_dir"]).resolve()), job)
    jobs = list(unique.values())
    runnable = [job for job in jobs if not job.get("skip_reason")]
    workers = min(args.max_workers, len(runnable)) if runnable else 0
    parallel = args.parallel and workers > 1
    args.execution_mode = "parallel" if parallel else "sequential"
    args.execution_workers = workers if parallel else (1 if runnable else 0)

    import bdr_settings as settings
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    batch_dir = args.output_dir / ".batches" / batch_id
    snapshot = batch_dir / "settings_snapshot.py"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(Path(settings.__file__).read_text(), encoding="utf-8")
    args.settings_snapshot = str(snapshot)
    manifest = {**execution_metadata(args), "jobs": [], "job_count": len(jobs)}
    manifest_path = batch_dir / "execution_summary.json"

    def received(job, outcome):
        manifest["jobs"].append({
            "index": job["index"], "output_dir": job["output_dir"],
            "selection": job["selection"], "status": outcome["status"],
            "error": outcome.get("error"), "worker_pid": outcome.get("worker_pid"),
            "started_at": outcome.get("started_at"), "finished_at": outcome.get("finished_at"),
        })
        _write_json(manifest_path, manifest)
        on_result(job, outcome)

    for job in jobs:
        if job.get("skip_reason"):
            _write_json(Path(job["output_dir"]) / "skipped.json", {"reason": job["skip_reason"], "status": "skipped"})
            received(job, {"status": "skipped", "error": job["skip_reason"]})
    print(f"Execution: {args.execution_mode}; {len(runnable)} model combinations; "
          f"{args.execution_workers} worker(s). Chains within each model remain sequential.", flush=True)
    _write_json(manifest_path, manifest)
    if not parallel:
        for job in runnable:
            start = time.time()
            outcome = run_serial(args, job)
            outcome.update(worker_pid=os.getpid(), started_at=start, finished_at=time.time())
            received(job, outcome)
            if outcome["status"] == "failed" and not args.continue_on_error:
                raise BatchExecutionError(outcome["error"])
        return

    script = Path(worker_script) if worker_script else Path(__file__).resolve()
    processes = {}
    lock = threading.Lock()
    stopping = threading.Event()
    environment = _child_environment(args.threads_per_worker)

    def run_child(job):
        directory = Path(job["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        job_file = batch_dir / f"job_{job['index']:05d}.json"
        result_file = batch_dir / f"result_{job['index']:05d}.json"
        _write_json(job_file, {
            "arguments": vars(args), "job": job, "result_file": str(result_file),
            "settings_snapshot": str(snapshot), "settings_source": settings.__file__,
        })
        log_path = artifact_path(directory / "run.log")
        print(f"Starting {directory.name}; log: {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            with lock:
                if stopping.is_set():
                    return {"status": "cancelled", "error": "Cancelled after another model failed."}
                process = subprocess.Popen(
                    [sys.executable, str(script), "--job-file", str(job_file)],
                    cwd=REPO_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                )
                processes[job["index"]] = process
            code = process.wait()
            with lock:
                processes.pop(job["index"], None)
        if stopping.is_set() and code != 0:
            return {"status": "cancelled", "error": "Cancelled after another model failed."}
        if code != 0 or not result_file.exists():
            return failed_job(job, f"Worker exited with code {code}. See {log_path}.")
        try:
            return json.loads(result_file.read_text())
        except (OSError, ValueError) as exc:
            return failed_job(job, f"Cannot read worker result: {exc}. See {log_path}.")

    def stop_children():
        stopping.set()
        with lock:
            active = list(processes.values())
        for process in active:
            if process.poll() is None:
                process.terminate()
        for process in active:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {}
    remaining = iter(runnable)
    try:
        for _ in range(workers):
            job = next(remaining)
            pending[pool.submit(run_child, job)] = job
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            completed = []
            for future in done:
                job = pending.pop(future)
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = failed_job(job, str(exc), traceback.format_exc())
                received(job, outcome)
                completed.append((job, outcome))
                print(f"{outcome['status'].upper()}: {Path(job['output_dir']).name}", flush=True)
            failure = next((outcome for _, outcome in completed if outcome["status"] == "failed"), None)
            if failure and not args.continue_on_error:
                stop_children()
                for future, job in pending.items():
                    if future.cancel():
                        outcome = {"status": "cancelled", "error": "Cancelled after another model failed."}
                    else:
                        try:
                            outcome = future.result()
                        except Exception as exc:
                            outcome = failed_job(job, str(exc), traceback.format_exc())
                    received(job, outcome)
                raise BatchExecutionError(failure["error"])
            for _ in completed:
                job = next(remaining, None)
                if job is not None:
                    pending[pool.submit(run_child, job)] = job
    except BaseException:
        stop_children()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _worker_main(job_file):
    payload = json.loads(Path(job_file).read_text())
    job = payload["job"]
    started = time.time()
    try:
        # Freeze each batch's settings even if the editable file changes while
        # its jobs are running. Keep __file__ at the original repository path.
        source = payload["settings_source"]
        module = types.ModuleType("bdr_settings")
        module.__file__ = source
        sys.modules["bdr_settings"] = module
        exec(compile(Path(payload["settings_snapshot"]).read_text(), source, "exec"), module.__dict__)
        sys.path.insert(0, str(REPO_ROOT / "Scripts"))
        runner = importlib.import_module("run_" + job["mode"])
        args = Namespace(**payload["arguments"])
        args.output_dir = Path(args.output_dir)
        started = time.time()
        outcome = runner.run_job(args, job)
    except BaseException as exc:
        outcome = failed_job(job, str(exc), traceback.format_exc())
    outcome.update(worker_pid=os.getpid(), started_at=started, finished_at=time.time())
    _write_json(payload["result_file"], outcome)
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-file", type=Path, required=True)
    raise SystemExit(_worker_main(parser.parse_args().job_file))
