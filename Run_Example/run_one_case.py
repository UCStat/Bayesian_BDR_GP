#!/usr/bin/env python3
"""Launch the experiment configured in the repository's bdr_settings.py."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
for folder in (REPO_ROOT, REPO_ROOT / "Core"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import bdr_settings as settings
# Compatibility exports for the existing verification scripts; values live in
# bdr_settings.py and are not configured separately here.
from bdr_settings import (
    DATA_CASES, DATA_DIMENSIONS, KERNEL_TYPE, LAYERS, W_VARIANTS,
)
from experiment_parallel import parallel_enabled

VARIANT_DIMENSIONS = getattr(settings, "VARIANT_DIMENSIONS", None)

RUN_SIMULATION = REPO_ROOT / "Scripts" / "run_simulation.py"


def extend_values(command, option, values):
    command.extend([option, *(str(value) for value in values)])


def build_command(mode=None, extra_args=()):
    """Both runners read bdr_settings; extra CLI arguments override defaults."""
    mode = settings.RUN_MODE if mode is None else mode
    if mode not in {"simulation", "application"}:
        raise ValueError('RUN_MODE must be "simulation" or "application" in bdr_settings.py.')
    runner = REPO_ROOT / "Scripts" / f"run_{mode}.py"
    command = [sys.executable, str(runner)]
    for option, value in {
        "--n-chains": settings.N_CHAINS, "--n-iterations": settings.N_ITERATIONS,
        "--burn-in": settings.BURN_IN, "--thin": settings.THIN,
        "--seed": settings.SEED, "--train-fraction": settings.TRAIN_FRACTION,
        "--mv-sampler": settings.MV_SAMPLER,
        "--max-workers": getattr(settings, "MAX_WORKERS", 2),
        "--threads-per-worker": getattr(settings, "THREADS_PER_WORKER", 1),
    }.items():
        command.extend([option, str(value)])
    extend_values(command, "--posterior-dimensions", settings.POSTERIOR_DIMENSIONS)
    extend_values(command, "--layers", settings.LAYERS)
    if mode == "simulation":
        command.extend(["--sample-size", str(settings.SAMPLE_SIZE), "--kernel-type", settings.KERNEL_TYPE])
        extend_values(command, "--data-cases", settings.DATA_CASES)
        extend_values(command, "--data-dimensions", settings.DATA_DIMENSIONS)
        if not any(item.split("=", 1)[0] == "--include-w-variants" for item in extra_args):
            extend_values(command, "--w-variants", settings.W_VARIANTS)
        dimensions = getattr(settings, "VARIANT_DIMENSIONS", None)
        output = settings.SIMULATION_OUTPUT_DIR
    else:
        from experiment_config import runner_defaults

        defaults = runner_defaults(application=True)
        extend_values(command, "--applications", defaults["applications"])
        extend_values(command, "--elliptical-outputs", defaults["elliptical_outputs"])
        extend_values(command, "--onera-targets", defaults["onera_targets"])
        extend_values(command, "--variants", defaults["variants"])
        if settings.MAX_ROWS is not None:
            command.extend(["--max-rows", str(settings.MAX_ROWS)])
        dimensions = defaults["variant_dimensions"]
        output = settings.APPLICATION_OUTPUT_DIR
    override_names = {item.split("=", 1)[0] for item in extra_args}
    dimension_overrides = {"--posterior-dimensions", "--dimensions", "--w-variants", "--variants", "--include-w-variants"}
    if dimensions and not override_names & (dimension_overrides | {"--variant-dimensions"}):
        extend_values(command, "--variant-dimensions", dimensions)
    if settings.RSTIEFEL_RSCOL is not None:
        command.extend(["--rstiefel-rscol", str(settings.RSTIEFEL_RSCOL)])
    command.append("--use-tf-gradients" if settings.USE_TF_GRADIENTS else "--no-use-tf-gradients")
    command.append("--parallel" if parallel_enabled(getattr(settings, "PARALLEL", False)) else "--no-parallel")
    command.append("--metric-plots" if getattr(settings, "SAVE_METRIC_PLOTS", True) else "--no-metric-plots")
    command.append("--metric-tables" if getattr(settings, "SAVE_METRIC_TABLES", True) else "--no-metric-tables")
    if settings.PREDICTIVE_SEED is not None:
        command.extend(["--predictive-seed", str(settings.PREDICTIVE_SEED)])
    command.extend(["--output-dir", str(output)])
    return [*command, *extra_args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["simulation", "application"], default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print the runner command without sampling.")
    args, extra_args = parser.parse_known_args()
    command = build_command(args.mode, extra_args)
    print(f"Settings: {settings.__file__}", flush=True)
    print(f"Running: {' '.join(shlex.quote(argument) for argument in command)}", flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(command, cwd=REPO_ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
