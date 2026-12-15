"""Measure full-model Gibbs updates without changing their random draws."""

import csv
from contextvars import ContextVar
from pathlib import Path
from run_artifacts import artifact_path
import time

import numpy as np


TIME_COLUMNS = ("lambda_seconds", "iteration_seconds", "elapsed_seconds", "parameter_total_seconds")
PARAMETERS = (
    "M", "V", "W", "tau2_y", "g_y", "theta_y",
    "tau2_q", "g_q", "theta_q", "Q", "tau2_r", "g_r", "theta_r", "R", "joint_y",
)
PARAMETER_TIME_COLUMNS = tuple(f"{parameter}_seconds" for parameter in PARAMETERS)
ALL_TIME_COLUMNS = TIME_COLUMNS + PARAMETER_TIME_COLUMNS
UPDATE_TIME_COLUMNS = ('lambda_seconds', *PARAMETER_TIME_COLUMNS)

_acceptance_context = ContextVar('bdr_acceptance_context', default=None)


def record_acceptance(accepted, *, algorithm='metropolis_hastings'):
    """Record a sampler's actual decision when called through SamplerTiming.

    Standalone sampler calls retain their existing return values and RNG use.
    """
    context = _acceptance_context.get()
    if context is not None:
        recorder, parameter = context
        recorder._record_acceptance(parameter, bool(accepted), algorithm)


def parameter_update_total(data):
    """Sum recorded updates, excluding iteration/cumulative elapsed time.

    NaN marks unmeasured/fixed parameters. A row with no measurements has an
    unknown total (NaN). Old timing records can use this without modification.
    """
    n = len(data['iteration'])
    total = np.zeros(n)
    measured = np.zeros(n,dtype=bool)
    for column in UPDATE_TIME_COLUMNS:
        if column not in data:
            continue
        values = np.asarray(data[column],dtype=float)
        if values.shape != (n,) or np.isinf(values).any() or np.any(values < 0):
            raise ValueError(f'{column} must have {n} nonnegative durations or NaN.')
        finite = np.isfinite(values)
        total += np.where(finite,values,0.)
        measured |= finite
    total[~measured] = np.nan
    return total


def sampling_iteration_seconds(results):
    """Per-iteration summed update times in measured seconds, including burn-in."""
    timings=results.get('chains_timing',[])
    expected=len(results.get('chains_samples',results.get('chains_metrics',timings)))
    if not timings or len(timings)!=expected:
        return []
    values=[]
    for timing in timings:
        data=timing.get('iterations')
        if data is None:
            return []
        seconds=parameter_update_total(data)
        if not seconds.size or not np.isfinite(seconds).all():
            return []
        values.append(seconds)
    return values


def sampling_iteration_minutes(results):
    """Per-iteration summed update times in minutes, including burn-in."""
    return [seconds/60. for seconds in sampling_iteration_seconds(results)]


def sampling_time_summary(results):
    """Each chain's sampling runtime in minutes, including all iterations.

    Prefer the recorded sampling wall runtimes. Legacy results without these
    runtimes can use summed parameter-update durations. The scalar tc_minutes
    is the model sampling total; chain tables use tc_minutes_per_chain.
    """
    timings = results.get('chains_timing',[])
    totals = []
    for timing in timings:
        data = timing.get('iterations')
        if data is None:
            totals.append(None)
            continue
        seconds = parameter_update_total(data)
        totals.append(float(np.sum(seconds)) if seconds.size and np.isfinite(seconds).all() else None)
    expected = len(results.get('chains_samples',results.get('chains_metrics',timings)))
    wall_times = results.get('computation_times')
    if wall_times is not None and np.asarray(wall_times).size:
        wall_times = np.asarray(wall_times,dtype=float)
        if wall_times.ndim != 1 or not np.isfinite(wall_times).all() or np.any(wall_times < 0):
            raise ValueError('computation_times must contain finite nonnegative sampling runtimes.')
        if expected and len(wall_times) != expected:
            raise ValueError('computation_times must contain one sampling runtime per chain.')
        chain_seconds = wall_times.tolist()
        source = 'chain_sampling_wall_seconds'
    else:
        complete = bool(totals) and len(totals)==expected and all(value is not None for value in totals)
        chain_seconds = totals if complete else None
        source = 'summed_parameter_update_seconds' if complete else 'unavailable'
    return {'parameter_sampling_seconds_per_chain':totals,
            'tc_seconds_per_chain':chain_seconds,
            'tc_minutes_per_chain':[value/60. for value in chain_seconds] if chain_seconds is not None else None,
            'tc_seconds':float(np.sum(chain_seconds)) if chain_seconds is not None else None,
            'tc_minutes':float(np.sum(chain_seconds)/60.) if chain_seconds is not None else None,
            'tc_value_source':source,
            'tc_scope':"each chain table reports that chain's sampling runtime over all iterations, including burn-in, divided by 60; model-level tc_minutes sums chain runtimes; prediction, metrics, plotting and diagnostics are recorded separately"}


class SamplerTiming:
    """Keep all iteration times and an aligned view for retained samples.

    Iteration time covers parameter/latent updates, excluding initial setup,
    copying retained arrays, progress printing, predictions, and diagnostics.
    Elapsed time starts at the first iteration and includes intervening work.
    Lambda time covers that iteration's coordinate-wise slice update.
    Other parameter times wrap sampling/estimation calls; repeated coordinate
    calls accumulate into one parameter time. Unmeasured/fixed parameters use
    NaN rather than a fabricated zero. Joint MLE has its own joint_y time.
    """

    def __init__(self, n_iterations, n_saved, *, clock=None):
        self._clock = time.perf_counter if clock is None else clock
        self.iterations = {
            "iteration": np.arange(1, n_iterations + 1, dtype=int),
            **{key: np.zeros(n_iterations) for key in TIME_COLUMNS},
            **{key: np.full(n_iterations, np.nan) for key in PARAMETER_TIME_COLUMNS},
        }
        self.retained = {
            "iteration": np.zeros(n_saved, dtype=int),
            **{key: np.zeros(n_saved) for key in TIME_COLUMNS},
            **{key: np.full(n_saved, np.nan) for key in PARAMETER_TIME_COLUMNS},
        }
        self._sampling_start = None
        self._acceptance_iterations = {}
        self._acceptance_retained = {}
        self._acceptance_algorithms = {}

    def start_iteration(self):
        self._iteration_start = self._clock()
        self._parameter_seconds = {}
        self._lambda_seconds = np.nan
        self._iteration_acceptance = {}
        if self._sampling_start is None:
            self._sampling_start = self._iteration_start

    def start_lambda(self):
        self._lambda_start = self._clock()

    def finish_lambda(self):
        self._lambda_seconds = self._clock() - self._lambda_start

    def call(self, parameter, function, /, *args, **kwargs):
        """Time an update without copying results or changing its random draws."""
        if parameter not in PARAMETERS:
            raise ValueError(f"Unknown timed parameter: {parameter}")
        start = self._clock()
        component = kwargs.pop('_acceptance_component', None)
        label = parameter if component is None else f'{parameter}[{int(component)+1}]'
        token = _acceptance_context.set((self, label))
        try:
            return function(*args, **kwargs)
        finally:
            _acceptance_context.reset(token)
            seconds = self._clock() - start
            self._parameter_seconds[parameter] = self._parameter_seconds.get(parameter, 0.0) + seconds

    def _record_acceptance(self, parameter, accepted, algorithm):
        previous = self._acceptance_algorithms.setdefault(parameter, algorithm)
        if previous != algorithm:
            raise ValueError(f'Mixed acceptance algorithms for {parameter}.')
        counts = self._iteration_acceptance.setdefault(parameter, [0, 0])
        counts[0] += int(accepted)
        counts[1] += 1

    def finish_iteration(self, iteration_idx, retained_idx=None):
        end = self._clock()
        times = {
            "lambda_seconds": self._lambda_seconds,
            "iteration_seconds": end - self._iteration_start,
            "elapsed_seconds": end - self._sampling_start,
            **{f"{parameter}_seconds": self._parameter_seconds.get(parameter, np.nan)
               for parameter in PARAMETERS},
        }
        measured = [times[key] for key in UPDATE_TIME_COLUMNS if np.isfinite(times[key])]
        times['parameter_total_seconds'] = sum(measured) if measured else np.nan
        for key, value in times.items():
            self.iterations[key][iteration_idx] = value
            if retained_idx is not None:
                self.retained[key][retained_idx] = value
        if retained_idx is not None:
            self.retained["iteration"][retained_idx] = iteration_idx + 1
        for parameter, (accepted, proposed) in self._iteration_acceptance.items():
            if parameter not in self._acceptance_iterations:
                self._acceptance_iterations[parameter] = {
                    key: np.zeros(len(self.iterations['iteration']), dtype=int)
                    for key in ('accepted', 'proposed')}
                self._acceptance_retained[parameter] = {
                    key: np.zeros(len(self.retained['iteration']), dtype=int)
                    for key in ('accepted', 'proposed')}
            for key, value in (('accepted', accepted), ('proposed', proposed)):
                self._acceptance_iterations[parameter][key][iteration_idx] = value
                if retained_idx is not None:
                    self._acceptance_retained[parameter][key][retained_idx] = value

    def as_dict(self):
        return {
            "unit": "seconds", "iterations": self.iterations, "retained": self.retained,
            "parameter_time_scope": "sampling_or_estimation_calls; coordinate_calls_summed",
            "unmeasured_parameters": "NaN (blank CSV cells)",
            "parameter_total_scope": "sum of recorded parameter updates including Lambda; excludes iteration/elapsed totals",
            "acceptance": {
                "algorithms": dict(self._acceptance_algorithms),
                "iterations": {"iteration": self.iterations['iteration'],
                               "parameters": self._acceptance_iterations},
                "retained": {"iteration": self.retained['iteration'],
                             "parameters": self._acceptance_retained},
                "definition": "actual accepted/proposed MH or HMC decisions; coordinate labels are one-based; direct/slice/ESS/MLE updates have no MH rate",
            },
        }


def write_sampling_timing(results, output_dir):
    """Save timings separately from parameter diagnostics and posterior tables.

    sample_timing.csv joins each retained timing record to its saved Lambda
    when the model samples Lambda. Comparison variants have no Lambda columns.
    iteration_timing.csv includes discarded and retained iterations, with a
    retained_sample column linking back to the retained posterior array.
    """
    timings = results.get("chains_timing", [])
    if not timings:
        return {}
    chains = results["chains_samples"]
    if len(timings) != len(chains):
        raise ValueError("Timing records must match the number of posterior chains.")
    first_lambdas = chains[0].get("Lambda")
    dimension = np.asarray(first_lambdas).shape[1] if first_lambdas is not None else 0
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    common = ["chain", "iteration", "retained_sample", "lambda_sampler", *ALL_TIME_COLUMNS]
    lambda_columns = [f"lambda_{idx + 1}" for idx in range(dimension)]
    paths = {}
    for name, columns in (("sample_timing", common + lambda_columns), ("iteration_timing", common)):
        path = artifact_path(output_dir / f"{name}.csv")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for timing, chain in zip(timings, chains):
                retained = timing["retained"]
                lambdas = np.asarray(chain["Lambda"]) if "Lambda" in chain else None
                if dimension and (lambdas is None or lambdas.shape != (len(retained["iteration"]), dimension)):
                    raise ValueError("Retained timings must align with the saved Lambda samples.")
                sample_indices = {int(iteration): idx + 1 for idx, iteration in enumerate(retained["iteration"])}
                source = retained if name == "sample_timing" else timing["iterations"]
                data = {**source, 'parameter_total_seconds':parameter_update_total(source)}
                for idx, iteration in enumerate(data["iteration"]):
                    row = {
                        "chain": timing["chain"], "iteration": int(iteration),
                        "retained_sample": sample_indices.get(int(iteration), ""),
                        "lambda_sampler": timing["lambda_sampler"],
                        **{key: float(data[key][idx]) if key in data and np.isfinite(data[key][idx]) else ""
                           for key in ALL_TIME_COLUMNS},
                    }
                    if name == "sample_timing" and dimension:
                        row.update(zip(lambda_columns, lambdas[idx]))
                    writer.writerow(row)
        paths[name + "_csv"] = str(path)
    return paths
