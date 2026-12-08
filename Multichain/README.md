# Multiple chains

Set these controls in [bdr_settings.py](../bdr_settings.py):

| Setting | Valid choice | Meaning |
| --- | --- | --- |
| `N_CHAINS` | Positive integer. | Chains run for every model. |
| `N_ITERATIONS` | Integer greater than 1. | Sampling iterations per chain. |
| `THIN` | Positive integer. | Keep every THIN-th state before discarding burn-in. |
| `BURN_IN` | Nonnegative integer leaving at least one retained state. | Number of thinned states discarded. |
| `PARALLEL` | `True` or `False` (also `"Yes"`/`"No"`). | Run independent model combinations concurrently. |
| `MAX_WORKERS` | Positive integer. | Maximum concurrent model processes. |
| `THREADS_PER_WORKER` | Positive integer. | Numerical-library thread limit per parallel worker. |
| `CONTINUE_ON_ERROR` | `True` or `False`. | Continue remaining models or stop the batch after a failure. |

For example:

```python
N_CHAINS = 3
N_ITERATIONS = 2000
BURN_IN = 500
THIN = 1
POSTERIOR_DIMENSIONS = [1, 2, 3]
LAYERS = [1, 2, 3]
PARALLEL = True
MAX_WORKERS = 3
THREADS_PER_WORKER = 1
```

For one dataset and the full variant, this selects nine models with up to three running concurrently. Each model runs its three chains sequentially. One selected model uses sequential execution even when `PARALLEL = True`.

Each chain retains `(N_ITERATIONS // THIN) - BURN_IN` states: 1,500 in the example. On completing chain N, the runner saves `samples/parameters_chainN.pkl` when `SAVE_SAMPLES = True`, and `time/timing_chainN.pkl`, before calculating predictive reports.

Timing files contain `iterations` for all updates and `retained` aligned with the saved parameter states. Durations are in seconds; `parameter_total_seconds` sums the individual parameter-update times for that iteration.

For parallel runs, inspect each model's `run_*.log`. The batch's `.batches/<id>/execution_summary.json` records job status, worker process IDs, start/end times, and output directories. `settings_snapshot.py` records the settings used by its workers.

Run `python3 Run_Example/run_one_case.py` from the project root. Model/chain dispatch lives in `multichain_sampler_D1.py`, `multichain_sampler_Dgeneral.py`, and the three `multichain_sampler_L*_variants.py` files.
