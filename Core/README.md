# Shared helpers

These modules are used by the experiment runners. Set their user-facing options in [bdr_settings.py](../bdr_settings.py).

| File | What it handles | Related settings or output |
| --- | --- | --- |
| `experiment_config.py` | Settings, initial-value validation, and arguments for each model. | `INITIAL_VALUES_BY_MODEL`, scalar starts, and latent sampling switches. |
| `experiment_parallel.py` | Separate worker processes, settings snapshots, and job status. | `PARALLEL`, `MAX_WORKERS`, `THREADS_PER_WORKER`, `CONTINUE_ON_ERROR`. |
| `run_multichains.py` | Dispatch to the selected dimension, layer, and W variant. | `POSTERIOR_DIMENSIONS`, `LAYERS`, and variant selections. |
| `data_standardization.py` | Training-set centering/scaling and restoration of response units. | `STANDARDIZE_X`, `STANDARDIZE_Y`; `data_standardization.json`. |
| `gp_numerics.py` | Covariance regularization and Gaussian draws. | `GP_NUMERICAL_JITTER`, a nonnegative diagonal regularizer separate from the model nugget g. |
| `kernel_parameters.py`, `bic_parameters.py` | Lengthscale dimensions and parameter-count helpers. | The selected kernel, fitted dimension, and model depth. |
| `sampling_timing.py` | Individual parameter-update durations, their per-iteration sum, and actual MH/HMC acceptance counts. | `time/timing_chainN.pkl`, with `iterations`/`retained` times in seconds and an `acceptance` section of accepted/proposed counts. |
| `posterior_storage.py`, `release_io.py` | PKL, JSON, and CSV storage. | `samples/parameters_chainN.pkl` and report values. |
| `run_artifacts.py`, `results_formatting.py` | Run names, paths, and numeric formatting. | Model folders and report filenames. |
| `release_pipeline.py` | Predictions, all three metric approaches, and parameter diagnostics. | Report folders inside each completed model run. |

For example, these independent switches standardize X while keeping Y in its supplied units:

```python
STANDARDIZE_X = True
STANDARDIZE_Y = False
```

Both switches accept `True` or `False`. Scaling statistics come from the training set; predictions are restored to the original response units when Y is standardized.

Start experiments from the project root with `python3 Run_Example/run_one_case.py`. See the [main guide](../README.md) for complete mode and model choices.
