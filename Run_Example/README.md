# Run an experiment

Edit [bdr_settings.py](../bdr_settings.py), then run these commands from the project root using the Python environment containing the dependencies:

```bash
python3 Run_Example/run_one_case.py --dry-run
python3 Run_Example/run_one_case.py
```

`--dry-run` prints the command without sampling. `RUN_MODE` accepts `"simulation"` or `"application"`; the same launcher handles both.

Override the mode for one invocation:

```bash
python3 Run_Example/run_one_case.py --mode simulation
python3 Run_Example/run_one_case.py --mode application
```

Other arguments are passed to the selected runner and override its settings for that invocation. For example, to select two fitted dimensions and two depths:

```bash
python3 Run_Example/run_one_case.py --mode simulation --posterior-dimensions 1 2 --layers 1 2 --dry-run
```

| What to select | Simulation setting | Application setting |
| --- | --- | --- |
| Data | `DATA_CASES`, `DATA_DIMENSIONS`, `SAMPLE_SIZE` | `APPLICATIONS`, `ELLIPTICAL_OUTPUTS`, `ONERA_TARGETS`, `MAX_ROWS` |
| Model variants | `W_VARIANTS`, `VARIANT_DIMENSIONS` | `APPLICATION_VARIANTS`, `APPLICATION_VARIANT_DIMENSIONS` |
| Kernels | `KERNEL_TYPE` | `APPLICATION_KERNELS` |
| Shared controls | `POSTERIOR_DIMENSIONS`, `LAYERS`, `TRAIN_FRACTION`, MCMC controls | The same settings. |

Default result roots are `simulation_outputs/` and `application_outputs/`. Parallel runs print each model's `run_*.log` path. See [runner options](../Scripts/README.md) for direct commands and [the main guide](../README.md) for setup and saved results.
