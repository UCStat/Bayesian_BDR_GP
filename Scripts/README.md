# Experiment runners

Both scripts read [bdr_settings.py](../bdr_settings.py). Explicit command-line arguments override settings for that invocation. The usual entry point is `python3 Run_Example/run_one_case.py` from the project root.

To list every supported command-line option:

```bash
python3 Scripts/run_simulation.py --help
python3 Scripts/run_application.py --help
```

| Selection | Simulation option | Application option |
| --- | --- | --- |
| Dataset | `--data-cases case1 case2` | `--applications elliptical_pde onera` |
| True simulation dimension | `--data-dimensions 1 2` | Selected from the supplied data. |
| Dataset size | `--sample-size 350` | `--max-rows 30` optionally caps existing rows. |
| Response | Provided by the generator. | `--elliptical-outputs 1 2`, `--onera-targets lift drag` |
| Fitted dimension | `--posterior-dimensions 1 2 3` | The same option. |
| Depth | `--layers 1 2 3` | The same option. |
| W variants | `--w-variants full W_Known No_W_Selective No_W` | `--variants full No_W_Selective No_W` |
| Kernel | `--kernel-type` with a [supported name](<../Covariance Functions/README.md>). | Set each dataset's value in `APPLICATION_KERNELS`. |

Known-W simulation combinations with fitted D different from true D are skipped. Optional `--variant-dimensions full=1,2,3 No_W_Selective=1,10` overrides the shared dimension list for the named variants.

Shared sampling options include `--n-chains`, `--n-iterations`, `--burn-in`, `--thin`, `--seed`, and `--train-fraction`. Retained states per chain are `(n_iterations // thin) - burn_in`.

| Optional control | Choices |
| --- | --- |
| M/V backend | `--mv-sampler rstiefel` or `--mv-sampler python` |
| W gradients | `--use-tf-gradients` or `--no-use-tf-gradients` |
| Preprocessing | `--standardize-x` / `--no-standardize-x`, `--standardize-y` / `--no-standardize-y` |
| Parallel models | `--parallel` / `--no-parallel`, with `--max-workers` and `--threads-per-worker` |
| `Metric_replicate` boxplots | `--metric-plots` / `--no-metric-plots` |
| Metric PDF tables | `--metric-tables` / `--no-metric-tables` |
| Parameter/prediction figures | `--no-plots` to skip; `--plots` to enable |
| Parameter PKLs | `--no-save-samples` to skip; `--save-samples` to enable |
| Failure handling | `--continue-on-error` to continue remaining models |

Lambda uses coordinate-wise slice sampling automatically. Slice tuning and prior values are set in `bdr_settings.py`.

`--output-dir` can select a custom result directory. With the configured default output root, runs are grouped by specifications and timestamp. Per-model `config_used*.json` records the resolved configuration; `run_*.log` and `error*.json` identify failures.
