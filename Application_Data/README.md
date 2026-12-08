# Application datasets

Set `RUN_MODE = "application"` in [bdr_settings.py](../bdr_settings.py). The supplied datasets are:

| `APPLICATIONS` value | Response setting | Input/response files | Rows | Input columns |
| --- | --- | --- | --- | --- |
| `"elliptical_pde"` | `ELLIPTICAL_OUTPUTS = [1]` | `Elliptical_PDE/X_1.npy`, `Elliptical_PDE/Y_1.npy` | 300 | 100 |
| `"elliptical_pde"` | `ELLIPTICAL_OUTPUTS = [2]` | `Elliptical_PDE/X_2.npy`, `Elliptical_PDE/Y_2.npy` | 300 | 100 |
| `"onera"` | `ONERA_TARGETS = ["lift"]` or `["drag"]` | `Onera M6/onera_m6.csv` | 297 | 50 |

For Onera, the loader uses `x_0` through `x_49` as inputs and the selected `lift` or `drag` column as the response. Derivative columns are not used by these runners.

Example selecting both datasets and all their responses:

```python
RUN_MODE = "application"
APPLICATIONS = ["elliptical_pde", "onera"]
ELLIPTICAL_OUTPUTS = [1, 2]
ONERA_TARGETS = ["lift", "drag"]
APPLICATION_VARIANTS = ["full", "No_W_Selective"]
APPLICATION_VARIANT_DIMENSIONS = None
TRAIN_FRACTION = 0.8
MAX_ROWS = None
```

- `POSTERIOR_DIMENSIONS` and `LAYERS` select the fitted dimensions and depths for every selected response.
- `APPLICATION_VARIANTS` accepts `"full"`, `"No_W_Selective"`, and `"No_W"`. Known-W models require simulated truth and are available in simulation mode.
- `MAX_ROWS = None` uses all rows. An integer of at least 8 caps the shuffled dataset before splitting. `SAMPLE_SIZE` applies only to simulations.
- At `TRAIN_FRACTION = 0.8`, each full PDE dataset gives 240 training and 60 test observations; Onera gives 237 training and 60 test observations.
- Set a kernel separately for each dataset in `APPLICATION_KERNELS`; see the [four valid kernel names](<../Covariance Functions/README.md>).

From the project root, run `python3 Run_Example/run_one_case.py --mode application`. Results go under `application_outputs/`; each model's `data.pkl` contains its actual training/test arrays.
