# A Fully Bayesian Framework for Built-in Input Dimension Reduction for Gaussian Process Modeling

Run GP-BDR and two-/three-layer DGP-BDR models for simulation studies and application data.
Choose the data, model, sampling settings, and saved reports in **[bdr_settings.py](bdr_settings.py)**.

For a brief setup and run guide, see [QUICKSTART.md](QUICKSTART.md).

The top level contains `bdr_settings.py`, `requirements.txt`, `QUICKSTART.md`, and this README. Shared helpers are in `Core/`; prediction, metric, and plotting implementations are in `Metrics and Plots/`.

## Setup

Activate your intended Python or Conda environment. Run the following commands from the directory containing `bdr_settings.py`. R and `Rscript` must be available in your terminal.

```bash
Rscript -e 'install.packages(c("rstiefel", "coda"), repos="https://cloud.r-project.org")'
python3 -m pip install -r requirements.txt
```

The `rstiefel` package provides matrix sampling and `coda` provides parameter diagnostics. Python accesses R through `rpy2`.
TensorFlow is optional: set `USE_TF_GRADIENTS = False` to use NumPy gradients for W.

## Run an experiment

Edit `bdr_settings.py`, preview the selected command, then start the experiment:

```bash
python3 Run_Example/run_one_case.py --dry-run
python3 Run_Example/run_one_case.py
```

The same command launches either mode according to `RUN_MODE`. Command-line arguments can override settings for an individual run, for example:

```bash
python3 Run_Example/run_one_case.py --mode application
```

## Simulation settings

For example, a one-layer model with a one-dimensional true and fitted subspace:

```python
RUN_MODE = "simulation"
DATA_CASES = ["case1"]
DATA_DIMENSIONS = [1]
SAMPLE_SIZE = 350
TRAIN_FRACTION = 0.8
POSTERIOR_DIMENSIONS = [1]
LAYERS = [1]
W_VARIANTS = ["full"]
VARIANT_DIMENSIONS = None
KERNEL_TYPE = "isotropic_squared_exponential"
```

- `DATA_CASES` selects `case1`, `case2`, or both. `DATA_DIMENSIONS` selects the generator's true subspace dimension: 1 or 2.
- `SAMPLE_SIZE` is the total generated dataset size. With 350 observations and `TRAIN_FRACTION = 0.8`, 280 are used for training and 70 for testing.
- `POSTERIOR_DIMENSIONS` selects the fitted dimension D. It can differ from the generator's true dimension, subject to D not exceeding the number of input columns.
- `LAYERS` selects 1, 2, or 3 layers. Lists such as `[1, 2, 3]` run multiple models.
- Isotropic kernels use one shared output lengthscale. Separable kernels use one output lengthscale per fitted input dimension. Squared-exponential and Matérn-3/2 kernels are supported.

Use one of these exact kernel names for `KERNEL_TYPE` or for each value in `APPLICATION_KERNELS`:

| Kernel name | Family | Outer GP lengthscales |
| --- | --- | --- |
| `isotropic_squared_exponential` | Squared-exponential | One shared lengthscale |
| `separable_squared_exponential` | Squared-exponential | D lengthscales |
| `isotropic_matern32` | Matérn 3/2 | One shared lengthscale |
| `separable_matern32` | Matérn 3/2 | D lengthscales |

The main variants are `full` (sample W), `No_W_Selective` (use the first D input columns without a learned projection), and `W_Known` (fix W to the simulated truth). `W_Known` requires matching true and fitted dimensions. `No_W` uses all original input columns.

Leave `VARIANT_DIMENSIONS = None` to use `POSTERIOR_DIMENSIONS` for the selected variants. A mapping such as `["full=1,2,3", "No_W_Selective=1,10", "W_Known=1"]` overrides the dimensions for each named variant.

## Application settings

For example, to fit the first Elliptical PDE output:

```python
RUN_MODE = "application"
APPLICATIONS = ["elliptical_pde"]
ELLIPTICAL_OUTPUTS = [1]
APPLICATION_VARIANTS = ["full"]
APPLICATION_VARIANT_DIMENSIONS = None
APPLICATION_KERNELS = {
    "elliptical_pde": "separable_matern32",
    "onera": "separable_squared_exponential",
}
```

Use `APPLICATIONS = ["onera"]` with `ONERA_TARGETS = ["lift"]`, `["drag"]`, or both for Onera data. `ELLIPTICAL_OUTPUTS` accepts `[1]`, `[2]`, or `[1, 2]`.
Each dataset can use a different kernel; choose its value in `APPLICATION_KERNELS` from the four names listed above.

Applications share `POSTERIOR_DIMENSIONS`, `LAYERS`, `TRAIN_FRACTION`, and the sampling controls. They use the existing datasets in `Application_Data/`; `SAMPLE_SIZE` applies only to simulations. `MAX_ROWS = None` uses all available rows, while an integer limits the dataset before splitting.

`APPLICATION_VARIANTS` accepts `"full"`, `"No_W_Selective"`, and `"No_W"`, individually or together in a list. `W_Known` is available only for simulations. `APPLICATION_VARIANT_DIMENSIONS` provides the same per-variant dimension overrides as the simulation setting.

## Sampling and preprocessing

Set `N_CHAINS`, `N_ITERATIONS`, `BURN_IN`, and `THIN` in `bdr_settings.py`. The number of retained draws per chain is:

```text
(N_ITERATIONS // THIN) - BURN_IN
```

Here, `BURN_IN` counts thinned states to discard. For example, 2,000 iterations, thinning 1, and burn-in 500 retain 1,500 draws per chain.

- **W:** HMC controls are `HMC_STEP_SIZE`, `HMC_STEPS`, and `HMC_SAMPLES`. `USE_TF_GRADIENTS` selects the gradient implementation.
- **Lambda:** coordinate-wise slice sampling is automatic. Set its width and limits with `LAMBDA_SLICE_WIDTH`, `LAMBDA_SLICE_MAX_STEPS_OUT`, and `LAMBDA_SLICE_MAX_SHRINK`. See [lambda_slice_sampling.py](<Parameter Sampler/lambda_slice_sampling.py>) for the implementation.
- **M and V:** set `MV_SAMPLER` to `"rstiefel"` for the R backend or `"python"` for the Python implementation.
- **Latent layers:** Q and R use elliptical slice sampling. `SAMPLE_TAU2_Q`, `SAMPLE_G_Q`, and the corresponding R switches control latent variance/nugget updates. Setting a switch to `False` fixes that parameter at its corresponding `_INIT` value.
- **Initial values and priors:** edit the scalar starts, prior parameters, and `INITIAL_VALUES_BY_MODEL` profiles. Profiles are keyed by `(layer, D)`; `None` entries use automatic initialization. Full-model automatic W starts are random matrix-Langevin draws for every dimension and layer in both simulation and application runs.
- **Standardization:** `STANDARDIZE_X` and `STANDARDIZE_Y` independently enable training-set standardization. Predictions and response metrics are reported in the original response units.

See the [parameter guide](<Parameter Sampler/README.md>) for accepted tuning values, initial matrix shapes, and the active sampler files. The [Gibbs guide](<Gibbs Sampling/README.md>) shows how to fix latent variances/nuggets while continuing Q/R updates.

## Parallel execution

```python
PARALLEL = True
MAX_WORKERS = 3
THREADS_PER_WORKER = 1
```

Parallel execution runs independent model combinations in separate processes. For example, three fitted dimensions and three layer choices give nine models, with up to three running at once under these settings. A single selected model runs sequentially. Chains within each model run sequentially.
`PARALLEL` accepts `True`/`False`; `MAX_WORKERS` and `THREADS_PER_WORKER` are positive integers.




## Results

`simulation_outputs/` and `application_outputs/` are created only when experiments run.
Default results are grouped by model specifications and run timestamp. Inside each batch, every model has its own folder containing:

```text
samples/parameters_chainN.pkl  # N = 1, ..., N_CHAINS
time/                         # All-iteration and retained parameter-update times
predictive/                   # Shared conditional predictions, saved once per chain
data.pkl                      # Exact training/test data
Gauss_Approx_Performance_Metrics/
Metric_replicate/
Metrics_Cal/
Results_Prediction_plots/
Parameters Plots and Summaries/
```

The separate folders above hold generated results; the source implementations for metrics, prediction figures, and parameter diagnostics are together in `Metrics and Plots/`.

| Results folder | Approach |
| --- | --- |
| `Gauss_Approx_Performance_Metrics` | Gaussian approximation using posterior-averaged means and total predictive covariance. |
| `Metrics_Cal` | Combines retained conditional predictive distributions as a predictive mixture. |
| `Metric_replicate` | Draw-level metrics, with CP and ALCI calculated from pooled predictive-response intervals. |

For DGP predictions, latent conditional means feed the next GP layer at each retained draw. All three metric approaches share the resulting outer response means and covariances; the Gaussian approximation combines these across draws.

Metric folders contain `metrics_values.pkl`, a `table/` folder with CSV/PDF values, and a `plot/` folder. Batch tables compare models separately for each chain and method. Prediction figures and their saved values are in `Results_Prediction_plots/`.
`PERFORMANCE_INTERVAL` sets the interval level, for example `0.95`. `MIXTURE_POINT_PREDICTION` accepts `"median"` or `"mean"`. See the [metric guide](<Metrics and Plots/README.md>) for each method's aggregation and exact saved filenames.

Parameter diagnostics are generated by `Metrics and Plots/parameter_reports.py` and include trace, ACF, histogram, and density plots, plus per-chain CSV/PDF/TeX summaries with recorded MH/HMC acceptance rates. Q/R entries are excluded from parameter plots; their ESS update times are included. Projection diagnostics use a compact selection; set `DIAGNOSTIC_PROJECTION_ROWS/COLUMNS = None` for all unique entries.

Plot names identify the case and actual training size. Comparisons use names such as `c1a_rmse_280.pdf` and `c1a_rmse_280_l1.pdf`; model-specific diagnostics use names such as `c1a_GP_BDR_1_W_1_1_traceplot_280.pdf`, `c1a_GP_BDR_1_g_acf_280.pdf`, and `c1a_DGP_2_layer_1_lambda_time_density_280.pdf`. Application filenames include the target, such as `conera_drag` or `cpde_Y_1`. See the [plotting guide](<Metrics and Plots/README.md>) for the complete naming rules.

### Saving controls

Each saving switch accepts `True` or `False`.

| Setting | Controls |
| --- | --- |
| `SAVE_PLOTS` | Parameter and prediction figures. |
| `SAVE_METRIC_PLOTS` | `Metric_replicate` boxplots, independently of `SAVE_PLOTS`. |
| `SAVE_METRIC_TABLES` | Performance metric PDF tables; CSV values are still saved. |
| `SAVE_TIMING_PLOTS` | Sampling-time figures when parameter plotting is enabled. |
| `SAVE_DIAGNOSTIC_TABLES` | Parameter diagnostic tables. |
| `SAVE_SAMPLES` | Parameter sample PKL files. |
| `SAVE_PREDICTIVE_COMPONENTS` | Shared conditional predictive components for later analysis. |

## Comparisons across models

`RESULTS_PLOT_AUTO = True` generates comparative RMSPE, MLPPD, and CRPS boxplots after every selected model for a case has completed layers 1, 2, and 3 in the same batch. Set `LAYERS = [1, 2, 3]` and choose the dimensions/variants to compare. `RESULTS_PLOT_CHAIN = 1` selects chain 1. `RESULTS_PLOT_OUTPUT_DIR` defaults to `Results_Plot/`, outside the simulation/application output folders.

For models completed in separate runs, combine their saved `Metric_replicate/metrics_values.pkl` files with:

```bash
python3 "Metrics and Plots/results_plot.py" --case case1a --training-size 280 --chain 1
```

The manual command combines all available saved model dimensions and variants for that case/training size, even if the last batch used a smaller selection in `bdr_settings.py`. Use explicit selections when needed, for example `--dimensions 1 2 3 --variants full`; any missing requested model keeps the comparison pending. For applications, use `--case caseOnera --target lift` or `--case casepde --target Y_1`, with the actual saved training size.

Each complete comparison saves a separate plot for each layer and a grouped plot with the legend Standard GP, 2-layer DGP, and 3-layer DGP. Output includes PDF/PNG figures, the exact plotted arrays in `plot_values.pkl`, and `sources.csv`. Incomplete comparisons save `status.json` listing missing models and generate no figures. The batch's `results_plot.json` links to the comparison outputs.

## Folder guides

| Folder | User information |
| --- | --- |
| [Run_Example](Run_Example/README.md) | Launcher commands, mode selection, and command previews. |
| [Scripts](Scripts/README.md) | Direct runner arguments and valid data/model options. |
| [Data Generation](<Data Generation/README.md>) | The four case/dimension combinations, input designs, and train/test sizes. |
| [Application_Data](Application_Data/README.md) | PDE/Onera filenames, dataset dimensions, and response selectors. |
| [Covariance Functions](<Covariance Functions/README.md>) | Exact kernel names and lengthscale counts. |
| [Parameter Sampler](<Parameter Sampler/README.md>) | Active update functions, backend choices, tuning, priors, and initial shapes. |
| [Gibbs Sampling](<Gibbs Sampling/README.md>) | Layer structure, W variants, and fixed latent-hyperparameter examples. |
| [Multichain](Multichain/README.md) | Retained counts, parallel limits, chain files, and worker logs. |
| [Metrics and Plots](<Metrics and Plots/README.md>) | Predictive approaches, metric/prediction files, parameter diagnostics, timing labels, and R/coda settings. |
| [Core](Core/README.md) | Shared helper files, preprocessing switches, and storage responsibilities. |


## Citation


```bibtex
@article{gyamfi2026bdr,
  title   = {A Fully Bayesian Framework for Built-in Input Dimension Reduction for Gaussian Process Modeling},
  author  = {Gyamfi, Eric Herrison and Kang, Emily L. and Konomi, Bledar A. and Lin, Guang},
  journal = {Journal on Uncertainty Quantification},
  year    = {2026},
  note    = {Under Review}
}
```
