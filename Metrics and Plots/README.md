# Metrics and plots

All three metric approaches run automatically after sampling. Configure their reports in [bdr_settings.py](../bdr_settings.py).

| Source file | Calculation | Results folder inside each model |
| --- | --- | --- |
| `predictive_gauss_approx.py` | One Gaussian prediction per chain from posterior-averaged means and total covariance. | `Gauss_Approx_Performance_Metrics/` |
| `predictive_metrics_cal.py` | Predictive mixture of retained conditional distributions, including simulated test latent states for DGPs. | `Metrics_Cal/` |
| `predictive_replicate.py` | RMSPE/NSME from one sampled response vector per retained draw; CRPS/MLPPD/Score from that draw's conditional Normal. Tables use draw-level medians; CP/ALCI use pooled response intervals. | `Metric_replicate/` |

`training_metrics_cal.py` supplies the training criterion reported as BIC, using the higher-is-better convention. `performance_reporting.py` writes the metric tables and figures.

For the Gaussian approximation, total predictive covariance is the average conditional covariance (denominator `S`) plus the covariance of the conditional means (denominator `S-1`), where `S` is the retained predictive component count for that chain. The predictive variances are the diagonal of this total covariance. At least two retained components are required.

Example report settings:

```python
PERFORMANCE_INTERVAL = 0.95
MIXTURE_POINT_PREDICTION = "median"
PREDICTIVE_SEED = 42
SAVE_METRIC_PLOTS = True
SAVE_METRIC_TABLES = True
SAVE_PREDICTIVE_COMPONENTS = True
```

- `PERFORMANCE_INTERVAL` must lie between 0 and 1 and sets the CP/ALCI interval level and prediction bounds.
- `MIXTURE_POINT_PREDICTION` accepts `"median"` or `"mean"` for the mixture method's point prediction. The Gaussian approximation uses the posterior-averaged mean.
- `PREDICTIVE_SEED` sets predictive simulation randomness; `None` uses the experiment seed.
- `SAVE_METRIC_PLOTS` accepts `True`/`False` and controls only `Metric_replicate` boxplots. `SAVE_METRIC_TABLES` controls PDF tables for all three methods; CSV and PKL metric values are still saved.
- `SAVE_PREDICTIVE_COMPONENTS` controls `predictive/components_chainN.pkl`, containing the shared predictive arrays and training criterion.

Each metric results folder contains:

```text
metrics_values.pkl
table/metrics.csv
table/metrics.pdf              # When SAVE_METRIC_TABLES = True
table/metrics_values.pkl
```

Only `Metric_replicate` also creates RMSPE, MLPPD, and CRPS boxplots, with a box for each chain: black for chain 1, blue for chain 2, and red for chain 3. Model-specific filenames include the case, model, metric, and actual training count, for example `plot/c1a_GP_BDR_1_rmse_280.pdf`, `c1a_GP_BDR_1_mlppd_280.pdf`, and `c1a_GP_BDR_1_crps_280.pdf`. `Gauss_Approx_Performance_Metrics` and `Metrics_Cal` save tables and values without metric plots. Tables and saved values still include all metrics: RMSPE, NSME, CRPS, MLPPD, CP, ALCI, Score, JointLPD, and BIC. CP and ALCI are calculated once per chain from its test-point intervals.

Batch comparisons are saved by method as `table/models_chain1.csv`, `models_chain2.csv`, etc., with matching PKL/PDF files. Use the file for the chain you want to report.

`prediction_plots.py` saves `Results_Prediction_plots/plot/<method>_chainN.pdf` and `plot_values.pkl`. Figures use Actual on x, Predicted on y, blue points/intervals, and an orange dotted diagonal. Set `SAVE_PLOTS = True` to generate them.

Start the complete workflow with `python3 Run_Example/run_one_case.py` from the project root.

## Comparative results outside the run folders

`results_plot.py` reads the retained RMSPE, MLPPD, and CRPS arrays from `Metric_replicate/metrics_values.pkl`. It does not run MCMC or recompute metrics. It creates `Results_Plot/` at the project root, with separate case, application-target, actual-training-size, dataset/kernel, method-selection, and chain directories.

Automatic mode is controlled by `RESULTS_PLOT_AUTO = True` in `bdr_settings.py`. It runs after a simulation/application batch finishes and requires every configured model to have all three layers. A one-layer batch does not produce comparison figures. `RESULTS_PLOT_CHAIN = 1` selects the chain; `RESULTS_PLOT_OUTPUT_DIR` selects the output root. These controls are separate from `SAVE_METRIC_PLOTS`.

For models saved across separate batches, run from the project root:

```bash
python3 "Metrics and Plots/results_plot.py" --case case1a --training-size 280 --chain 1
python3 "Metrics and Plots/results_plot.py" --case case1a --training-size 280 480 --dimensions 1 2 3 --variants full
python3 "Metrics and Plots/results_plot.py" --case caseOnera --target lift --chain 1
python3 "Metrics and Plots/results_plot.py" --case casepde --target Y_1 --chain 1
```

Cases are `case1a`, `case1b`, `case2a`, `case2b`, `caseOnera`, and `casepde`. Omitting `--training-size` includes each available training count separately. Manual mode combines all available saved dimensions/variants, independently of the last batch's selection in `bdr_settings.py`. Use `--dimensions`, `--variants`, or `--variant-dimensions full=1,2,3 No_W_Selective=1,10 W_Known=1` to request a specific comparison; matching-dimension simulation oracles are selected automatically. `--roots` can select explicit saved run/batch/output folders; `--seed` and `--kernel` filter sources.

The latest completed source supplies each model/layer cell; cases, targets, train/test datasets, kernels, seeds, and standardization choices stay separate. All selected models must have layers 1, 2, and 3 and finite draw arrays for the requested chain. Otherwise `status.json` lists missing models/source errors and no comparison figures are generated.

Each metric gets three single-layer PDFs/PNGs and one grouped PDF/PNG. Example filenames are `c1a_rmse_280_l1.pdf`, `c1a_rmse_280_l2.pdf`, `c1a_rmse_280_l3.pdf`, and `c1a_rmse_280.pdf`, with corresponding `mlppd` and `crps` names. `sources.csv` records exact source files, chain IDs, and retained counts; `plot_values.pkl` stores the plotted arrays.

Prefixes are `c1a`, `c1b`, `c2a`, and `c2b` for simulation cases. Application names also identify the target: `conera_lift`, `conera_drag`, `cpde_Y_1`, or `cpde_Y_2`. For example, a PDE comparison is `cpde_Y_1_crps_270_l2.pdf`. All training counts come from the saved training data, independently of the total sample size or retained draw count.

Colors match the earlier `Results_plot` folder: grouped layers 1/2/3 use skyblue/salmon/lightgreen and the legend Standard GP/2-layer DGP/3-layer DGP. Single-layer RMSPE/MLPPD/CRPS plots use skyblue/orange/salmon. Fonts are 26, legends sit horizontally below the x-axis, and figures have no title. Per-model chain-colored boxplots remain in each model's `Metric_replicate/plot/` folder.

## Parameter and sampling-time diagnostics

`parameter_reports.py` uses `BDR_diagnostic_tables.py` and the label helpers to create each model's `Parameters Plots and Summaries/` results folder. Configure these reports in [bdr_settings.py](../bdr_settings.py):

```python
SAVE_PLOTS = True
SAVE_TIMING_PLOTS = True
SAVE_DIAGNOSTIC_TABLES = True
DIAGNOSTIC_PLOT_KINDS = ("traceplot", "acf", "histogram", "density")
DIAGNOSTIC_FONT_SIZE = 26
DIAGNOSTIC_MAX_LAG = 50
DIAGNOSTIC_TABLE_CI = 0.95
DIAGNOSTIC_STATIONARITY_ALPHA = 0.05
DIAGNOSTIC_RSCRIPT = None
```

- `DIAGNOSTIC_PLOT_KINDS` accepts any subset of the four kinds above. `DIAGNOSTIC_MAX_LAG` is clipped to the retained chain length minus one.
- `SAVE_PLOTS = False` skips parameter/prediction figures; `SAVE_DIAGNOSTIC_TABLES` independently controls parameter summaries. `SAVE_TIMING_PLOTS` controls time figures when parameter plotting is enabled.
- All parameter and timing plots use retained draws. Each matrix entry gets its own plot; Q/R entries and fixed latent variances/nuggets are omitted. Q/R update times are included.
- Chain 1 is black, chain 2 blue, and chain 3 red, with a horizontal legend below the x-axis. `DIAGNOSTIC_FONT_SIZE` controls plot fonts.
- Projection entries come from the symmetric p-by-p matrix W W-transpose. `DIAGNOSTIC_PROJECTION_ROWS = 2` and `DIAGNOSTIC_PROJECTION_COLUMNS = 5` give the default selection; set both to `None` for all unique upper-triangle entries.
- `DIAGNOSTIC_TABLE_CI` and `DIAGNOSTIC_STATIONARITY_ALPHA` must lie between 0 and 1. `DIAGNOSTIC_RSCRIPT = None` searches for `Rscript`; supply its executable path if needed. R's `coda` package provides stationarity tests and effective sample sizes.

| Timed update | Axis label | Filename prefix in `plots/sampling_time/` |
| --- | --- | --- |
| W | `HMC sample/sec` | `W_sampling_time` |
| Lambda | `Slice sample/sec` | `lambda_time` |
| Q | `ESS/sec` | `Q_sampling_time` |
| R | `ESS/sec` | `R_sampling_time` |
| Sum of parameter updates in one iteration | `Overall sampling time (sec)` | `overall_sampling_time` |

Durations are measured seconds. Diagnostic names follow `<case>_<model>_<parameter>_<kind>_<n_train>.pdf`, where `kind` is `traceplot`, `acf`, `density`, or `histogram`. Full-model names are `GP_BDR_D`, `DGP_2_layer_D`, and `DGP_3_layer_D`; `D` is the fitted dimension. Variants use `Oracle`, `Wo`, or `Wo_All` to identify known-W, selected-input, or all-input models.

Examples for Case 1a, fitted D=1 and 280 training observations:

```text
plots/W/c1a_GP_BDR_1_W_1_1_traceplot_280.pdf
plots/WWT/c1a_GP_BDR_1_WWT_1_1_acf_280.pdf
plots/g/c1a_GP_BDR_1_g_density_280.pdf
plots/theta_y/c1a_GP_BDR_1_theta_y_histogram_280.pdf
plots/tau2/c1a_GP_BDR_1_tau2_traceplot_280.pdf
plots/sampling_time/c1a_GP_BDR_1_W_sampling_time_traceplot_280.pdf
```

For a two-layer model, examples are `c1a_DGP_2_layer_1_lambda_time_traceplot_280.pdf` and `c1a_DGP_2_layer_1_Q_sampling_time_acf_280.pdf`. Lambda components for D>1 use `lambda_1`, `lambda_2`, etc. Filenames use `g`/`tau2` for outer parameters and retain `g_q`/`tau2_q` or `g_r`/`tau2_r` for sampled latent parameters.

Saved files include `plot_values.pkl`, `table/table_values.pkl`, and per-chain `table/summary_chainN.csv`, `.pdf`, and `.tex`. Each summary lists Mean, Median (SD), empirical CI bounds, classical multichain R-hat, the chain's stationarity p-value, and effective sample size. Moments and intervals use that chain's retained draws; R-hat compares chains.

`Acceptance rate (%)` reports `100 * accepted / proposed` from actual Metropolis or HMC decisions in retained sampling iterations. Each of the `HMC_SAMPLES` proposals counts separately. W entries and derived W W-transpose entries share the W block rate. Coordinate-wise lengthscale/nugget updates have individual rates; jointly proposed lengthscales share their block rate. Direct draws, slice/ESS updates, MLE, fixed parameters, timing rows, and older runs without recorded decisions show `N/A`.

Raw accepted/proposed counts for all iterations and retained iterations are saved under `acceptance` in `time/timing_chainN.pkl`. `table/table_values.pkl` also contains the counts, fractional rates, algorithm names, and block/coordinate labels used for the summaries. Pooled tables sum counts across chains before computing the percentage.

`table/diagnostic_methods.json` records definitions and availability. Unavailable diagnostics are marked N/A. Stationarity testing may examine shortened suffixes; summary moments and saved samples use the full retained portion. Large TeX tables use the `longtable` package.
