# A Fully Bayesian Framework for Built-in Input Dimension Reduction for Gaussian Process Modeling

Activate your Python/Conda environment and open a terminal in the directory containing `bdr_settings.py`.

## 1. Install dependencies

R and `Rscript` must be available. Install the R packages and Python dependencies:

```bash
Rscript -e 'install.packages(c("rstiefel", "coda"), repos="https://cloud.r-project.org")'
python3 -m pip install -r requirements.txt
```

TensorFlow is optional. Set `USE_TF_GRADIENTS = False` to use NumPy gradients.

## 2. Choose the experiment

Edit [bdr_settings.py](bdr_settings.py):

- Set `RUN_MODE` to `"simulation"` or `"application"`.
- **Simulation:** choose `DATA_CASES` (`"case1"`/`"case2"`), `DATA_DIMENSIONS` (1/2), `SAMPLE_SIZE`, and `KERNEL_TYPE`.
- **Application:** choose `APPLICATIONS` (`"elliptical_pde"`/`"onera"`), `ELLIPTICAL_OUTPUTS` (1/2) or `ONERA_TARGETS` (`"lift"`/`"drag"`), and `APPLICATION_KERNELS`.
- Set `POSTERIOR_DIMENSIONS`, `LAYERS` (1/2/3), `TRAIN_FRACTION`, and the mode's W variants.
- Set `N_CHAINS`, `N_ITERATIONS`, `BURN_IN`, and `THIN`. Retained draws per chain are `(N_ITERATIONS // THIN) - BURN_IN`.
- For concurrent model combinations, set `PARALLEL = True` and choose `MAX_WORKERS`. Chains within each model run sequentially.

## 3. Preview and run

```bash
python3 Run_Example/run_one_case.py --dry-run
python3 Run_Example/run_one_case.py
```

Results are saved under `simulation_outputs/` or `application_outputs/`, grouped by model specifications and run timestamp. Model folders contain chain samples, timings, metric tables, prediction figures, and parameter diagnostics according to your saving switches.

With `RESULTS_PLOT_AUTO = True`, a complete batch covering layers 1, 2, and 3 also creates comparative RMSPE/MLPPD/CRPS figures in `Results_Plot/`. To combine separately completed runs:

```bash
python3 "Metrics and Plots/results_plot.py" --case case1a --training-size 280 --chain 1
```

See [README.md](README.md) for all kernel/variant choices, initial values, plotting controls, and output filenames.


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
