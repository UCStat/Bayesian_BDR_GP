#!/usr/bin/env python3
"""
Run BDR posterior sampling on application datasets.

This script mirrors the workflow in `Scripts/run_simulation.py`, but it
loads real application data instead of generating synthetic Case 1/Case 2 data.

Application datasets:
- Elliptical_PDE: loads X_1/Y_1 and/or X_2/Y_2 from NumPy files and uses the
  separable Matern-3/2 kernel.
- Onera M6: loads onera_m6.csv, uses x_* columns as inputs, lift/drag as
  selectable targets, and uses the separable squared exponential kernel.

Implementation map:
1. Parse CLI options in `parse_args`.
2. Load selected application datasets with `load_application_datasets`.
3. Create a reproducible 80/20 train/test split with seed 42.
4. Build posterior-D SVD/matrix-Langevin initial values.
5. Build a full-model, No_W, or No_W_Selective config.
6. Call `run_multichain_analysis`, which dispatches to the correct sampler.
7. Save configuration, posterior samples, summaries, diagnostics, and plots.
"""

from __future__ import annotations

import argparse
import csv
import sys
import traceback
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# The repository uses plain Python modules inside directories with spaces.
# Add those folders to sys.path so this script can be launched directly.
for folder in [
    REPO_ROOT,
    REPO_ROOT / "Core",
    REPO_ROOT / "Application_Data",
    REPO_ROOT / "Data Generation",
    REPO_ROOT / "Multichain",
    REPO_ROOT / "Gibbs Sampling",
    REPO_ROOT / "Parameter Sampler",
    REPO_ROOT / "Metrics and Plots",
    REPO_ROOT / "Covariance Functions",
]:
    folder_str = str(folder)
    if folder_str not in sys.path:
        sys.path.insert(0, folder_str)

from release_pipeline import finish_model, write_batch_reports
from results_plot import generate_batch_comparisons
from run_artifacts import application_run_name, application_batch_name
from sampling_timing import sampling_time_summary
from gp_numerics import GP_PRIOR_DRAW_METHOD

from BDR_plot import (  # type: ignore[import]
    plot_metrics_comparison_table,
)
from BDR_summaries import (  # type: ignore[import]
    build_chain_metric_rows,
    model_label_for_run,
    write_layer_metric_boxplots,
    write_metrics_comparison_tables,
    write_run_summary_tables,
)
from BDR_result_plots import write_metric_boxplots
from run_multichains import (  # type: ignore[import]
    CONFIG_FUNCTIONS,
    get_config_for,
    get_default_config,
    run_multichain_analysis,
)
import bdr_settings as settings
from experiment_parallel import (
    execution_metadata, failed_job, run_job_batch, seed_r_for_model,
)
from experiment_config import model_settings, runner_defaults, validate_experiment_settings

from run_simulation import (  # type: ignore[import]
    GAMMA_RATE_G_AND_THETA_Y,
    GAMMA_RATE_THETA_Q,
    GAMMA_RATE_THETA_R,
    GAMMA_SHAPE,
    G_INIT,
    LAMBDA_GAMMA_RATE,
    LAMBDA_GAMMA_SHAPE,
    SLIDING_WINDOW_L,
    SLIDING_WINDOW_U,
    TAU2_ALPHA1,
    TAU2_ALPHA2,
    TAU2_INIT,
    THETA_INIT,
    build_initial_values,
    create_runner_diagnostics,
    save_initial_values_and_priors,
    theta_init_for_dimension,
    to_jsonable,
    write_json,
)


# Each application dataset has a fixed kernel requested for the real-data run.
# These names must match the covariance module options.
APPLICATION_KERNELS = {
    "elliptical_pde": "separable_matern32", "onera": "separable_squared_exponential",
    **getattr(settings, "APPLICATION_KERNELS", {}),
}

# Real application data do not provide a known true W. The application runner
# therefore supports the full W-sampled model and the two W-not-sampled variants.
APPLICATION_VARIANTS = ("full", "No_W", "No_W_Selective")


@dataclass(frozen=True)
class ApplicationDataset:
    """Container for one application target before train/test splitting."""

    application: str
    target: str
    X: np.ndarray
    y: np.ndarray
    kernel_type: str
    source_path: str


# Parse command-line options for application data selection, MCMC settings, outputs, and variants.
def parse_args(argv=None) -> argparse.Namespace:
    """Read command-line options for the application-data runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Run BDR posterior sampling on Elliptical_PDE and Onera M6 data "
            "with an 80/20 train/test split."
        )
    )
    parser.add_argument(
        "--applications",
        nargs="+",
        choices=sorted(APPLICATION_KERNELS),
        help="Application dataset(s) to run.",
    )
    parser.add_argument(
        "--elliptical-outputs",
        type=int,
        nargs="+",
        choices=[1, 2],
        help="Elliptical_PDE output pairs to run: X_1/Y_1 and/or X_2/Y_2.",
    )
    parser.add_argument(
        "--onera-targets",
        nargs="+",
        choices=["lift", "drag"],
        help="Onera M6 response column(s) to model.",
    )
    parser.add_argument(
        "--posterior-dimensions",
        "--dimensions",
        dest="posterior_dimensions",
        type=int,
        nargs="+",
        help="Posterior/model reduced dimension(s) D used by the BDR sampler.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        help="Model depth(s) to run: 1, 2, and/or 3.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(APPLICATION_VARIANTS),
        help="Model variants to run. Use 'full' for W-sampled BDR.",
    )
    parser.add_argument(
        "--variant-dimensions",
        nargs="+",
        metavar="VARIANT=D[,D...]",
        help=(
            "Optional per-variant posterior dimensions, for example "
            "full=1,2,3 No_W_Selective=1,2. Variants not listed here use "
            "--posterior-dimensions."
        ),
    )
    parser.add_argument("--n-chains", type=int, help="Number of MCMC chains.")
    parser.add_argument("--n-iterations", type=int, help="MCMC iterations per chain.")
    parser.add_argument("--burn-in", type=int, help="Number of thinned samples to discard.")
    parser.add_argument("--thin", type=int, help="Thinning interval.")
    parser.add_argument(
        "--use-tf-gradients", action=argparse.BooleanOptionalAction,
        help="Request TensorFlow autodiff for full-model W gradients; default is NumPy analytical gradients.",
    )
    parser.add_argument(
        "--predictive-seed", type=int, 
        help="Seed for additional predictive draws (defaults to --seed).",
    )
    parser.add_argument("--seed", type=int, help="Random seed for splitting and initialization.")
    parser.add_argument('--standardize-x',action=argparse.BooleanOptionalAction,
                        help='Standardize each X column using training-set statistics.')
    parser.add_argument('--standardize-y',action=argparse.BooleanOptionalAction,
                        help='Standardize Y for fitting; report predictions in original Y units.')
    parser.add_argument(
        "--train-fraction",
        type=float,
        help="Fraction of rows used for training. Default is 0.8.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Optional row cap used before splitting; useful for quick smoke tests.",
    )
    parser.add_argument(
        "--mv-sampler",
        choices=["python", "rstiefel"],
        help="Backend for posterior M and V updates in full W-sampled models.",
    )
    parser.add_argument(
        "--rstiefel-rscol",
        type=int,
        help="Optional rscol argument passed to rstiefel::rmf.matrix.gibbs when --mv-sampler rstiefel.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for all application outputs.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip parameter, timing, and prediction figures; metrics have separate controls.")
    parser.add_argument("--metric-plots", action=argparse.BooleanOptionalAction,
                        help="Save Metric_replicate boxplots independently of --no-plots.")
    parser.add_argument("--metric-tables", action=argparse.BooleanOptionalAction,
                        help="Save comparison PDFs, including one per chain; CSVs are always saved.")
    parser.add_argument("--no-save-samples", action="store_true", help="Do not save posterior samples pickle files.")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining runs if one application/model combination fails.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print sampler progress.")
    parser.add_argument("--plots", action="store_false", dest="no_plots", help="Enable plots.")
    parser.add_argument("--save-samples", action="store_false", dest="no_save_samples", help="Save posterior samples.")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction,
                        help="Run independent model combinations in separate worker processes.")
    parser.add_argument("--max-workers", type=int, help="Maximum simultaneous model processes.")
    parser.add_argument("--threads-per-worker", type=int, help="Numerical-library threads per parallel worker.")
    parser.set_defaults(**runner_defaults(application=True))
    args = parser.parse_args(argv)
    supplied = sys.argv[1:] if argv is None else argv
    option_names = {item.split("=", 1)[0] for item in supplied}
    if option_names & {"--posterior-dimensions", "--dimensions", "--variants"} and "--variant-dimensions" not in option_names:
        args.variant_dimensions = None
    return args


def parse_variant_dimensions(values: Optional[List[str]]) -> Dict[str, List[int]]:
    """Parse --variant-dimensions entries into {variant: [D, ...]}."""
    if not values:
        return {}

    entries: List[str] = []
    current_entry: Optional[str] = None
    for value in values:
        if "=" in value:
            if current_entry is not None:
                entries.append(current_entry)
            current_entry = value
        elif current_entry is not None:
            separator = "" if current_entry.rstrip().endswith(",") else ","
            current_entry = f"{current_entry}{separator}{value}"
        else:
            entries.append(value)
    if current_entry is not None:
        entries.append(current_entry)

    result: Dict[str, List[int]] = {}
    valid_variants = set(APPLICATION_VARIANTS)
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                "--variant-dimensions entries must use VARIANT=D[,D...] format, "
                f"got '{entry}'."
            )
        variant, dims_text = entry.split("=", 1)
        variant = variant.strip()
        if variant not in valid_variants:
            raise ValueError(
                f"--variant-dimensions contains unknown variant '{variant}'. "
                f"Allowed variants: {', '.join(APPLICATION_VARIANTS)}."
            )
        if variant in result:
            raise ValueError(f"--variant-dimensions specifies variant '{variant}' more than once.")

        dims: List[int] = []
        for dim_text in dims_text.split(","):
            dim_text = dim_text.strip()
            if not dim_text:
                raise ValueError(f"--variant-dimensions has an empty D value in '{entry}'.")
            try:
                dim = int(dim_text)
            except ValueError as exc:
                raise ValueError(f"--variant-dimensions value '{dim_text}' is not an integer.") from exc
            if dim < 1:
                raise ValueError("--variant-dimensions values must be positive integers.")
            if dim in dims:
                raise ValueError(f"--variant-dimensions repeats D={dim} for variant '{variant}'.")
            dims.append(dim)

        result[variant] = dims

    return result


def variant_dimension_pairs(args: argparse.Namespace) -> List[Tuple[str, int]]:
    """Return the selected (variant, posterior_D) combinations in run order."""
    variant_dimensions = getattr(args, "variant_dimensions_map", {})
    if not variant_dimensions:
        return [
            (variant, posterior_D)
            for posterior_D in args.posterior_dimensions
            for variant in args.variants
        ]

    pairs: List[Tuple[str, int]] = []
    for variant in args.variants:
        dims = variant_dimensions.get(variant, args.posterior_dimensions)
        pairs.extend((variant, posterior_D) for posterior_D in dims)
    return pairs


# Validate command-line settings before any sampler is launched.
def validate_args(args: argparse.Namespace) -> None:
    """Fail early for invalid dimensions, split settings, or MCMC settings."""
    if args.n_chains < 2:
        raise ValueError("--n-chains must be at least 2 for multichain diagnostics.")
    if args.n_iterations <= 1:
        raise ValueError("--n-iterations must be greater than 1.")
    if args.burn_in < 0 or args.burn_in >= args.n_iterations:
        raise ValueError("--burn-in must be non-negative and smaller than --n-iterations.")
    if args.thin < 1:
        raise ValueError("--thin must be at least 1.")
    if (args.n_iterations // args.thin) - args.burn_in < 1:
        raise ValueError("--n-iterations, --burn-in, and --thin must leave at least one saved sample.")
    if any(D < 1 for D in args.posterior_dimensions):
        raise ValueError("--posterior-dimensions values must be positive integers.")
    args.variant_dimensions_map = parse_variant_dimensions(args.variant_dimensions)
    unknown_selected = set(args.variant_dimensions_map) - set(args.variants)
    if unknown_selected:
        names = ", ".join(sorted(unknown_selected))
        raise ValueError(
            f"--variant-dimensions specified {names}, but those variants are not selected by --variants."
        )
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train-fraction must be between 0 and 1.")
    if args.max_rows is not None and args.max_rows < 8:
        raise ValueError("--max-rows must be at least 8 when provided.")
    if args.rstiefel_rscol is not None and args.rstiefel_rscol < 1:
        raise ValueError("--rstiefel-rscol must be a positive integer when provided.")


# Load one Elliptical_PDE X_k/Y_k pair from NumPy files.
def load_elliptical_pde(output_id: int) -> ApplicationDataset:
    """Load Elliptical_PDE X_k/Y_k arrays for one requested output id."""
    base_dir = REPO_ROOT / "Application_Data" / "Elliptical_PDE"
    x_path = base_dir / f"X_{output_id}.npy"
    y_path = base_dir / f"Y_{output_id}.npy"
    X = np.asarray(np.load(x_path), dtype=float)
    y = np.asarray(np.load(y_path), dtype=float).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{x_path.name} and {y_path.name} row counts do not match.")
    return ApplicationDataset(
        application="elliptical_pde",
        target=f"Y_{output_id}",
        X=X,
        y=y,
        kernel_type=APPLICATION_KERNELS["elliptical_pde"],
        source_path=f"{x_path}; {y_path}",
    )


# Load Onera M6 CSV, using x_* columns as inputs and one scalar target.
def load_onera(target: str) -> ApplicationDataset:
    """Load the Onera M6 CSV for one target column, either lift or drag."""
    csv_path = REPO_ROOT / "Application_Data" / "Onera M6" / "onera_m6.csv"
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {csv_path}.")

    x_columns = sorted(
        [name for name in rows[0] if name.startswith("x_")],
        key=lambda name: int(name.split("_", 1)[1]),
    )
    if target not in rows[0]:
        raise ValueError(f"Target column {target!r} not found in {csv_path}.")

    X_values: List[List[float]] = []
    y_values: List[float] = []
    for row in rows:
        try:
            X_values.append([float(row[column]) for column in x_columns])
            y_values.append(float(row[target]))
        except (TypeError, ValueError):
            continue

    X = np.asarray(X_values, dtype=float)
    y = np.asarray(y_values, dtype=float).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("Onera X and y row counts do not match after parsing.")
    return ApplicationDataset(
        application="onera",
        target=target,
        X=X,
        y=y,
        kernel_type=APPLICATION_KERNELS["onera"],
        source_path=str(csv_path),
    )


# Build the selected list of application datasets from CLI choices.
def load_application_datasets(args: argparse.Namespace) -> List[ApplicationDataset]:
    """Load all requested application datasets and targets."""
    datasets: List[ApplicationDataset] = []
    if "elliptical_pde" in args.applications:
        for output_id in args.elliptical_outputs:
            datasets.append(load_elliptical_pde(output_id))
    if "onera" in args.applications:
        for target in args.onera_targets:
            datasets.append(load_onera(target))
    return datasets


# Create a reproducible optional row cap plus 80/20 train/test split.
def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    train_fraction: float,
    seed: int,
    max_rows: Optional[int],
) -> Dict[str, Any]:
    """Shuffle rows reproducibly, optionally cap rows, then split train/test."""
    rng = np.random.default_rng(seed)
    n_total = int(X.shape[0])
    order = rng.permutation(n_total)
    if max_rows is not None:
        order = order[: min(max_rows, n_total)]
    X_shuffled = X[order]
    y_shuffled = y[order]

    n_used = int(X_shuffled.shape[0])
    n_train = int(np.floor(train_fraction * n_used))
    n_train = min(max(n_train, 1), n_used - 1)

    return {
        "X_train": X_shuffled[:n_train],
        "y_train": y_shuffled[:n_train],
        "X_test": X_shuffled[n_train:],
        "y_test": y_shuffled[n_train:],
        "n_total": n_total,
        "n_used": n_used,
        "n_train": n_train,
        "n_test": n_used - n_train,
        "row_indices_used": order.tolist(),
    }


# Build a JSON-safe summary for one loaded application dataset.
def data_summary(dataset: ApplicationDataset, split: Mapping[str, Any]) -> Dict[str, Any]:
    """Summarize application data shape, target, kernel, and split details."""
    return {
        "application": dataset.application,
        "target": dataset.target,
        "source_path": dataset.source_path,
        "kernel_type": dataset.kernel_type,
        "n_total": split["n_total"],
        "n_used": split["n_used"],
        "n_train": split["n_train"],
        "n_test": split["n_test"],
        "p": int(dataset.X.shape[1]),
        "X_train_shape": list(split["X_train"].shape),
        "X_test_shape": list(split["X_test"].shape),
        "y_train_shape": list(split["y_train"].shape),
        "y_test_shape": list(split["y_test"].shape),
    }


# Return scalar theta for D=1 and length-D vectors for separable D>1 kernels.
def application_theta_init(posterior_D: int, kernel_type=None) -> Any:
    """Return the theta initial value expected by the selected sampler."""
    return theta_init_for_dimension(posterior_D,kernel_type)


# Assemble keyword arguments sent into run_multichain_analysis for application data.
def build_application_config(
    args: argparse.Namespace,
    *,
    posterior_D: int,
    layer: int,
    p: int,
    n_train: int,
    output_dir: Path,
    init_values: Mapping[str, Any],
    kernel_type: str,
    variant: str,
) -> Dict[str, Any]:
    """Build full, No_W, or No_W_Selective configs for application data.

    Application data do not include a true W, so W_Known is intentionally not
    supported. Full models sample W, M, V, Lambda, and kernel hyperparameters.
    No_W and No_W_Selective do not sample W but still posterior-sample the
    available model hyperparameters.
    """
    common = {
        "D": posterior_D,
        "layer": layer,
        "n_chains": args.n_chains,
        "n_iterations": args.n_iterations,
        "burn_in": args.burn_in,
        "thin": args.thin,
        "lambda_sampler": args.lambda_sampler,
        "sample_predictive_responses": args.sample_predictive_responses,
        "standardize_x":args.standardize_x,"standardize_y":args.standardize_y,
        "predictive_seed": args.seed if args.predictive_seed is None else args.predictive_seed,
        "marginal_predictive": args.marginal_predictive,
        "marginal_predictive_pool_chains": args.marginal_predictive_pool_chains,
        "marginal_predictive_dpi": args.marginal_predictive_dpi,
        "marginal_predictive_save_plots": not args.no_plots,
        "kernel_type": kernel_type,
        "use_mle_all": False,
        "use_mle_tau2": False,
        "use_mle_g": False,
        "use_mle_theta": False,
        "use_mle_g_y": False,
        "use_mle_theta_y": False,
        "use_tf_gradients": args.use_tf_gradients,
        "alpha1_tau2": TAU2_ALPHA1,
        "alpha2_tau2": TAU2_ALPHA2,
        "beta1_g": GAMMA_SHAPE,
        "beta2_g": GAMMA_RATE_G_AND_THETA_Y,
        "gamma1_theta": GAMMA_SHAPE,
        "gamma2_theta": GAMMA_RATE_G_AND_THETA_Y,
        "gamma2_theta_y": GAMMA_RATE_G_AND_THETA_Y,
        "gamma2_theta_q": GAMMA_RATE_THETA_Q,
        "gamma2_theta_r": GAMMA_RATE_THETA_R,
        "l_g": SLIDING_WINDOW_L,
        "u_g": SLIDING_WINDOW_U,
        "l_theta": SLIDING_WINDOW_L,
        "u_theta": SLIDING_WINDOW_U,
        "tau2_y_init": TAU2_INIT,
        "tau2_q_init": TAU2_INIT,
        "tau2_r_init": TAU2_INIT,
        "g_y_init": G_INIT,
        "g_q_init": G_INIT,
        "g_r_init": G_INIT,
        "theta_y_init": application_theta_init(posterior_D,kernel_type),
        "theta_q_init": application_theta_init(posterior_D),
        "theta_r_init": application_theta_init(posterior_D),
        "output_dir": str(output_dir),
        "save_samples": not args.no_save_samples,
        "save_metric_plots": False,  # Metric figures are exported by the runner separately.
        "compute_parameter_diagnostics": args.parameter_diagnostics,
        "verbose": args.verbose,
    }

    common.update(model_settings(posterior_D, full=variant == "full", initial_values=init_values,kernel_type=kernel_type))

    if variant != "full":
        config = {
            **common,
            "variant": variant,
            "mv_sampler": args.mv_sampler,
            "rstiefel_rscol": args.rstiefel_rscol,
            "theta_y_init": THETA_INIT,
            "theta_q_init": THETA_INIT,
            "theta_r_init": THETA_INIT,
            # Variant plot keys differ from the full model. The application
            # runner creates variant diagnostics after sampling.
            "save_plots": False,
        }
        config.update(model_settings(posterior_D, full=False, initial_values=init_values,kernel_type=kernel_type))
        if variant == "No_W_Selective":
            config["column_indices"] = np.arange(posterior_D)
        return config

    config_overrides = {
        "mv_sampler": args.mv_sampler,
        "rstiefel_rscol": args.rstiefel_rscol,
        "W_init": init_values["W_init"],
        "M_init": init_values["M_init"],
        "V_init": init_values["V_init"],
        "Lambda_init": init_values["Lambda_init"],
        "prior_M": init_values["prior_M"],
        "prior_V": init_values["prior_V"],
        "save_plots": not args.no_plots,
    }
    config_overrides.update({key: value for key, value in common.items() if key not in {"D", "layer"}})
    if (posterior_D, layer) in CONFIG_FUNCTIONS:
        return get_config_for(D=posterior_D, layer=layer, **config_overrides)

    config = get_default_config(D=posterior_D, layer=layer, n_train=n_train, p=p)
    config.update(config_overrides)
    return config


# Create a stable output directory name for one application run.
def run_name_for(
    application: str,
    target: str,
    posterior_D: int,
    layer: int,
    variant: str,
    sample_size: Optional[int] = None,
) -> str:
    """Create stable output folder names for application runs."""
    return application_run_name(application, target, posterior_D, layer, variant, sample_size)


# Extract a metric mean while accepting full-model and variant metric key styles.
def metric_mean(metrics_summary: Mapping[str, Any], name: str) -> Any:
    """Read one metric mean from lowercase or uppercase metric summaries."""
    metric = metrics_summary.get(name, metrics_summary.get(name.upper(), metrics_summary.get(name.capitalize(), {})))
    if isinstance(metric, Mapping):
        return metric.get("mean", "")
    return ""


# Build the compact JSON summary for one completed application run.
def summarize_application_results(
    results: Mapping[str, Any],
    *,
    dataset: ApplicationDataset,
    split: Mapping[str, Any],
    posterior_D: int,
    layer: int,
    variant: str,
    seed: int,
    train_fraction: float,
    run_dir: Path,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the per-run summary saved as results_summary.json."""
    return {
        "run_id": run_dir.name, "run_mode": "application",
        **data_summary(dataset, split),
        "posterior_D": posterior_D,
        "D": posterior_D,
        "layer": layer,
        "variant": variant,
        "mv_sampler": config.get("mv_sampler", "python"),
        "use_tf_gradients": config.get("use_tf_gradients", False),
        "lambda_sampler": results.get("lambda_sampler", config.get("lambda_sampler", "slice_laplace")),
        "rstiefel_rscol": config.get("rstiefel_rscol"),
        "seed": seed,
        "train_fraction": train_fraction,
        "n_chains": config["n_chains"],
        "n_iterations": config["n_iterations"],
        "burn_in": config["burn_in"],
        "thin": config["thin"],
        "prior_hyperparameters": {
            "tau2_alpha1": TAU2_ALPHA1,
            "tau2_alpha2": TAU2_ALPHA2,
            "gamma_shape": GAMMA_SHAPE,
            "g_rate": GAMMA_RATE_G_AND_THETA_Y,
            "theta_y_rate": GAMMA_RATE_G_AND_THETA_Y,
            "theta_q_rate": GAMMA_RATE_THETA_Q,
            "theta_r_rate": GAMMA_RATE_THETA_R,
            "lambda_gamma_shape": LAMBDA_GAMMA_SHAPE,
            "lambda_gamma_rate": LAMBDA_GAMMA_RATE,
            "sliding_window_l": SLIDING_WINDOW_L,
            "sliding_window_u": SLIDING_WINDOW_U,
        },
        "initial_values": {
            "tau2": TAU2_INIT,
            "g": G_INIT,
            "theta": THETA_INIT,
            **{key: value for key, value in config.items()
               if key.startswith(("tau2_", "g_", "theta_")) and key.endswith("_init")},
        },
        "metrics_summary": results.get("metrics_summary", {}),
        "chains_metrics_summary": results.get("chains_metrics_summary", []),
        "normal_predictive_summary": results.get("normal_predictive_summary", {}),
        "marginal_predictive_summary": results.get("marginal_predictive_summary", {}),
        "convergence": results.get("convergence", {}),
        "computation_times": results.get("computation_times", []),
        **sampling_time_summary(results),
        "parameter_diagnostics_error": results.get("parameter_diagnostics_error"),
        "output_dir": str(run_dir),
    }


# Convert one application summary into a normalized aggregate CSV row.
def aggregate_row(summary: Mapping[str, Any], status: str, error: str = "") -> Dict[str, Any]:
    """Convert a per-run application summary into one CSV row."""
    metrics = summary.get("metrics_summary", {})
    return {
        "application": summary.get("application"),
        "target": summary.get("target"),
        "kernel_type": summary.get("kernel_type"),
        "posterior_D": summary.get("posterior_D", summary.get("D")),
        "layer": summary.get("layer"),
        "variant": summary.get("variant", "full"),
        "mv_sampler": summary.get("mv_sampler", "python"),
        "lambda_sampler": summary.get("lambda_sampler", "slice_laplace"),
        "rstiefel_rscol": summary.get("rstiefel_rscol"),
        "status": status,
        "n_used": summary.get("n_used"),
        "n_train": summary.get("n_train"),
        "n_test": summary.get("n_test"),
        "p": summary.get("p"),
        "tc_minutes": summary.get("tc_minutes"),
        "tc_minutes_per_chain": summary.get("tc_minutes_per_chain"),
        "chain_metric_rows": summary.get("chain_metric_rows", []),
        "rmspe_mean": metric_mean(metrics, "rmspe"),
        "nsme_mean": metric_mean(metrics, "nsme"),
        "crps_mean": metric_mean(metrics, "crps"),
        "score_mean": metric_mean(metrics, "score"),
        "bic_mean": metric_mean(metrics, "bic"),
        "mlppd_mean": metric_mean(metrics, "mlppd"),
        "cp_mean": metric_mean(metrics, "cp"),
        "alci_mean": metric_mean(metrics, "alci"),
        "total_seconds": float(np.sum(summary.get("computation_times", []))),
        "output_dir": summary.get("output_dir"),
        "report_rows": summary.get("report_rows", {}),
        "error": error,
    }


# Write the top-level CSV that compares all requested application runs.
def write_application_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write application_summary.csv with one row per run."""
    rows = list(rows)
    chain_count = max((len(row.get('tc_minutes_per_chain') or []) for row in rows), default=0)
    fieldnames = [
        "application",
        "target",
        "kernel_type",
        "posterior_D",
        "layer",
        "variant",
        "mv_sampler",
        "lambda_sampler",
        "rstiefel_rscol",
        "status",
        "n_used",
        "n_train",
        "n_test",
        "p",
        "tc_minutes",
        *(f"tc_minutes_chain{i}" for i in range(1,chain_count+1)),
        "rmspe_mean",
        "nsme_mean",
        "crps_mean",
        "score_mean",
        "bic_mean",
        "mlppd_mean",
        "cp_mean",
        "alci_mean",
        "total_seconds",
        "output_dir",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            values = dict(row)
            values.update({f'tc_minutes_chain{i}':value for i,value in enumerate(row.get('tc_minutes_per_chain') or [],1)})
            writer.writerow({key: values.get(key, "") for key in fieldnames})


# Execute one complete application run: split data, initialize, sample, summarize, and plot.
def run_one(
    args: argparse.Namespace,
    dataset: ApplicationDataset,
    posterior_D: int,
    layer: int,
    variant: str,
) -> Dict[str, Any]:
    """Run one application/target/posterior-D/layer/variant combination end to end."""
    model_started = time.perf_counter()
    split = train_test_split(
        dataset.X,
        dataset.y,
        train_fraction=args.train_fraction,
        seed=args.seed,
        max_rows=args.max_rows,
    )
    p = int(split["X_train"].shape[1])
    if posterior_D > p:
        raise ValueError(f"posterior_D={posterior_D} cannot exceed input dimension p={p}.")

    # Existing queued workers lack this marker and retain their original paths.
    sample_size = split['n_used']
    run_name = run_name_for(dataset.application, dataset.target, posterior_D, layer, variant, sample_size)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    init_values = build_initial_values(
        posterior_D=posterior_D, p=p, seed=args.seed, n_train=int(split["n_train"]), layer=layer,
        run_mode="application", variant=variant,
    )
    config = build_application_config(
        args,
        posterior_D=posterior_D,
        layer=layer,
        p=p,
        n_train=int(split["n_train"]),
        output_dir=run_dir,
        init_values=init_values,
        kernel_type=dataset.kernel_type,
        variant=variant,
    )
    config_log = {
        **config,
        "execution": execution_metadata(args),
        "settings_file": settings.__file__,
        "metric_plots": args.metric_plots, "metric_tables": args.metric_tables,
        "gp_numerical_jitter": float(getattr(settings, 'GP_NUMERICAL_JITTER', 1e-8)),
        "gp_prior_draw_method": GP_PRIOR_DRAW_METHOD,
        "run_id": run_name, "run_mode": "application",
        "seed": args.seed,
        "application": dataset.application,
        "target": dataset.target,
        "source_path": dataset.source_path,
        "posterior_D": posterior_D,
        "train_fraction": args.train_fraction,
        "max_rows": args.max_rows,
        "n_total": split['n_total'], "n_used": split['n_used'],
        "n_train": split['n_train'], "n_test": split['n_test'],
        "row_indices_used": split["row_indices_used"],
        "initialization": settings.initialization_description(run_mode="application",data_dim=None,
            D=posterior_D,layer=layer,variant=variant),
    }
    write_json(run_dir / "config_used.json", config_log)

    print(f"\nRunning {run_name}")
    print(
        f"  data: X_train={split['X_train'].shape}, X_test={split['X_test'].shape}, "
        f"target={dataset.target}"
    )
    print(f"  application={dataset.application}, kernel={dataset.kernel_type}")
    print(f"  posterior_D={posterior_D}, layer={layer}, variant={variant}")
    print(f"  chains={args.n_chains}, iterations={args.n_iterations}, thin={args.thin}")
    print(f"  M/V sampler: {args.mv_sampler}" + (f" (rscol={args.rstiefel_rscol})" if args.rstiefel_rscol else ""))
    print(f"  Lambda sampler: {args.lambda_sampler if variant == 'full' else 'not applicable'}")
    if variant == "full":
        print(f"  W gradient request: {'TensorFlow' if args.use_tf_gradients else 'NumPy analytical'}")

    seed_r_for_model(args, full=variant == "full")
    results = run_multichain_analysis(
        Y_train=split["y_train"],
        X_train=split["X_train"],
        Y_test=split["y_test"],
        X_test=split["X_test"],
        **config,
    )

    finish_model(results, split, config_log, run_dir, args=args, model_started=model_started)

    summary = summarize_application_results(
        results,
        dataset=dataset,
        split=split,
        posterior_D=posterior_D,
        layer=layer,
        variant=variant,
        seed=args.seed,
        train_fraction=args.train_fraction,
        run_dir=run_dir,
        config=config,
    )
    summary["execution"] = execution_metadata(args)
    summary['data_standardization']=results.get('data_standardization',{})
    summary.update(results['runtime_summary'])
    summary['report_rows'] = results['report_rows']
    summary['reports'] = results['report_folders']
    write_json(run_dir / "results_summary.json", summary)

    return summary


# Expand application/target selections without sending model arrays between workers.
def build_jobs(args):
    targets = []
    # Names use the actual number of application observations after the cap.
    # Reading the source arrays here does not split data or run any sampler.
    for dataset in load_application_datasets(args):
        n_total = int(dataset.X.shape[0])
        n_used = min(n_total, args.max_rows) if args.max_rows is not None else n_total
        n_train = min(max(int(np.floor(args.train_fraction*n_used)), 1), n_used-1)
        targets.append((dataset.application, dataset.target, dataset.kernel_type,
                        n_total, n_used, n_train, int(dataset.X.shape[1]), dataset.source_path))
    jobs = []
    for application, target, kernel, n_total, n_used, n_train, p, source_path in targets:
        for variant, posterior_D in variant_dimension_pairs(args):
            for layer in args.layers:
                sample_size = n_used if getattr(args, 'include_application_sample_size', False) else None
                directory = args.output_dir / run_name_for(application, target, posterior_D, layer, variant, sample_size)
                jobs.append({
                    "index": len(jobs), "mode": "application", "output_dir": str(directory),
                    "selection": {"application": application, "target": target,
                                  "posterior_D": posterior_D, "layer": layer, "variant": variant},
                    "partial_summary": {
                        "application": application, "target": target,
                        "kernel_type": kernel,
                        "n_total": n_total, "n_used": n_used, "n_train": n_train,
                        "n_test": n_used-n_train, "p": p, "source_path": source_path,
                        "posterior_D": posterior_D, "D": posterior_D, "layer": layer, "variant": variant,
                        "mv_sampler": args.mv_sampler, "lambda_sampler": args.lambda_sampler,
                        "rstiefel_rscol": args.rstiefel_rscol, "output_dir": str(directory),
                        "computation_times": [], "metrics_summary": {},
                    },
                })
    return jobs


def prepare_output_directory(args):
    """Give default-root application launches the simulation run layout."""
    output = args.output_dir.resolve()
    # Only new launches receive this marker. Old, already-submitted workers
    # continue to use their legacy model directory names.
    args.include_application_sample_size = True
    if output != Path(settings.APPLICATION_OUTPUT_DIR).resolve():
        output.mkdir(parents=True, exist_ok=True)
        return output
    fields = ('train_fraction', 'max_rows', 'n_iterations', 'burn_in', 'thin',
              'n_chains', 'seed', 'mv_sampler', 'lambda_sampler',
              'standardize_x', 'standardize_y')
    configurations = []
    for job in build_jobs(args):
        summary = job['partial_summary']
        configurations.append({
            **{key: getattr(args, key) for key in fields}, **job['selection'],
            **{key: summary[key] for key in ('n_total', 'n_used', 'n_train', 'n_test', 'p', 'source_path')},
            'sample_size': summary['n_used'], 'kernel_type': summary['kernel_type'],
            'eps_hmc': settings.HMC_STEP_SIZE, 'T_step_hmc': settings.HMC_STEPS,
        })
    group = output/application_batch_name(configurations)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    attempt = 1
    while True:
        directory = group/'runs'/(stamp if attempt == 1 else f'{stamp}_run{attempt}')
        try:
            directory.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            attempt += 1
    write_json(directory/'batch_specification.json', {
        'run_mode': 'application', 'group_directory': str(group),
        'batch_directory': str(directory), 'models': configurations,
        'settings_file': str(Path(settings.__file__).resolve()),
    })
    print(f'Application output folder: {directory}', flush=True)
    return directory


def run_job(args, job):
    """Load the selected existing data and execute one complete model."""
    try:
        selection = dict(job["selection"])
        application = selection.pop("application")
        target = selection.pop("target")
        dataset = (load_elliptical_pde(int(target.split("_")[-1]))
                   if application == "elliptical_pde" else load_onera(target))
        summary = run_one(args, dataset=dataset, **selection)
        return {"status": "ok", "summary": summary}
    except Exception as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        print(f"Failed {Path(job['output_dir']).name}: {error}", file=sys.stderr, flush=True)
        return failed_job(job, error, traceback.format_exc())


def main() -> int:
    """Run selected application models sequentially or in separate processes."""
    args = parse_args()
    validate_experiment_settings(args)
    validate_args(args)
    args.output_dir = prepare_output_directory(args)
    rows = {}
    csv_path = args.output_dir / "application_summary.csv"

    def collect(job, outcome):
        summary = outcome.get("summary", job["partial_summary"])
        rows[job["index"]] = aggregate_row(summary, status=outcome["status"], error=outcome.get("error", ""))
        write_application_csv(csv_path, [rows[index] for index in sorted(rows)])

    jobs = build_jobs(args)
    run_job_batch(args, jobs, run_job, collect)
    ordered_rows = [rows[index] for index in sorted(rows)]
    write_application_csv(csv_path, ordered_rows)
    write_batch_reports(ordered_rows, args.output_dir, write_pdf=args.metric_tables)
    comparisons = generate_batch_comparisons(jobs, ordered_rows)
    if comparisons:
        write_json(args.output_dir / "results_plot.json", comparisons)
    print(f"\nApplication summary written to: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
