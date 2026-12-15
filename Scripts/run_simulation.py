#!/usr/bin/env python3
"""
Run small end-to-end BDR simulations across data dimensions, posterior
dimensions, and layers.

This script generates Case 1 or Case 2 simulation data, initializes priors and
starting values through the main configuration helpers, runs three-chain
posterior sampling, and writes diagnostics, posterior samples, and metric plots.

Implementation map:
1. Parse CLI options in `parse_args`.
2. Generate data with `DATA_GENERATORS[data_case][data_dim]`.
3. Build posterior-D SVD/matrix-Langevin initial values with `build_initial_values`.
4. Build either a full-model config or a W-variant config with `build_config`.
5. Call `run_multichain_analysis`, which dispatches to the correct sampler.
6. Save configuration, posterior samples, summaries, diagnostics, and plots.

To add a new data scenario, update `DATA_GENERATORS`. To add a new posterior
model option, update `build_config` rather than duplicating the main run loop.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import sys
import traceback
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# The repository uses directories with spaces and plain Python modules rather
# than an installed package. Add each module folder to sys.path so this script
# can be launched directly from the command line.
for folder in [
    REPO_ROOT,
    REPO_ROOT / "Core",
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
from run_artifacts import artifact_path, simulation_run_name, simulation_batch_name
from sampling_timing import sampling_time_summary
from gp_numerics import GP_PRIOR_DRAW_METHOD

from Data_generation import (  # type: ignore[import]
    generate_case1_1d,
    generate_case1_2d,
    generate_case2_1d,
    generate_case2_2d,
)
from BDR_plot import (  # type: ignore[import]
    plot_actual_vs_predicted,
    plot_autocorrelation,
    plot_density,
    plot_metrics_comparison_table,
    plot_trace,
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


# Supported synthetic kernels. Select KERNEL_TYPE in bdr_settings.py.
# Supported options from the covariance/sampler modules are:
# - "isotropic_squared_exponential"
# - "separable_squared_exponential"
# - "isotropic_matern32"
# - "separable_matern32"
KERNEL_CHOICES = (
    "isotropic_squared_exponential",
    "separable_squared_exponential",
    "isotropic_matern32",
    "separable_matern32",
)

# User-editable experiment settings live in one repository-level module.
import bdr_settings as settings
from bdr_settings import (
    LAMBDA_GAMMA_SHAPE, LAMBDA_GAMMA_RATE, TAU2_ALPHA1, TAU2_ALPHA2,
    GAMMA_SHAPE, GAMMA_RATE_G_AND_THETA_Y, GAMMA_RATE_THETA_Q, GAMMA_RATE_THETA_R,
    SLIDING_WINDOW_L, SLIDING_WINDOW_U, TAU2_INIT, G_INIT, THETA_INIT,
)
from experiment_parallel import (
    execution_metadata, failed_job, run_job_batch, seed_r_for_model,
)
from experiment_config import (
    custom_initial_values, validate_initial_values, model_settings, runner_defaults, validate_experiment_settings,
)

# W variants can be selected explicitly with --w-variants. The legacy
# --include-w-variants flag remains a shortcut for full + all three variants.
W_VARIANTS = ("W_Known", "No_W", "No_W_Selective")
W_VARIANT_CHOICES = ("full",) + W_VARIANTS

# Parameter aliases differ slightly between full samplers and variant samplers.
# This table lets the runner create diagnostics for either result format.
DIAGNOSTIC_SAMPLE_KEYS = (
    ("tau2_y", ("tau2_y", "tau2")),
    ("g_y", ("g_y", "g")),
    ("theta_y", ("theta_D_y", "theta_D", "theta_y")),
    ("tau2_q", ("tau2_q",)),
    ("g_q", ("g_q",)),
    ("theta_q", ("theta_q",)),
    ("tau2_r", ("tau2_r",)),
    ("g_r", ("g_r",)),
    ("theta_r", ("theta_r",)),
    ("Lambda", ("Lambda",)),
    ("M", ("M",)),
    ("V", ("V",)),
    ("Q", ("Q",)),
    ("R", ("R",)),
)

DATA_GENERATORS = {
    # Add new data scenarios here if you want the runner to support more cases.
    # Import the generator above, then add it under a case name and dimension.
    # The selected generator must return y_train, y_test, X_train, X_test,
    # n_train, and n_test keys.
    "case1": {
        1: generate_case1_1d,
        2: generate_case1_2d,
    },
    "case2": {
        1: generate_case2_1d,
        2: generate_case2_2d,
    },
}

# Parse command-line options for data size, MCMC settings, outputs, and variants.
def parse_args(argv=None) -> argparse.Namespace:
    """Read command-line options.

    Defaults come from bdr_settings.py. Explicit CLI options override them.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate Case 1 or Case 2 data and run three-chain BDR simulations. "
            "Use --data-cases for the simulator case, "
            "--data-dimensions for the simulator's true D, and "
            "--posterior-dimensions for the BDR sampler's reduced D."
        )
    )
    # Main experiment controls:
    # --sample-size sets n for Data_generation.py before the train/test split.
    # --data-cases selects the Case 1 or Case 2 generator family.
    # --data-dimensions selects the true generator dimension, currently 1 or 2.
    # --posterior-dimensions selects the BDR posterior sampler's reduced D.
    # --layers selects the model depth: 1-layer, 2-layer, or 3-layer.
    parser.add_argument("--sample-size", type=int, help="Total generated samples before train/test split.")
    parser.add_argument('--standardize-x',action=argparse.BooleanOptionalAction,
                        help='Standardize each X column using training-set statistics.')
    parser.add_argument('--standardize-y',action=argparse.BooleanOptionalAction,
                        help='Standardize Y for fitting; report predictions in original Y units.')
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
    parser.add_argument(
        "--data-cases",
        type=str,
        nargs="+",
        choices=sorted(DATA_GENERATORS),
        help="Data-generator case(s) to run. Available: case1 and case2.",
    )
    parser.add_argument(
        "--data-dimensions",
        type=int,
        nargs="+",
        choices=sorted({dimension for generators in DATA_GENERATORS.values() for dimension in generators}),
        help="Data-generator dimension(s). Current Case 1 and Case 2 generators support 1 and 2.",
    )
    parser.add_argument(
        "--posterior-dimensions",
        "--dimensions",
        dest="posterior_dimensions",
        type=int,
        nargs="+",
        help=(
            "Posterior/model reduced dimension(s) D used by the BDR sampler. "
            "--dimensions is kept as a backward-compatible alias."
        ),
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        help="Model depth(s) to run: 1, 2, and/or 3.",
    )
    parser.add_argument(
        "--kernel-type",
        choices=KERNEL_CHOICES,
        help=(
            "Covariance kernel used for all synthetic simulation runs. "
            "Choices: isotropic_squared_exponential, separable_squared_exponential, "
            "isotropic_matern32, separable_matern32."
        ),
    )
    parser.add_argument(
        "--mv-sampler",
        choices=["python", "rstiefel"],
        help=(
            "Backend for posterior M and V matrix-von-Mises-Fisher Gibbs updates. "
            "Use 'rstiefel' to call R rstiefel::rmf.matrix.gibbs via rpy2."
        ),
    )
    parser.add_argument(
        "--rstiefel-rscol",
        type=int,
        help="Optional rscol argument passed to rstiefel::rmf.matrix.gibbs when --mv-sampler rstiefel.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. The configured output root gets a new folder named by run specifications.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip parameter, timing, and prediction figures; metrics have separate controls.")
    parser.add_argument("--metric-plots", action=argparse.BooleanOptionalAction,
                        help="Save Metric_replicate boxplots independently of --no-plots.")
    parser.add_argument("--metric-tables", action=argparse.BooleanOptionalAction,
                        help="Save comparison PDFs, including one per chain; CSVs are always saved.")
    parser.add_argument("--no-save-samples", action="store_true", help="Do not save posterior samples pickle files.")
    parser.add_argument(
        "--include-w-variants",
        action="store_true",
        help="Also run W_Known, No_W, and No_W_Selective variants for each data-case/data-D/posterior-D/layer run.",
    )
    parser.add_argument(
        "--w-variants",
        nargs="+",
        choices=W_VARIANT_CHOICES,
        help=(
            "Specific W/model variants to run. Choose from full, W_Known, "
            "No_W, and No_W_Selective. If omitted, only full runs unless "
            "--include-w-variants is used."
        ),
    )
    parser.add_argument(
        "--variant-dimensions",
        nargs="+",
        metavar="VARIANT=D[,D...]",
        help=(
            "Optional per-variant posterior dimensions, for example "
            "full=1,2,3 No_W_Selective=1,2,3 W_known=1,2. "
            "Variants not listed here use --posterior-dimensions."
        ),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining D/layer runs if one run fails.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print sampler progress.")
    parser.add_argument("--seed", type=int, help="Data generation and initialization seed.")
    parser.add_argument("--train-fraction", type=float, help="Fraction of synthetic observations used for training.")
    parser.add_argument("--plots", action="store_false", dest="no_plots", help="Enable plots.")
    parser.add_argument("--save-samples", action="store_false", dest="no_save_samples", help="Save posterior samples.")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction,
                        help="Run independent model combinations in separate worker processes.")
    parser.add_argument("--max-workers", type=int, help="Maximum simultaneous model processes.")
    parser.add_argument("--threads-per-worker", type=int, help="Numerical-library threads per parallel worker.")
    parser.set_defaults(**runner_defaults())
    args = parser.parse_args(argv)
    supplied = sys.argv[1:] if argv is None else argv
    option_names = {item.split("=", 1)[0] for item in supplied}
    if option_names & {"--posterior-dimensions", "--dimensions", "--w-variants", "--include-w-variants"} and "--variant-dimensions" not in option_names:
        args.variant_dimensions = None
    if "--include-w-variants" in option_names and "--w-variants" not in option_names:
        args.w_variants = None
    return args


def canonical_variant_name(name: str) -> str:
    """Normalize variant names used by --variant-dimensions."""
    aliases = {
        "full": "full",
        "w_known": "W_Known",
        "no_w": "No_W",
        "no_w_selective": "No_W_Selective",
    }
    key = name.strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unknown variant '{name}' in --variant-dimensions. "
            f"Allowed variants: {', '.join(W_VARIANT_CHOICES)}."
        )
    return aliases[key]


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
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                "--variant-dimensions entries must use VARIANT=D[,D...] format, "
                f"got '{entry}'."
            )
        variant_text, dims_text = entry.split("=", 1)
        variant = canonical_variant_name(variant_text)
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


def variant_dimension_pairs(
    args: argparse.Namespace,
    requested_variants: Sequence[Optional[str]],
) -> List[Tuple[Optional[str], int]]:
    """Return selected (variant, posterior_D) combinations in run order."""
    variant_dimensions = getattr(args, "variant_dimensions_map", {})
    if not variant_dimensions:
        return [
            (variant, posterior_D)
            for posterior_D in args.posterior_dimensions
            for variant in requested_variants
        ]

    pairs: List[Tuple[Optional[str], int]] = []
    for variant in requested_variants:
        variant_name = "full" if variant is None else variant
        dims = variant_dimensions.get(variant_name, args.posterior_dimensions)
        pairs.extend((variant, posterior_D) for posterior_D in dims)
    return pairs


# Validate that the requested run can produce at least one saved posterior sample.
def validate_args(args: argparse.Namespace) -> None:
    """Fail early for settings that cannot produce usable posterior samples."""
    if args.sample_size < 8:
        raise ValueError("--sample-size must be at least 8 so train and test splits are non-empty.")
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
    unsupported_data_cases = sorted(set(args.data_cases) - set(DATA_GENERATORS))
    if unsupported_data_cases:
        raise ValueError(f"Unsupported --data-cases values: {unsupported_data_cases}.")
    for data_case in args.data_cases:
        unsupported_data_dims = sorted(set(args.data_dimensions) - set(DATA_GENERATORS[data_case]))
        if unsupported_data_dims:
            raise ValueError(
                f"Unsupported --data-dimensions values for {data_case}: {unsupported_data_dims}."
            )
    if any(D < 1 for D in args.posterior_dimensions):
        raise ValueError("--posterior-dimensions values must be positive integers.")
    if args.rstiefel_rscol is not None and args.rstiefel_rscol < 1:
        raise ValueError("--rstiefel-rscol must be a positive integer when provided.")
    if args.include_w_variants and args.w_variants is not None:
        raise ValueError("Use either --include-w-variants or --w-variants, not both.")
    args.variant_dimensions_map = parse_variant_dimensions(args.variant_dimensions)
    selected_variant_names = {"full" if variant is None else variant for variant in selected_w_variants(args)}
    unselected = set(args.variant_dimensions_map) - selected_variant_names
    if unselected:
        names = ", ".join(sorted(unselected))
        raise ValueError(
            f"--variant-dimensions specified {names}, but those variants are not selected by --w-variants "
            "or --include-w-variants."
        )


# Convert CLI W variant choices into internal variant values used by run_one.
def selected_w_variants(args: argparse.Namespace) -> List[Optional[str]]:
    """Return requested variants, using None internally for the full model."""
    if args.w_variants is not None:
        variant_names = list(args.w_variants)
    elif args.include_w_variants:
        variant_names = ["full", *W_VARIANTS]
    else:
        variant_names = ["full"]

    unique_names: List[str] = []
    for name in variant_names:
        if name not in unique_names:
            unique_names.append(name)

    return [None if name == "full" else name for name in unique_names]


# Convert numpy arrays, numpy scalars, paths, and nested containers to JSON-safe values.
def to_jsonable(value: Any) -> Any:
    """Convert numpy/path objects into JSON-serializable Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


# Save a mapping as formatted JSON, creating the output folder first.
def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON file and create its parent directory if needed."""
    path = artifact_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, sort_keys=True)


# Run a plotting function defensively so diagnostics do not stop completed sampling.
def safe_plot(description: str, plotter, *args, **kwargs) -> None:
    """Run one plotting function without letting plot failures hide samples."""
    try:
        plotter(*args, **kwargs)
    except Exception as exc:  # pragma: no cover - plotting should not stop sampling outputs
        print(f"Warning: skipped {description} ({exc})", file=sys.stderr)


# Return the first available value when full and variant samplers use different keys.
def first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Optional[Any]:
    """Return the first value found among several possible key names."""
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


# Collect one sampled parameter from every chain and reshape it for plotting.
def sample_chains_for_key(
    results: Mapping[str, Any],
    aliases: Sequence[str],
    max_components: int = 12,
) -> Optional[List[np.ndarray]]:
    """Extract one parameter across chains, flattening matrices for plots."""
    chains = []
    for samples in results.get("chains_samples", []):
        value = first_present(samples, aliases)
        if value is None:
            return None
        arr = np.asarray(value, dtype=float)
        if arr.size == 0:
            return None
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 1:
            arr = arr.reshape(arr.shape[0], -1)
            arr = arr[:, :max_components]
        chains.append(arr)
    return chains or None


# Create trace, density, ACF, and prediction plots for W-variant sampler results.
def create_runner_diagnostics(results: Mapping[str, Any], y_test: np.ndarray, output_dir: Path,
                              *, include_metrics=True) -> None:
    """Create diagnostics for variant outputs using shared plotting functions.

    Multichain samplers already export individual parameter/component traces.
    Ensure those exist for direct callers, then add density, ACF and prediction
    plots using the variants' different metric keys.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results.get("matrix_entry_plot_files"):
        from BDR_matrix_entry_plots import write_matrix_entry_plots
        write_matrix_entry_plots(results["chains_samples"], output_dir)

    from BDR_result_plots import write_result_plots
    write_result_plots(results, output_dir, y_test=y_test,
                       legacy_prediction='actual_vs_predicted.pdf', include_metrics=include_metrics)
    if not results.get('timing_plot_files'):
        from BDR_timing_plots import write_sampling_timing_plots
        timing_plots = write_sampling_timing_plots(results,output_dir)
        if isinstance(results,dict):
            results['timing_plot_files'] = timing_plots


# Save the generated SVD/matrix-Langevin initial values and priors for reproducibility.
def save_initial_values_and_priors(
    config: Mapping[str, Any],
    output_dir: Path,
    init_values: Mapping[str, Any],
) -> None:
    """Persist SVD/matrix-Langevin initial values used to start the run."""
    array_keys = [
        "W_init",
        "W_fixed",
        "M_init",
        "V_init",
        "Lambda_init",
        "prior_M",
        "prior_V",
        "prior_Lambda",
        "Q_init",
        "R_init",
        *(f"{name}_{level}_init" for name in ("tau2", "g", "theta")
          for level in ("y", "q", "r")[:int(config.get("layer", 3))]),
    ]
    arrays = {
        key: np.asarray(config.get(key, init_values.get(key)))
        for key in array_keys
        if config.get(key, init_values.get(key)) is not None
    }
    if arrays:
        np.savez(artifact_path(output_dir / "initial_values_and_priors.npz"), **arrays)


# Build the compact JSON summary for one completed data-case/data-D/posterior-D/layer/variant run.
def summarize_results(
    results: Mapping[str, Any],
    *,
    data_case: str,
    data_dim: int,
    posterior_D: int,
    layer: int,
    seed: int,
    run_dir: Path,
    config: Mapping[str, Any],
    data: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the compact per-run summary saved as results_summary.json."""
    return {
        "run_id": run_dir.name, "run_mode": "simulation",
        "data_case": data_case,
        "data_dim": data_dim,
        "posterior_D": posterior_D,
        "D": posterior_D,
        "data_generator": f"{data_case}_{data_dim}d",
        "layer": layer,
        "variant": config.get("variant", "full") or "full",
        "W_fixed_source": "data_generation_true_W" if config.get("variant") == "W_Known" else None,
        "mv_sampler": config.get("mv_sampler", "python"),
        "use_tf_gradients": config.get("use_tf_gradients", False),
        "lambda_sampler": results.get("lambda_sampler", config.get("lambda_sampler", "slice_laplace")),
        "rstiefel_rscol": config.get("rstiefel_rscol"),
        "kernel_type": config["kernel_type"],
        "seed": seed,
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
        "n_train": int(data["n_train"]),
        "n_test": int(data["n_test"]),
        "X_train_shape": list(data["X_train"].shape),
        "X_test_shape": list(data["X_test"].shape),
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


# Write the top-level CSV that compares all requested data-case/data-D/posterior-D/layer/variant runs.
def write_aggregate_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write the top-level CSV that compares data-case/data-D/posterior-D/layer/variant runs."""
    rows = list(rows)
    chain_count = max((len(row.get('tc_minutes_per_chain') or []) for row in rows), default=0)
    fieldnames = [
        "data_case",
        "data_dim",
        "posterior_D",
        "layer",
        "variant",
        "kernel_type",
        "mv_sampler",
        "lambda_sampler",
        "rstiefel_rscol",
        "status",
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


# Convert one run summary into the normalized row format used in simulation_summary.csv.
def aggregate_row(summary: Mapping[str, Any], status: str, error: str = "") -> Dict[str, Any]:
    """Convert a per-run summary into one CSV row."""
    metrics = summary.get("metrics_summary", {})

    # Extract a metric mean while accepting lowercase full-model keys and uppercase variant keys.
    def metric_mean(name: str) -> Any:
        metric = metrics.get(name, metrics.get(name.upper(), metrics.get(name.capitalize(), {})))
        if isinstance(metric, Mapping):
            return metric.get("mean", "")
        return ""

    return {
        "data_case": summary.get("data_case"),
        "data_dim": summary.get("data_dim"),
        "posterior_D": summary.get("posterior_D", summary.get("D")),
        "layer": summary.get("layer"),
        "variant": summary.get("variant", "full"),
        "kernel_type": summary.get("kernel_type"),
        "mv_sampler": summary.get("mv_sampler", "python"),
        "lambda_sampler": summary.get("lambda_sampler", "slice_laplace"),
        "rstiefel_rscol": summary.get("rstiefel_rscol"),
        "status": status,
        "tc_minutes": summary.get("tc_minutes"),
        "tc_minutes_per_chain": summary.get("tc_minutes_per_chain"),
        "chain_metric_rows": summary.get("chain_metric_rows", []),
        "rmspe_mean": metric_mean("rmspe"),
        "nsme_mean": metric_mean("nsme"),
        "crps_mean": metric_mean("crps"),
        "score_mean": metric_mean("score"),
        "bic_mean": metric_mean("bic"),
        "mlppd_mean": metric_mean("mlppd"),
        "cp_mean": metric_mean("cp"),
        "alci_mean": metric_mean("alci"),
        "total_seconds": float(np.sum(summary.get("computation_times", []))),
        "output_dir": summary.get("output_dir"),
        "report_rows": summary.get("report_rows", {}),
        "error": error,
    }


# Generate posterior-D SVD/matrix-Langevin initial W, M, Lambda, V, prior_M, and prior_V.
def build_initial_values(posterior_D: int, p: int, seed: int, *, n_train=None, layer=None,
                         run_mode="simulation", data_dim=None, true_W=None, variant="full") -> Dict[str, Any]:
    """Generate M, Lambda, V, W, prior_M, and prior_V from the SVD strategy."""
    values = (settings.matrix_initial_values(p=p,D=posterior_D,seed=seed,run_mode=run_mode,
                                             data_dim=data_dim,true_W=true_W)
              if variant in (None,'full') else {})
    if n_train is not None and layer is not None:
        values.update(custom_initial_values(p=p, D=posterior_D, n_train=n_train, layer=layer))
        values = validate_initial_values(values,p=p,D=posterior_D,n_train=n_train,layer=layer)
    return values


# An isotropic output GP has one lengthscale at every projection dimension.
def theta_init_for_dimension(posterior_D: int, kernel_type=None) -> Any:
    from kernel_parameters import lengthscale_initial_value
    return lengthscale_initial_value(THETA_INIT,posterior_D,kernel_type or settings.KERNEL_TYPE)


# Assemble the exact keyword arguments sent into run_multichain_analysis.
def build_config(
    args: argparse.Namespace,
    posterior_D: int,
    layer: int,
    p: int,
    n_train: int,
    output_dir: Path,
    init_values: Mapping[str, Any],
    true_W: Optional[np.ndarray] = None,
    variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the exact keyword arguments passed to run_multichain_analysis.

    Full models use the preset builders from run_multichains.py and receive
    W/M/V/Lambda initial values because W is sampled.

    W variants do not sample W:
    - W_Known fixes W at the true W returned by the data generator.
    - No_W uses X directly, so no W argument is passed.
    - No_W_Selective uses the first D columns of X.

    The prior and initial hyperparameter constants are kept the same for every
    model family so the output folders are comparable.
    """
    if variant is not None:
        config: Dict[str, Any] = {
            "D": posterior_D,
            "layer": layer,
            "variant": variant,
            "n_chains": args.n_chains,
            "n_iterations": args.n_iterations,
            "burn_in": args.burn_in,
            "thin": args.thin,
            "sample_predictive_responses": args.sample_predictive_responses,
            "standardize_x":args.standardize_x,"standardize_y":args.standardize_y,
            "predictive_seed": args.seed if args.predictive_seed is None else args.predictive_seed,
            "marginal_predictive": args.marginal_predictive,
            "marginal_predictive_pool_chains": args.marginal_predictive_pool_chains,
            "marginal_predictive_dpi": args.marginal_predictive_dpi,
            "marginal_predictive_save_plots": not args.no_plots,
            "kernel_type": args.kernel_type,
            "mv_sampler": args.mv_sampler,
            "lambda_sampler": args.lambda_sampler,
            "rstiefel_rscol": args.rstiefel_rscol,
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
            "theta_y_init": THETA_INIT,
            "theta_q_init": THETA_INIT,
            "theta_r_init": THETA_INIT,
            "output_dir": str(output_dir),
            "save_samples": not args.no_save_samples,
            "save_metric_plots": False,  # Export metric figures separately from diagnostics.
            # Variant diagnostic functions have different prediction keys; the
            # runner creates variant plots after sampling using the shared plot API.
            "save_plots": False,
            "compute_parameter_diagnostics": args.parameter_diagnostics,
            "verbose": args.verbose,
        }
        if variant == "W_Known":
            if true_W is None:
                raise ValueError("W_Known requires the true W returned by the data generator.")
            true_W = np.asarray(true_W)
            if true_W.shape != (p, posterior_D):
                raise ValueError(
                    f"W_Known requires true W shape ({p}, {posterior_D}), got {true_W.shape}. "
                    "Use matching --data-dimensions and --posterior-dimensions for W_Known."
                )
            # Fix W at the true projection matrix from Data_generation.py.
            # There will be no posterior W samples because W is known/fixed.
            config["W_fixed"] = true_W
        elif variant == "No_W_Selective":
            # Use the first posterior_D input columns. Change this line if you
            # want a different subset, for example np.array([0, 3]) for D=2.
            config["column_indices"] = np.arange(posterior_D)
        config.update(model_settings(posterior_D, full=False, initial_values=init_values,kernel_type=args.kernel_type))
        return config

    # Full BDR model: W is sampled, so pass the SVD/matrix-Langevin initial
    # values and priors into the existing full-model configuration builder.
    config_overrides = {
        "n_chains": args.n_chains,
        "n_iterations": args.n_iterations,
        "burn_in": args.burn_in,
        "thin": args.thin,
        "sample_predictive_responses": args.sample_predictive_responses,
        "standardize_x":args.standardize_x,"standardize_y":args.standardize_y,
        "predictive_seed": args.seed if args.predictive_seed is None else args.predictive_seed,
        "marginal_predictive": args.marginal_predictive,
        "marginal_predictive_pool_chains": args.marginal_predictive_pool_chains,
        "marginal_predictive_dpi": args.marginal_predictive_dpi,
        "marginal_predictive_save_plots": not args.no_plots,
        "kernel_type": args.kernel_type,
        "mv_sampler": args.mv_sampler,
        "lambda_sampler": args.lambda_sampler,
        "rstiefel_rscol": args.rstiefel_rscol,
        "W_init": init_values["W_init"],
        "M_init": init_values["M_init"],
        "V_init": init_values["V_init"],
        "Lambda_init": init_values["Lambda_init"],
        "prior_M": init_values["prior_M"],
        "prior_V": init_values["prior_V"],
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
        "theta_y_init": theta_init_for_dimension(posterior_D,args.kernel_type),
        "theta_q_init": theta_init_for_dimension(posterior_D),
        "theta_r_init": theta_init_for_dimension(posterior_D),
        "output_dir": str(output_dir),
        "save_samples": not args.no_save_samples,
        "save_metric_plots": False,
        "save_plots": not args.no_plots,
        "compute_parameter_diagnostics": args.parameter_diagnostics,
        "verbose": args.verbose,
    }
    config_overrides.update(model_settings(posterior_D, full=True, initial_values=init_values,kernel_type=args.kernel_type))
    if (posterior_D, layer) in CONFIG_FUNCTIONS:
        config = get_config_for(D=posterior_D, layer=layer, **config_overrides)
    else:
        # get_config_for falls back to generic p=10/n_train=100 values, so use
        # get_default_config directly when there is no preset for this D.
        config = get_default_config(D=posterior_D, layer=layer, n_train=n_train, p=p)
        config.update(config_overrides)
    return config


# Create a stable output directory name for a full or W-variant run.
def run_name_for(
    data_case: str,
    data_dim: int,
    posterior_D: int,
    layer: int,
    sample_size: int,
    variant: Optional[str] = None,
) -> str:
    """Create stable output folder names for full and variant runs."""
    return simulation_run_name(data_case, data_dim, posterior_D, layer, sample_size, variant)


# Execute one complete simulation: generate data, initialize, sample, summarize, and plot.
def run_one(
    args: argparse.Namespace,
    data_case: str,
    data_dim: int,
    posterior_D: int,
    layer: int,
    variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one data-case/data-D/posterior-D/layer/model-variant combination end to end."""
    model_started = time.perf_counter()
    run_name = run_name_for(data_case, data_dim, posterior_D, layer, args.sample_size, variant)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Data generation is repeated per run so every output folder is
    # self-contained. The fixed seed keeps the train/test split identical.
    data = DATA_GENERATORS[data_case][data_dim](n=args.sample_size, seed=args.seed, train_ratio=args.train_fraction)
    p = int(data["X_train"].shape[1])
    if posterior_D > p:
        raise ValueError(
            f"posterior_D={posterior_D} cannot exceed the input dimension p={p} "
            f"from the data_dim={data_dim} generator."
        )

    # Full models use settings-based SVD/matrix-Langevin draws. Variants skip
    # unused matrix draws and share the per-chain Normal Q/R initialization.
    init_values = build_initial_values(
        posterior_D=posterior_D, p=p, seed=args.seed, n_train=int(data["n_train"]), layer=layer,
        run_mode="simulation", data_dim=data_dim, true_W=data.get("W"), variant=variant,
    )
    config = build_config(
        args,
        posterior_D=posterior_D,
        layer=layer,
        p=p,
        n_train=int(data["n_train"]),
        output_dir=run_dir,
        init_values=init_values,
        true_W=np.asarray(data.get("W")) if "W" in data else None,
        variant=variant,
    )
    config_log = {
        **config,
        "execution": execution_metadata(args),
        "run_id": run_name, "run_mode": "simulation", "sample_size": args.sample_size,
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "settings_file": settings.__file__,
        "metric_plots": args.metric_plots, "metric_tables": args.metric_tables,
        "gp_numerical_jitter": float(getattr(settings, 'GP_NUMERICAL_JITTER', 1e-8)),
        "gp_prior_draw_method": GP_PRIOR_DRAW_METHOD,
        "data_case": data_case,
        "data_dim": data_dim,
        "posterior_D": posterior_D,
        "W_fixed_source": "data_generation_true_W" if variant == "W_Known" else None,
        "lambda_gamma_shape": LAMBDA_GAMMA_SHAPE,
        "lambda_gamma_rate": LAMBDA_GAMMA_RATE,
        "initialization": settings.initialization_description(run_mode="simulation",data_dim=data_dim,
            D=posterior_D,layer=layer,variant=variant),
    }
    write_json(run_dir / "config_used.json", config_log)

    print(f"\nRunning {run_name}")
    print(f"  data: X_train={data['X_train'].shape}, X_test={data['X_test'].shape}")
    print(f"  dimensions: data_case={data_case}, data_dim={data_dim}, posterior_D={posterior_D}, layer={layer}")
    if variant:
        print(f"  variant: {variant}")
    print(f"  kernel: {args.kernel_type}, chains={args.n_chains}, iterations={args.n_iterations}")
    print(f"  M/V sampler: {args.mv_sampler}" + (f" (rscol={args.rstiefel_rscol})" if args.rstiefel_rscol else ""))
    print(f"  Lambda sampler: {args.lambda_sampler if variant is None else 'not applicable'}")
    if variant is None:
        print(f"  W gradient request: {'TensorFlow' if args.use_tf_gradients else 'NumPy analytical'}")

    seed_r_for_model(args, full=variant is None)
    results = run_multichain_analysis(
        Y_train=data["y_train"],
        X_train=data["X_train"],
        Y_test=data["y_test"],
        X_test=data["X_test"],
        **config,
    )

    finish_model(results, data, config_log, run_dir, args=args, model_started=model_started)

    summary = summarize_results(
        results,
        data_case=data_case,
        data_dim=data_dim,
        posterior_D=posterior_D,
        layer=layer,
        seed=args.seed,
        run_dir=run_dir,
        config=config,
        data=data,
    )
    summary["execution"] = execution_metadata(args)
    summary['data_standardization']=results.get('data_standardization',{})
    summary.update(results['runtime_summary'])
    summary['report_rows'] = results['report_rows']
    summary['reports'] = results['report_folders']
    write_json(run_dir / "results_summary.json", summary)

    return summary


# Expand selected settings into independent, complete model jobs.
def build_jobs(args):
    jobs = []
    pairs = variant_dimension_pairs(args, selected_w_variants(args))
    for data_case in args.data_cases:
        for data_dim in args.data_dimensions:
            for variant, posterior_D in pairs:
                for layer in args.layers:
                    directory = args.output_dir / run_name_for(data_case, data_dim, posterior_D, layer, args.sample_size, variant)
                    job = {
                        "index": len(jobs), "mode": "simulation", "output_dir": str(directory),
                        "selection": {"data_case": data_case, "data_dim": data_dim,
                                      "posterior_D": posterior_D, "layer": layer, "variant": variant},
                        "partial_summary": {
                            "data_case": data_case, "data_dim": data_dim,
                            "posterior_D": posterior_D, "D": posterior_D, "layer": layer,
                            "variant": variant or "full", "kernel_type": args.kernel_type,
                            "mv_sampler": args.mv_sampler, "lambda_sampler": args.lambda_sampler,
                            "rstiefel_rscol": args.rstiefel_rscol, "output_dir": str(directory),
                            "computation_times": [], "metrics_summary": {},
                        },
                    }
                    if variant == "W_Known" and posterior_D != data_dim:
                        job["skip_reason"] = (
                            f"Skipped W_Known: true data dimension is {data_dim}, fitted dimension is {posterior_D}. "
                            "The oracle requires matching dimensions."
                        )
                    jobs.append(job)
    return jobs


def run_job(args, job):
    """Execute one model; callers retain successful jobs when another fails."""
    try:
        summary = run_one(args, **job["selection"])
        return {"status": "ok", "summary": summary}
    except Exception as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        print(f"Failed {Path(job['output_dir']).name}: {error}", file=sys.stderr, flush=True)
        return failed_job(job, error, traceback.format_exc())


def prepare_output_directory(args):
    """Group default-root runs by their resolved CLI/settings specifications."""
    output = args.output_dir.resolve()
    if output != Path(settings.SIMULATION_OUTPUT_DIR).resolve():
        output.mkdir(parents=True, exist_ok=True)
        return output  # An explicit custom directory keeps its exact location.
    fields = ('sample_size','train_fraction','n_iterations','burn_in','thin','n_chains',
              'seed','kernel_type','mv_sampler','lambda_sampler','standardize_x','standardize_y')
    configurations = [{**{key:getattr(args,key) for key in fields}, **job['selection'],
                       'eps_hmc':settings.HMC_STEP_SIZE, 'T_step_hmc':settings.HMC_STEPS}
                      for job in build_jobs(args)]
    group = output/simulation_batch_name(configurations)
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
        'run_mode':'simulation', 'group_directory':str(group), 'batch_directory':str(directory),
        'models':configurations, 'settings_file':str(Path(settings.__file__).resolve()),
    })
    print(f'Simulation output folder: {directory}', flush=True)
    return directory


def main() -> int:
    """Run selected combinations sequentially or in bounded worker processes."""
    args = parse_args()
    validate_experiment_settings(args)
    validate_args(args)
    args.output_dir = prepare_output_directory(args)
    rows = {}
    csv_path = args.output_dir / "simulation_summary.csv"

    def collect(job, outcome):
        summary = outcome.get("summary", job["partial_summary"])
        rows[job["index"]] = aggregate_row(summary, status=outcome["status"], error=outcome.get("error", ""))
        write_aggregate_csv(csv_path, [rows[index] for index in sorted(rows)])

    jobs = build_jobs(args)
    run_job_batch(args, jobs, run_job, collect)
    ordered_rows = [rows[index] for index in sorted(rows)]
    write_aggregate_csv(csv_path, ordered_rows)
    write_batch_reports(ordered_rows, args.output_dir, write_pdf=args.metric_tables)
    comparisons = generate_batch_comparisons(jobs, ordered_rows)
    if comparisons:
        write_json(args.output_dir / "results_plot.json", comparisons)
    print(f"\nSimulation summary written to: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
