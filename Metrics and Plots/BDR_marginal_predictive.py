"""Sampled marginal predictive summaries, separate from Gaussian approximations.

For each retained posterior state s and test observation i, draw one response
from N(mu[s, i], variance[s, i]). Quantiles across these responses approximate
the marginal posterior predictive mixture. No Normal distribution is fitted to
the combined draws. Existing conditional/Gaussian metrics are not modified.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from run_artifacts import artifact_path
from typing import Any, Dict, Mapping

import numpy as np

from BDR_metrics import compute_ALCI, compute_CP, compute_RMSPE, compute_normal_predictive_case


QUANTILE_LEVELS = (0.025, 0.5, 0.975)


def _summarize_draws(draws, y_true, chain):
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != y_true.size or not draws.shape[0]:
        raise ValueError(f"Chain {chain}: expected predictive samples with shape (n_retained, n_test).")
    if not np.isfinite(draws).all():
        raise ValueError(f"Chain {chain}: predictive samples must be finite.")
    quantiles = np.quantile(draws, QUANTILE_LEVELS, axis=0).T
    lower, median, upper = quantiles.T
    return {
        "chain": chain,
        "n_samples": int(draws.shape[0]),
        "n_test": int(y_true.size),
        "y_true": y_true.copy(),
        "y_pred_samples": draws,
        "y_pred_median": median,
        "y_pred_quantiles": quantiles,
        "covered": (lower <= y_true) & (y_true <= upper),
        "metrics": {
            "cp": float(compute_CP(y_true, lower, upper)),
            "alci": float(compute_ALCI(lower, upper)),
            "rmspe": float(compute_RMSPE(y_true, median)),
        },
    }


def compute_marginal_predictive(
    results: Mapping[str, Any], y_true, *, seed=42, pool_chains=False,
) -> Dict[str, Any]:
    """Return new result keys without changing the supplied model results.

    Reuse the existing Normal-response samples when their seed matches. When
    absent, the existing sampler supplies one response per state with private
    per-chain RNG streams. Burn-in/thinning have already been applied.
    Each chain is summarized separately. Optional pooling concatenates states
    across chains, weighting every retained state equally.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    if not y_true.size or not np.isfinite(y_true).all():
        raise ValueError("Marginal predictive summaries require finite, nonempty test responses.")
    source = results.get("chains_normal_predictive")
    reused = bool(source) and results.get("normal_predictive_summary", {}).get("seed") == seed
    if not reused:
        source = compute_normal_predictive_case(results["chains_metrics"], y_true, seed)["chains_normal_predictive"]
    if not source:
        raise ValueError("Marginal predictive summaries require at least one retained chain.")
    chains = [
        _summarize_draws(chain["y_pred_samples"], y_true, idx)
        for idx, chain in enumerate(source, start=1)
    ]
    pooled = _summarize_draws(
        np.concatenate([chain["y_pred_samples"] for chain in chains], axis=0), y_true, "pooled",
    ) if pool_chains else None

    def compact(chain):
        return {key: chain[key] for key in ("chain", "n_samples", "n_test", "metrics")}

    return {
        "chains_marginal_predictive": chains,
        "pooled_marginal_predictive": pooled,
        "marginal_predictive_summary": {
            "method": "sampled_marginal_posterior_predictive",
            "point_prediction": "median",
            "quantile_levels": list(QUANTILE_LEVELS),
            "draws_per_retained_state": 1,
            "conditional_sampling": "independent_pointwise_normal",
            "seed": int(seed),
            "reused_normal_predictive_draws": reused,
            "pooling": "concatenate_retained_states" if pool_chains else "per_chain",
            "chains": [compact(chain) for chain in chains],
            "pooled": compact(pooled) if pooled is not None else None,
        },
    }


def write_marginal_predictive(
    results: Mapping[str, Any], output_dir, *, title="GP-BDR", save_plots=True,
    save_draws=True, dpi=600,
) -> Dict[str, str]:
    """Write only the additional prediction method's figures and reports.

    output_dir is the model's existing run directory. All added artifacts go
    into its marginal_predictive subdirectory. CSV/JSON remain available when
    plots or posterior sample files are disabled.
    """
    if not results.get("chains_marginal_predictive"):
        return {}
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("Marginal predictive plot dpi must be a positive integer.")
    output_dir = Path(output_dir) / "marginal_predictive"
    output_dir.mkdir(parents=True, exist_ok=True)
    chains = list(results["chains_marginal_predictive"])
    if results.get("pooled_marginal_predictive") is not None:
        chains.append(results["pooled_marginal_predictive"])
    paths = {}
    for name, columns in (
        ("metrics", ["chain", "n_samples", "n_test", "CP", "ALCI", "RMSPE"]),
        ("predictions", ["chain", "test_index", "actual", "q025", "q50", "q975", "covered"]),
    ):
        path = artifact_path(output_dir / f"{name}.csv")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for chain in chains:
                if name == "metrics":
                    writer.writerow({
                        "chain": chain["chain"], "n_samples": chain["n_samples"],
                        "n_test": chain["n_test"],
                        **{key.upper(): value for key, value in chain["metrics"].items()},
                    })
                else:
                    for idx, (actual, quantiles, covered) in enumerate(zip(
                        chain["y_true"], chain["y_pred_quantiles"], chain["covered"],
                    )):
                        writer.writerow({
                            "chain": chain["chain"], "test_index": idx, "actual": actual,
                            **dict(zip(("q025", "q50", "q975"), quantiles)), "covered": bool(covered),
                        })
        paths[name + "_csv"] = str(path)
    summary_path = artifact_path(output_dir / "summary.json")
    summary_path.write_text(json.dumps(results["marginal_predictive_summary"], indent=2), encoding="utf-8")
    paths["summary_json"] = str(summary_path)
    if save_draws:
        path = artifact_path(output_dir / "predictive_samples.npz")
        np.savez_compressed(path, y_test=chains[0]["y_true"], **{
            f"chain_{chain['chain']}": chain["y_pred_samples"]
            for chain in results["chains_marginal_predictive"]
        })
        paths["predictive_samples_npz"] = str(path)
    if save_plots:
        from BDR_plot import plot_marginal_actual_vs_predicted

        for chain in chains:
            label = f"Chain {chain['chain']}" if chain["chain"] != "pooled" else "Pooled chains"
            stem = artifact_path(output_dir / f"chain_{chain['chain']}_actual_vs_predicted")
            plot_marginal_actual_vs_predicted(
                chain["y_true"], chain["y_pred_quantiles"],
                title=f"{title}\n{label}", save_stem=stem, dpi=dpi,
                chain_id=None if chain['chain'] == 'pooled' else int(chain['chain']),
            )
            paths[f"chain_{chain['chain']}_png"] = str(stem.with_suffix(".png"))
            paths[f"chain_{chain['chain']}_pdf"] = str(stem.with_suffix(".pdf"))
    return paths
