"""Gaussian-mixture evaluation and full latent-layer predictive simulation.

Kernel definitions match the repository's sampled GP models, including the
distinct isotropic-SE (theta) and separable-SE (theta squared) conventions.
No sampler, existing prediction function, or saved result is changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, ndtr


def _matmul(a, b):
    # Some macOS BLAS builds leave spurious floating-point status flags behind.
    # Check the actual numerical result instead of hiding nonfinite outputs.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        value = a @ b
    if not np.isfinite(value).all():
        raise FloatingPointError("Matrix multiplication produced nonfinite predictive values.")
    return value


def correlation(a, b, theta, kernel):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("GP inputs must have compatible (observations, dimensions) shapes.")
    lengths = np.asarray(theta, dtype=float).reshape(-1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Lengthscales must be finite and positive.")
    if kernel.startswith("isotropic_"):
        if lengths.size != 1:
            if not np.all(lengths == lengths[0]):
                raise ValueError("An isotropic GP requires one shared lengthscale.")
        squared = cdist(a, b, metric="sqeuclidean")
        if kernel == "isotropic_squared_exponential":
            return np.exp(-squared / (2 * lengths[0]))
        if kernel == "isotropic_matern32":
            distance = np.sqrt(squared + 1e-12) / lengths[0]
            distance *= np.sqrt(3.)
            return (1 + distance) * np.exp(-distance)
    elif kernel.startswith("separable_"):
        if lengths.size not in (1, a.shape[1]):
            raise ValueError("Separable lengthscales must be scalar or match input dimensions.")
        squared = cdist(a / lengths, b / lengths, metric="sqeuclidean")
        if kernel == "separable_squared_exponential":
            return np.exp(-squared / 2)
        if kernel == "separable_matern32":
            distance = np.sqrt(3 * np.maximum(squared, 1e-12))
            return (1 + distance) * np.exp(-distance)
    raise ValueError(f"Unsupported saved covariance kernel: {kernel}")


def covariance_factor(covariance):
    """Factor a covariance without silently replacing a failed GP prediction."""
    covariance = np.asarray(covariance, dtype=float)
    if not np.isfinite(covariance).all():
        raise FloatingPointError("Nonfinite predictive covariance.")
    covariance = (covariance + covariance.T) / 2
    try:
        return cholesky(covariance, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        scale = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
        tolerance = 100 * len(values) * np.finfo(float).eps * scale
        if values[0] < -tolerance:
            raise np.linalg.LinAlgError(
                f"Predictive covariance is indefinite (minimum eigenvalue {values[0]:.6g}).")
        # Tiny negative eigenvalues from subtraction are rounded to zero.
        return vectors * np.sqrt(np.maximum(values, 0))[None, :]


def conditional_gp(train_x, train_y, test_x, theta, g, tau2, kernel, jitter):
    """Return conditional moments, including full covariance between test points."""
    if not np.isfinite([g, tau2, jitter]).all() or g < 0 or tau2 <= 0 or jitter < 0:
        raise ValueError("GP variance must be positive; nugget/jitter must be nonnegative.")
    covariance = correlation(train_x, train_x, theta, kernel)
    covariance[np.diag_indices_from(covariance)] += g + jitter
    factor = cholesky(covariance, lower=True, check_finite=False)
    cross = correlation(test_x, train_x, theta, kernel)
    alpha = cho_solve((factor, True), train_y, check_finite=False)
    mean = _matmul(cross, alpha)
    projected = solve_triangular(factor, cross.T, lower=True, check_finite=False)
    test_covariance = correlation(test_x, test_x, theta, kernel)
    test_covariance[np.diag_indices_from(test_covariance)] += g + jitter
    covariance = tau2 * (test_covariance - _matmul(projected.T, projected))
    return mean, (covariance + covariance.T) / 2


def _at(samples, index, names, *, dimension=None, default=None):
    name = next((name for name in names if name in samples), None)
    if name is None:
        if default is None:
            raise KeyError(f"Saved posterior lacks {names}.")
        result = np.asarray(default, dtype=float).reshape(-1)
    else:
        result = np.asarray(samples[name][index], dtype=float).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite retained parameter: {name or names[0]} at draw {index}.")
    if dimension is not None:
        if result.size == 1:
            return np.full(dimension, result[0])
        if result.size != dimension:
            raise ValueError(f"{name} has {result.size} entries; expected {dimension}.")
    return result


def _latent_prediction(samples, index, name, train_inputs, test_inputs, kernel, jitter, rng):
    train_latent = np.asarray(samples[name][index], dtype=float)
    if train_latent.ndim == 1:
        train_latent = train_latent[:, None]
    dimension = train_latent.shape[1]
    suffix = name.lower()
    theta = _at(samples, index, (f"theta_{suffix}", f"theta_D_{suffix}"), dimension=dimension)
    g = _at(samples, index, (f"g_{suffix}",), dimension=dimension, default=0.)
    tau2 = _at(samples, index, (f"tau2_{suffix}",), dimension=dimension, default=1.)
    predicted = np.empty((len(test_inputs), dimension))
    for column in range(dimension):
        input_column = column if train_inputs.shape[1] > 1 else 0
        mean, covariance = conditional_gp(
            train_inputs[:, [input_column]], train_latent[:, column],
            test_inputs[:, [input_column]], theta[column], g[column], tau2[column], kernel, jitter)
        predicted[:, column] = mean + _matmul(covariance_factor(covariance), rng.standard_normal(len(mean)))
    return train_latent, predicted


@dataclass
class PredictiveComponents:
    means: np.ndarray
    variances: np.ndarray
    average_covariance: np.ndarray
    joint_log_densities: np.ndarray
    response_samples: np.ndarray
    posterior_indices: np.ndarray


def generate_components(samples, data, *, layer, kernel, jitter, seed=42,
                        latent_draws=1, response_draws=1, max_draws=None, progress=None,
                        timings=None):
    """Integrate posterior parameters AND test latent variables by simulation.

    Latent GP columns follow the fitted model's coordinatewise hierarchy.
    Each latent vector is drawn jointly over test locations; outer response
    draws are also joint, so the full-mixture moment score preserves dependence.
    If supplied, timings separates conditional prediction from the additional
    response sampling and component joint densities used by the other reports.
    """
    started = time.perf_counter()
    additional_seconds = 0.
    tau_name = next((name for name in ("tau2_y", "tau2") if name in samples), None)
    if tau_name is None:
        raise ValueError("Prediction requires retained outer tau2 states.")
    retained = len(samples[tau_name])
    indices = np.arange(retained)
    if max_draws is not None and max_draws < retained:
        indices = np.linspace(0, retained - 1, max_draws, dtype=int)
    if not len(indices) or latent_draws < 1 or response_draws < 1 or layer not in (1, 2, 3):
        raise ValueError("Prediction requires retained draws, positive sampling counts and layer 1, 2 or 3.")
    latent_draws = latent_draws if layer > 1 else 1
    count, size = len(indices) * latent_draws, len(data["y_test"])
    means, variances = np.empty((count, size)), np.empty((count, size))
    average_covariance = np.zeros((size, size))
    joint_log_densities = np.empty(count)
    response_samples = np.empty((count * response_draws, size))
    streams = np.random.SeedSequence(seed).spawn(2)
    latent_rng, response_rng = (np.random.default_rng(stream) for stream in streams)
    fixed_projection = None
    if "W" not in samples:
        if "W_fixed" in samples:
            W = np.asarray(samples["W_fixed"], dtype=float)
            fixed_projection = (_matmul(data["X_train"], W), _matmul(data["X_test"], W))
            if "Z" in samples and not np.allclose(samples["Z"], fixed_projection[0], rtol=1e-10, atol=1e-12):
                raise ValueError("Recovered training projection differs from the saved Oracle inputs.")
        elif "column_indices" in samples:
            columns = np.asarray(samples["column_indices"], dtype=int)
            fixed_projection = (data["X_train"][:, columns], data["X_test"][:, columns])
            if "X_selected" in samples and not np.allclose(samples["X_selected"], fixed_projection[0], rtol=1e-10, atol=1e-12):
                raise ValueError("Recovered training columns differ from saved W/o inputs.")
        else:
            raise ValueError("Saved model lacks W, W_fixed, or selected input columns.")
    cursor = 0
    for position, index in enumerate(indices):
        if fixed_projection is None:
            W = np.asarray(samples["W"][index], dtype=float)
            if not np.isfinite(W).all():
                raise ValueError(f"Nonfinite W at retained draw {index}.")
            projected_train, projected_test = _matmul(data["X_train"], W), _matmul(data["X_test"], W)
        else:
            projected_train, projected_test = fixed_projection
        theta = _at(samples, index, ("theta_y", "theta_D_y", "theta_D"))
        # The fitted kernel factory takes the first entry for an isotropic
        # kernel, including legacy files that stored redundant theta columns.
        if kernel.startswith("isotropic_"):
            theta = theta[:1]
        g = float(_at(samples, index, ("g_y", "g"))[0])
        tau2 = float(_at(samples, index, ("tau2_y", "tau2"))[0])
        for _ in range(latent_draws):
            train_inputs, test_inputs = projected_train, projected_test
            if layer == 3:
                train_inputs, test_inputs = _latent_prediction(
                    samples, index, "R", train_inputs, test_inputs, kernel, jitter, latent_rng)
            if layer >= 2:
                train_inputs, test_inputs = _latent_prediction(
                    samples, index, "Q", train_inputs, test_inputs, kernel, jitter, latent_rng)
            mean, covariance = conditional_gp(
                train_inputs, data["y_train"], test_inputs, theta, g, tau2, kernel, jitter)
            mean = mean * data["y_scale"] + data["y_mean"]
            covariance *= data["y_scale"] ** 2
            means[cursor], variances[cursor] = mean, np.diag(covariance)
            if np.any(variances[cursor] <= 0):
                raise ValueError(f"Nonpositive response predictive variance at retained draw {index}.")
            average_covariance += covariance / count
            # These operations are unnecessary for the moment-matched Gaussian.
            additional_started = time.perf_counter()
            factor = covariance_factor(covariance)
            # A full joint density is kept separately from the pointwise score.
            try:
                triangular = cholesky(covariance, lower=True, check_finite=False)
                residual = solve_triangular(triangular, data["y_test"] - mean,
                                            lower=True, check_finite=False)
                joint_log_densities[cursor] = -.5 * (size * np.log(2 * np.pi)
                    + 2 * np.log(np.diag(triangular)).sum() + residual @ residual)
            except np.linalg.LinAlgError:
                joint_log_densities[cursor] = np.nan
            start = cursor * response_draws
            response_samples[start:start + response_draws] = (
                mean + _matmul(response_rng.standard_normal((response_draws, size)), factor.T))
            additional_seconds += time.perf_counter() - additional_started
            cursor += 1
        if progress and (position == 0 or (position + 1) % 100 == 0 or position + 1 == len(indices)):
            progress(position + 1, len(indices))
    if timings is not None:
        timings.update(conditional_prediction_seconds=time.perf_counter() - started - additional_seconds,
                       response_sampling_and_joint_density_seconds=additional_seconds)
    return PredictiveComponents(means, variances, average_covariance,
                                joint_log_densities, response_samples, indices)


def mixture_quantiles(means, variances, probabilities):
    """Invert the Gaussian-mixture CDF; no Gaussian is fitted to the mixture."""
    from scipy.special import ndtri
    means, variances = np.asarray(means, float), np.asarray(variances, float)
    if means.ndim != 2 or means.shape != variances.shape or not means.shape[0]:
        raise ValueError("Conditional means/variances must have matching (components, test) shapes.")
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("Predictive moments must be finite with positive variances.")
    std = np.sqrt(variances)
    quantiles = []
    for probability in probabilities:
        if not 0 < probability < 1:
            raise ValueError("Quantile probabilities must lie strictly between zero and one.")
        component_quantiles = means + ndtri(probability) * std
        lower, upper = component_quantiles.min(axis=0), component_quantiles.max(axis=0)
        for _ in range(60):
            middle = (lower + upper) / 2
            cdf = ndtr((middle[None, :] - means) / std).mean(axis=0)
            lower = np.where(cdf < probability, middle, lower)
            upper = np.where(cdf >= probability, middle, upper)
        quantiles.append((lower + upper) / 2)
    return np.asarray(quantiles).T


def empirical_crps(samples, actual):
    """CRPS of the pooled empirical predictive distribution, O(S log S)."""
    samples, actual = np.asarray(samples, float), np.asarray(actual, float).reshape(-1)
    if samples.ndim != 2 or samples.shape[1] != len(actual) or not samples.shape[0]:
        raise ValueError("Response draws must have shape (samples, test observations).")
    ordered = np.sort(samples, axis=0)
    count = len(ordered)
    coefficients = (2 * np.arange(1, count + 1) - count - 1)[:, None]
    result = np.mean(np.abs(samples - actual), axis=0) - (coefficients * ordered).sum(axis=0) / count ** 2
    if np.any(result < -1e-12 * np.maximum(1, np.max(np.abs(samples), axis=0))):
        raise FloatingPointError("Negative empirical CRPS beyond roundoff.")
    return np.maximum(result, 0)


def evaluate_components(components, actual, *, point_prediction="median", interval_probability=.95):
    actual = np.asarray(actual, float).reshape(-1)
    if not len(actual) or not np.isfinite(actual).all() or not 0 < interval_probability < 1:
        raise ValueError("Evaluation requires finite observations and a valid interval probability.")
    means, variances = components.means, components.variances
    alpha = (1 - interval_probability) / 2
    quantiles = mixture_quantiles(means, variances, (alpha, .5, 1 - alpha))
    predictive_mean = means.mean(axis=0)
    if point_prediction not in ("median", "mean"):
        raise ValueError("POINT_PREDICTION must be 'median' or 'mean'.")
    predicted = quantiles[:, 1] if point_prediction == "median" else predictive_mean
    squared_error = (actual - predicted) ** 2
    sse, sst = float(squared_error.sum()), float(((actual - actual.mean()) ** 2).sum())
    nsme = 1 - sse / sst if sst > 0 else float("nan")
    covered = (quantiles[:, 0] <= actual) & (actual <= quantiles[:, 2])
    pointwise_log_density = logsumexp(-.5 * (
        np.log(2 * np.pi * variances) + (actual - means) ** 2 / variances), axis=0) - np.log(len(means))
    crps = empirical_crps(components.response_samples, actual)
    centered = means - predictive_mean
    marginal_covariance = components.average_covariance + _matmul(centered.T, centered) / len(means)
    factor = cholesky(marginal_covariance, lower=True, check_finite=False)
    residual = solve_triangular(factor, actual - predictive_mean, lower=True, check_finite=False)
    score = -2 * np.log(np.diag(factor)).sum() - residual @ residual
    joint = components.joint_log_densities
    metrics = {
        "RMSPE": float(np.sqrt(sse / len(actual))), "NSME": nsme, "R2": nsme,
        "CRPS": float(crps.mean()), "MLPPD": float(pointwise_log_density.mean()),
        "CP": float(covered.mean()), "ALCI": float(np.mean(quantiles[:, 2] - quantiles[:, 0])),
        "Score": float(score),
        "JointLPD": float(logsumexp(joint) - np.log(len(joint))) if np.isfinite(joint).all() else float("nan"),
        "SSE": sse, "SST": sst,
    }
    points = {
        "actual": actual, "predicted": predicted, "predictive_mean": predictive_mean,
        "lower": quantiles[:, 0], "median": quantiles[:, 1], "upper": quantiles[:, 2],
        "covered": covered, "squared_error": squared_error,
        "crps": crps, "log_predictive_density": pointwise_log_density,
    }
    return metrics, points, marginal_covariance
