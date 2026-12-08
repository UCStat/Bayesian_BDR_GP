"""Evaluate a Gaussian approximation from posterior predictive moments."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

from predictive_metrics_cal import _matmul


def posterior_moments(components):
    """Posterior mean and total covariance with an S-1 between-draw denominator.

    Cov(Y*) = sum_s Cov(Y*|s)/S
              + sum_s (mu_s-mu_bar)(mu_s-mu_bar)^T/(S-1).
    At least two retained predictive components are required.
    """
    means = np.asarray(components.means, dtype=float)
    variances = np.asarray(components.variances, dtype=float)
    within = np.asarray(components.average_covariance, dtype=float)
    if (means.ndim != 2 or not all(means.shape) or variances.shape != means.shape
            or within.shape != (means.shape[1], means.shape[1])):
        raise ValueError('Conditional moments require matching (states, test) arrays and full test covariance.')
    if len(means) < 2:
        raise ValueError('Gaussian covariance estimation requires at least two retained predictive components (S >= 2).')
    if (not np.isfinite(means).all() or not np.isfinite(variances).all()
            or not np.isfinite(within).all() or np.any(variances <= 0)):
        raise ValueError('Conditional means/covariances must be finite with positive variances.')
    scale = max(float(np.max(np.abs(within))), np.finfo(float).tiny)
    if not np.allclose(within, within.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError('Average conditional covariance must be symmetric.')
    if not np.allclose(np.diag(within), variances.mean(axis=0), rtol=1e-10, atol=1e-12 * scale):
        raise ValueError('Conditional variances disagree with the average full covariance.')
    mean = means.mean(axis=0)
    centered = means - mean
    covariance = within + _matmul(centered.T, centered) / (len(means) - 1)
    covariance = (covariance + covariance.T) / 2
    return mean, covariance


def evaluate_components(components, actual, *, interval_probability=.95):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    if not len(actual) or not np.isfinite(actual).all() or not 0 < interval_probability < 1:
        raise ValueError('Evaluation requires finite observations and a valid interval probability.')
    mean, covariance = posterior_moments(components)
    if mean.shape != actual.shape:
        raise ValueError('Observed test responses must match the predictive moments.')
    # Require a valid full Gaussian covariance; do not silently repair a model.
    factor = cholesky(covariance, lower=True, check_finite=False)
    variance = np.diag(covariance)
    sigma = np.sqrt(variance)
    critical = ndtri((1 + interval_probability) / 2)
    lower, upper = mean - critical * sigma, mean + critical * sigma
    error = actual - mean
    squared_error = error ** 2
    sse, sst = float(squared_error.sum()), float(((actual - actual.mean()) ** 2).sum())
    z = error / sigma
    phi = np.exp(-.5 * z ** 2) / np.sqrt(2 * np.pi)
    # Positive Gaussian CRPS, evaluated analytically; no response draws needed.
    crps = sigma * (z * (2 * ndtr(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    if np.any(crps < -1e-12 * sigma):
        raise FloatingPointError('Negative Gaussian CRPS beyond roundoff.')
    crps = np.maximum(crps, 0)
    log_density = -.5 * (np.log(2 * np.pi * variance) + z ** 2)
    covered = (lower <= actual) & (actual <= upper)
    residual = solve_triangular(factor, error, lower=True, check_finite=False)
    log_determinant = 2 * np.log(np.diag(factor)).sum()
    score = -log_determinant - float(residual @ residual)
    joint_lpd = .5 * (score - len(actual) * np.log(2 * np.pi))
    nsme = 1 - sse / sst if sst > 0 else float('nan')
    metrics = {'RMSPE': float(np.sqrt(sse / len(actual))), 'NSME': nsme, 'R2': nsme,
               'CRPS': float(crps.mean()), 'MLPPD': float(log_density.mean()),
               'CP': float(covered.mean()), 'ALCI': float(np.mean(upper - lower)),
               'Score': float(score), 'JointLPD': float(joint_lpd), 'SSE': sse, 'SST': sst}
    points = {'actual': actual, 'predicted': mean, 'predictive_mean': mean, 'median': mean,
              'predictive_variance': variance, 'predictive_sd': sigma,
              'lower': lower, 'upper': upper, 'covered': covered,
              'squared_error': squared_error, 'crps': crps,
              'log_predictive_density': log_density}
    return metrics, points, covariance
