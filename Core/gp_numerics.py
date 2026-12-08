"""Shared numerical regularization for GP observation/prior covariances."""

from numbers import Real

import numpy as np


GP_PRIOR_DRAW_METHOD = 'cholesky_with_eigh_fallback'


def gp_numerical_jitter(value=None):
    """Return the configured dimensionless diagonal jitter (zero disables it)."""
    if value is None:
        import bdr_settings as settings
        value = getattr(settings, 'GP_NUMERICAL_JITTER', 1e-8)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError('GP_NUMERICAL_JITTER must be a finite, nonnegative number.')
    return float(value)


def regularize_gp_covariance(covariance, *, variance=1., jitter=None):
    """Symmetrize Sigma and add variance*jitter to its diagonal once.

    Jitter is relative to the GP variance, so Sigma=tau2*(C+g*I) becomes
    tau2*(C+(g+jitter)*I). Cross-covariances never call this function.
    Nonfinite matrices fail explicitly rather than reaching an SVD.
    """
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or not covariance.shape[0] or covariance.shape[0] != covariance.shape[1]:
        raise ValueError('GP covariance must be a nonempty square matrix.')
    if not np.isfinite(covariance).all():
        raise FloatingPointError('GP covariance contains NaN or Inf; numerical jitter cannot repair nonfinite entries.')
    if not np.isscalar(variance) or not np.isfinite(variance) or variance <= 0:
        raise ValueError('GP variance must be finite and positive for numerical regularization.')
    amount = gp_numerical_jitter(jitter) * float(variance)
    result = 0.5 * covariance + 0.5 * covariance.T
    result[np.diag_indices_from(result)] += amount
    if not np.isfinite(result).all():
        raise FloatingPointError('GP covariance overflowed during numerical regularization.')
    return result


def sample_gp_gaussian(mean, cov):
    """Draw one GP prior vector without the legacy sampler's SVD step.

    Positive-definite covariances use mean + L*z, L*L.T = cov. A symmetric
    eigendecomposition also supports semidefinite priors when both modeled
    nugget and numerical jitter are zero. Only negative eigenvalues at the
    scale of roundoff are clipped; genuinely indefinite matrices are errors.
    No additional nugget is introduced here.
    """
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if mean.ndim != 1 or not mean.size or cov.shape != (mean.size, mean.size):
        raise ValueError('GP prior mean/covariance must have shapes (N,) and (N,N).')
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise FloatingPointError('GP prior mean/covariance contains NaN or Inf.')
    cov = 0.5 * cov + 0.5 * cov.T
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        tolerance = 10 * mean.size * np.finfo(float).eps * scale
        if eigenvalues[0] < -tolerance:
            raise np.linalg.LinAlgError(
                f'GP prior covariance is not positive semidefinite: minimum eigenvalue {eigenvalues[0]:.6g}.')
        factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.))[None, :]
    draw = mean + factor @ np.random.standard_normal(mean.size)
    if not np.isfinite(draw).all():
        raise FloatingPointError('GP prior Gaussian draw produced NaN or Inf.')
    return draw
