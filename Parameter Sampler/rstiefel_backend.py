"""
R rstiefel backend for direct initialization draws and matrix-vMF Gibbs updates.

Gibbs updates can use the pure-Python backend. The centralized full-model
initialization in bdr_settings explicitly uses rstiefel::rmf.matrix and needs
R, rpy2 and rstiefel even when Python is selected for subsequent M/V updates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _to_r_matrix(array: np.ndarray):
    """Convert a 2D numpy array to an R matrix without activating global converters."""
    import rpy2.robjects as ro  # type: ignore[import]

    array = np.asarray(array, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"rstiefel input must be a 2D matrix, got shape {array.shape}.")
    return ro.r.matrix(
        ro.FloatVector(array.ravel(order="F")),
        nrow=array.shape[0],
        ncol=array.shape[1],
    )


def rmf_matrix_rstiefel(M: np.ndarray, *, seed: Optional[int] = None) -> np.ndarray:
    """Direct rstiefel::rmf.matrix draw, including one-column inputs.

    An explicit seed makes initialization reproducible without changing the
    R random-number stream subsequently used by the MCMC updates.
    """
    M = np.asarray(M,dtype=float)
    if M.ndim != 2 or not all(M.shape) or M.shape[0]<M.shape[1] or not np.isfinite(M).all():
        raise ValueError('rstiefel M must be a finite, nonempty matrix with rows >= columns.')
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        package = importr('rstiefel')
    except Exception as exc:
        raise RuntimeError('rstiefel initialization requires R, rpy2 and the R package rstiefel.') from exc
    direct = package.__dict__.get('rmf.matrix',package.__dict__.get('rmf_matrix'))
    if direct is None:
        raise RuntimeError('Could not find rstiefel::rmf.matrix.')
    saved = None
    existed = False
    if seed is not None:
        existed = bool(ro.r('exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE)')[0])
        if existed:
            saved = ro.IntVector(ro.globalenv['.Random.seed'])
    try:
        if seed is not None:
            ro.r['set.seed'](int(seed)%2147483647)
        result = np.array(direct(_to_r_matrix(M)),dtype=float,copy=True).reshape(M.shape,order='F')
    finally:
        if seed is not None:
            if existed:
                ro.globalenv['.Random.seed'] = saved
            else:
                ro.r('rm(".Random.seed", envir=.GlobalEnv)')
    if not np.isfinite(result).all() or not np.allclose(result.T@result,np.eye(M.shape[1]),atol=1e-7):
        raise RuntimeError('rstiefel::rmf.matrix returned an invalid orthonormal draw.')
    return result


def rmf_matrix_gibbs_rstiefel(
    M: np.ndarray,
    X: np.ndarray,
    rscol: Optional[int] = None,
) -> np.ndarray:
    """Call rstiefel::rmf.matrix.gibbs(M, X[, rscol]) and return a numpy matrix.

    Args:
        M: Matrix parameter of the matrix-variate von Mises-Fisher distribution.
        X: Current orthonormal matrix value on the Stiefel manifold.
        rscol: Optional number of columns to update simultaneously.

    Returns:
        New orthonormal matrix sample with the same shape as X.
    """
    try:
        from rpy2.robjects.packages import importr  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "mv_sampler='rstiefel' requires rpy2 and R. Install rpy2 in Python "
            "and install the R package with install.packages('rstiefel')."
        ) from exc

    M = np.asarray(M, dtype=float)
    X = np.asarray(X, dtype=float)
    if M.shape != X.shape:
        raise ValueError(f"rstiefel requires M and X to have the same shape, got {M.shape} and {X.shape}.")

    try:
        rstiefel = importr("rstiefel")
    except Exception as exc:
        raise RuntimeError(
            "mv_sampler='rstiefel' requires the R package rstiefel. "
            "Install it in R with install.packages('rstiefel')."
        ) from exc

    # rpy2 converts R names with dots to underscores by default, so
    # rstiefel::rmf.matrix.gibbs is usually exposed as rmf_matrix_gibbs.
    rmf_gibbs = rstiefel.__dict__.get("rmf.matrix.gibbs", rstiefel.__dict__.get("rmf_matrix_gibbs"))
    if rmf_gibbs is None:
        raise RuntimeError("Could not find rstiefel::rmf.matrix.gibbs in the loaded rstiefel package.")
    rmf_direct = rstiefel.__dict__.get("rmf.matrix", rstiefel.__dict__.get("rmf_matrix"))
    if rmf_direct is None:
        raise RuntimeError("Could not find rstiefel::rmf.matrix in the loaded rstiefel package.")
    M_r = _to_r_matrix(M)
    X_r = _to_r_matrix(X)

    if X.shape[1] == 1:
        # rstiefel::rmf.matrix.gibbs in rstiefel 1.0.1 fails for one-column
        # matrices because diag(sM$d) is treated as an identity size, not a
        # 1x1 diagonal matrix. With one column the Gibbs update degenerates to
        # a direct matrix-vMF draw, so use rstiefel::rmf.matrix.
        result = rmf_direct(M_r)
    elif rscol is None:
        result = rmf_gibbs(M_r, X_r)
    else:
        result = rmf_gibbs(M_r, X_r, rscol=int(rscol))

    # Copy R-managed memory so later R calls cannot alter returned samples.
    sample = np.array(result, dtype=float, copy=True)
    if sample.shape != X.shape:
        sample = sample.reshape(X.shape, order="F")
    return sample
