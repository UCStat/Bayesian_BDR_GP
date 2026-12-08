"""Component-wise slice sampler for singular values of a matrix Langevin prior.

Uses the calibrated Laplace approximation to 0F1(p/2; Lambda^2/4)
for *every* reduced dimension D, including D=1.

Source of approximation: Meng (2021), Eq. (2.38), citing Butler & Wood.
Slice update: Neal (2003), randomized stepping-out and shrinkage.

CONDITIONAL TARGET:  p(lambda | W, M, V) proportional to
  exp(trace((M diag(lambda) V.T).T W))
  / c(lambda)
  * product_j Gamma(lambda_j | shape=b1, rate=b2)
  * 1{lambda_1 > ... > lambda_D > 0}.

This is an approximate-posterior sampler because c is approximated.
"""
from __future__ import annotations

import numpy as np


def log_c_laplace(lam: np.ndarray, p: int) -> float:
    """Laplace approximation to log 0F1(p/2; diag(lam**2)/4).

    Works for any D such that 1 <= D <= p. All lam must be >= 0.

    For u_i=2*lam_i/p, define
      y_i = u_i / (sqrt(1+u_i^2)+1)
      delta_i = 1-y_i^2 = 2/(sqrt(1+u_i^2)+1).
    Then
      log c_hat = sum_i [(p/2)*log(delta_i) + lam_i*y_i]
                  - (1/2)*sum_{i<=j} log(1-y_i^2*y_j^2).

    The product terms are evaluated stably using
      1 - y_i^2 y_j^2 = delta_i + delta_j - delta_i*delta_j.
    """
    lam = np.asarray(lam, dtype=float)
    if lam.ndim != 1 or lam.size == 0:
        raise ValueError("lam must be a nonempty 1D array")
    D = lam.size
    if not isinstance(p, (int, np.integer)) or p < D:
        raise ValueError("p must be an integer with p >= D")
    if np.any(~np.isfinite(lam)) or np.any(lam < 0):
        raise ValueError("lam must contain finite, nonnegative values")

    u = 2.0 * lam / p
    r = np.hypot(1.0, u)
    y = u / (r + 1.0)
    delta = 2.0 / (r + 1.0)  # stable 1-y**2

    # R_{0,1} = product_{i<=j} (1-y_i**2*y_j**2)
    pair = delta[:, None] + delta[None, :] - delta[:, None] * delta[None, :]
    triangle = pair[np.triu_indices(D)]
    if np.any(triangle <= 0) or np.any(delta <= 0):
        raise FloatingPointError("Normalizer calculation lost numerical precision")

    return float(
        np.sum((p / 2.0) * np.log(delta) + lam * y)
        - 0.5 * np.sum(np.log(triangle))
    )


def log_lambda_conditional(
    lam: np.ndarray, W: np.ndarray, M: np.ndarray, V: np.ndarray,
    b1: float, b2: float,
) -> float:
    """Unnormalized log conditional posterior of ordered lambda.

    Gamma uses SHAPE b1 and RATE b2. The normalizer is the Laplace
    approximation for every D. Terms constant in lambda are omitted.
    """
    lam = np.asarray(lam, dtype=float)
    if not np.all(np.isfinite(lam)) or np.any(lam <= 0):
        return -np.inf
    if np.any(np.diff(lam) >= 0):
        return -np.inf
    p, D = W.shape
    if lam.shape != (D,):
        raise ValueError("lam must have length W.shape[1]")
    a = np.diag(M.T @ W @ V)
    return float(
        np.dot(a - b2, lam)
        + (b1 - 1.0) * np.sum(np.log(lam))
        - log_c_laplace(lam, p)
    )


def sample_lambda_slice(
    lam: np.ndarray,
    W: np.ndarray,
    M: np.ndarray,
    V: np.ndarray,
    b1: float,
    b2: float,
    *,
    width: float = 1.0,
    max_steps_out: int = 100,
    max_shrink: int = 10000,
    rng: np.random.Generator | None = None,
    validate_orthogonality: bool = True,
    return_diagnostics: bool = False,
):
    """One complete coordinate-wise slice-sampling sweep for ordered lambda.

    Parameters
    ----------
    lam : shape (D,), strictly positive and decreasing
        Current vector of singular values.
    W, M : shape (p,D), Stiefel matrices
    V : shape (D,D), orthogonal matrix
    b1, b2 : positive floats
        Gamma prior shape and RATE.
    width : positive float
        Initial interval width, affecting efficiency but not target.
    max_steps_out : positive int
        Neal's randomized limit m for stepping-out.
    max_shrink : positive int
        Safety cap; raises if no accepted point (never silently returns).
    rng : numpy.random.Generator
    validate_orthogonality : boolean
        Check that W, M and V satisfy model geometry.
    return_diagnostics : bool
        If True, returns (updated_lam, diagnostics).

    Returns
    -------
    updated_lam : (D,) ndarray
        Strictly positive, decreasing singular values after one Gibbs sweep.
    """
    rng = np.random.default_rng() if rng is None else rng
    W = np.asarray(W, dtype=float)
    M = np.asarray(M, dtype=float)
    V = np.asarray(V, dtype=float)
    lam = np.asarray(lam, dtype=float).copy()

    if W.ndim != 2:
        raise ValueError("W must be a (p,D) matrix")
    p, D = W.shape
    if not (1 <= D <= p):
        raise ValueError("Require 1 <= D <= p")
    if M.shape != (p, D) or V.shape != (D, D):
        raise ValueError("Expected W,M of shape (p,D) and V of shape (D,D)")
    if lam.shape != (D,) or np.any(~np.isfinite(lam)):
        raise ValueError("lam must be a finite array of length D")
    if np.any(lam <= 0) or np.any(np.diff(lam) >= 0):
        raise ValueError("Require lambda_1 > ... > lambda_D > 0")
    if any(np.any(~np.isfinite(x)) for x in [W, M, V]):
        raise ValueError("W, M, and V must be finite")
    if not (np.isfinite(b1) and np.isfinite(b2) and b1 > 0 and b2 > 0):
        raise ValueError("Gamma shape and rate must be strictly positive")
    if not (np.isfinite(width) and width > 0):
        raise ValueError("width must be positive and finite")
    if not (isinstance(max_steps_out, int) and max_steps_out >= 1):
        raise ValueError("max_steps_out must be an integer >= 1")
    if not (isinstance(max_shrink, int) and max_shrink >= 1):
        raise ValueError("max_shrink must be an integer >= 1")

    if validate_orthogonality:
        I = np.eye(D)
        if not (
            np.allclose(W.T @ W, I, atol=1e-7, rtol=1e-7)
            and np.allclose(M.T @ M, I, atol=1e-7, rtol=1e-7)
            and np.allclose(V.T @ V, I, atol=1e-7, rtol=1e-7)
        ):
            raise ValueError("W, M, or V violates orthogonality constraints")

    # tr(F.T W) = sum_j lambda_j * (M.T W V)[j,j].
    a = np.diag(M.T @ W @ V)
    n_evals = 0
    proposals = 0
    step_outs = 0

    for j in range(D):
        # All other components fixed, using latest accepted lambda values.
        lower = float(lam[j + 1]) if j < D - 1 else 0.0
        upper = float(lam[j - 1]) if j > 0 else np.inf
        x0 = float(lam[j])

        def log_target(x: float) -> float:
            nonlocal n_evals
            n_evals += 1
            # Treat values outside the support as having zero density.
            # Do not clamp the bracket: -inf handles boundaries exactly.
            if not np.isfinite(x) or not (lower < x < upper):
                return -np.inf
            candidate = lam.copy()
            candidate[j] = x
            ans = (
                (a[j] - b2) * x
                + (b1 - 1.0) * np.log(x)
                - log_c_laplace(candidate, p)
            )
            return float(ans) if np.isfinite(ans) else -np.inf

        log_f0 = log_target(x0)
        if not np.isfinite(log_f0):
            raise RuntimeError(f"Invalid current log density for lambda[{j}]")

        # Slice height: log Uniform(0, f(x0)).
        log_height = log_f0 + np.log1p(-rng.random())

        # Random bracket of width w containing x0.
        L = x0 - width * rng.random()
        R = L + width

        # Neal's randomized stepping-out with at most (m-1) expansions.
        J = int(rng.integers(max_steps_out))
        K = max_steps_out - 1 - J
        while J > 0 and log_target(L) > log_height:
            L -= width
            J -= 1
            step_outs += 1
        while K > 0 and log_target(R) > log_height:
            R += width
            K -= 1
            step_outs += 1

        # Shrink around x0 until a value on the slice is found.
        for _ in range(max_shrink):
            x1 = float(rng.uniform(L, R))
            proposals += 1
            if log_target(x1) >= log_height:
                lam[j] = x1
                break
            if x1 < x0:
                L = x1
            else:
                R = x1
        else:
            raise RuntimeError(
                f"Shrinkage exceeded max_shrink for lambda[{j}]; "
                "current state unchanged for this coordinate"
            )

    if return_diagnostics:
        return lam, {
            "log_density_evaluations": n_evals,
            "proposals": proposals,
            "step_out_extensions": step_outs,
        }
    return lam


def example():
    """Standalone checks for D=1,2,3 and D=4, with fixed orientation matrices."""
    rng = np.random.default_rng(2026)
    p = 10
    n_sweeps = 400

    for D in (1, 2, 3, 4):
        W = np.eye(p, D)
        M = W.copy()
        V = np.eye(D)
        lam = np.arange(D, 0, -1, dtype=float) + 0.5

        assert np.isclose(log_c_laplace(np.zeros(D), p), 0.0)
        saved = np.empty((n_sweeps, D))
        n_evals = 0
        for t in range(n_sweeps):
            lam, diag = sample_lambda_slice(
                lam=lam, W=W, M=M, V=V,
                b1=2.0, b2=1.0,
                width=0.8, max_steps_out=30,
                rng=rng, return_diagnostics=True,
            )
            saved[t, :] = lam
            n_evals += diag["log_density_evaluations"]

        assert np.all(saved > 0)
        assert np.all(np.diff(saved, axis=1) < 0)
        print(f"D={D}: lambda posterior means (after 100 sweeps) = "
              f"{saved[100:].mean(axis=0).round(3)}; "
              f"mean log-target evaluations/sweep = {n_evals/n_sweeps:.1f}")


if __name__ == "__main__":
    example()
