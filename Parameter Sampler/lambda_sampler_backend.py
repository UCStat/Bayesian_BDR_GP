"""Coordinate-wise concentration slice sampling with the Laplace normalizer."""


import numpy as np


LAMBDA_SAMPLERS = ("slice_laplace",)


class LambdaSampler:
    """One independent slice RNG stream per Gibbs chain."""

    def __init__(self, backend: str = "slice_laplace", *, options=None):
        if backend not in LAMBDA_SAMPLERS:
            raise ValueError(f"lambda_sampler must be one of {LAMBDA_SAMPLERS}.")
        self.backend = backend
        options = dict(options or {})
        self.slice_options = {
            "width": options.get("slice_width", 1.0),
            "max_steps_out": options.get("slice_max_steps_out", 100),
            "max_shrink": options.get("slice_max_shrink", 10000),
        }
        self.rng = np.random.default_rng(int(np.random.randint(0, 2**32)))

    def validate_initial(self, lam: np.ndarray) -> None:
        values = self._values(lam)
        if not np.isfinite(values).all() or np.any(values <= 0) or np.any(np.diff(values) >= 0):
            raise ValueError("slice_laplace requires initial lambda_1 > ... > lambda_D > 0.")

    @staticmethod
    def _values(lam: np.ndarray) -> np.ndarray:
        arr = np.asarray(lam, dtype=float)
        if arr.ndim == 2:
            if arr.shape[0] != arr.shape[1] or not np.array_equal(arr, np.diag(np.diag(arr))):
                raise ValueError("Lambda must be a vector or a diagonal matrix.")
            return np.diag(arr).copy()
        if arr.ndim != 1 or not arr.size:
            raise ValueError("Lambda must be a nonempty vector or diagonal matrix.")
        return arr.copy()

    def sample(self, lam, M, V, W, p, *, b1, b2):
        """Coordinate slice update on lambda_1 > ... > lambda_D > 0."""
        from lambda_slice_sampling import sample_lambda_slice
        if W.shape[0] != p:
            raise ValueError("p must match W.shape[0].")
        updated = sample_lambda_slice(lam=self._values(lam), W=W, M=M, V=V,
            b1=b1, b2=b2, rng=self.rng, **self.slice_options)
        return np.diag(updated) if np.asarray(lam).ndim == 2 else updated
