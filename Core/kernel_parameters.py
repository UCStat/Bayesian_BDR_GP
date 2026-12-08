"""Lengthscale dimensions follow the kernel, independently of projection D."""
import numpy as np


def lengthscale_count(kernel_type, D):
    if kernel_type in ('isotropic_squared_exponential','isotropic_matern32'):
        return 1
    if kernel_type in ('separable_squared_exponential','separable_matern32'):
        return int(D)
    raise ValueError(f'Unknown kernel_type: {kernel_type}')


def lengthscale_values(value, D, kernel_type, *, name='theta', default=1.0):
    """Return one isotropic value or D separable values, validating user starts.

    An equal-valued legacy vector is accepted as a shared isotropic start.
    Distinct isotropic starts are rejected rather than silently discarding them.
    """
    count=lengthscale_count(kernel_type,D)
    values=np.asarray(default if value is None else value,dtype=float).reshape(-1)
    if not values.size or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError(f'{name} must contain finite positive lengthscales.')
    if kernel_type.startswith('isotropic_'):
        if not np.all(values==values[0]):
            raise ValueError(f'{name}: {kernel_type} requires one shared lengthscale; '
                             'use a scalar or equal values, or select a separable kernel.')
        return values[:1].copy()
    if values.size==1:
        return np.full(count,values[0])
    if values.size!=count:
        raise ValueError(f'{name}: {kernel_type} requires {count} lengthscales, got {values.size}.')
    return values.copy()


def lengthscale_initial_value(value, D, kernel_type, *, name='theta'):
    values=lengthscale_values(value,D,kernel_type,name=name)
    return float(values[0]) if values.size==1 else values
