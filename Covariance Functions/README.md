# GP kernels

Squared-exponential and Matérn 3/2 kernels and their W gradients.
Choose a kernel in [bdr_settings.py](../bdr_settings.py) using these exact names:

| Kernel name | Family | Outer GP lengthscales |
| --- | --- | --- |
| `isotropic_squared_exponential` | Squared-exponential | One shared lengthscale |
| `separable_squared_exponential` | Squared-exponential | D lengthscales |
| `isotropic_matern32` | Matérn 3/2 | One shared lengthscale |
| `separable_matern32` | Matérn 3/2 | D lengthscales |

Here D is the fitted input dimension of the outer GP. Isotropic kernels keep one shared lengthscale when D > 1.

```python
# Simulation kernel
KERNEL_TYPE = "isotropic_squared_exponential"

# Application kernels: choose a kernel separately for each dataset
APPLICATION_KERNELS = {
    "elliptical_pde": "separable_matern32",
    "onera": "separable_squared_exponential",
}
```

All four names are supported for `KERNEL_TYPE` and as values in `APPLICATION_KERNELS`.
`KERNEL_TYPE` is used in simulation mode; `APPLICATION_KERNELS` selects the kernel by application name.

The implementations and NumPy/TensorFlow W gradients are in [covariance_kernel_functions_and_gradients_W.py](covariance_kernel_functions_and_gradients_W.py). Set `USE_TF_GRADIENTS = False` for NumPy gradients, or `True` to request TensorFlow gradients when TensorFlow is installed.

NumPy uses analytic W derivatives and Cholesky solves, including the GP variance scaling and numerical jitter used by the likelihood. It supports all four kernels in layers 1, 2, and 3 without requiring TensorFlow.

The table describes the outer response GP. Each latent Q/R column has its own GP hyperparameters, including when the outer kernel is isotropic.
