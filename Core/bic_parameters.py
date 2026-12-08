"""User-specified parameter counts for two- and three-layer BIC penalties."""
from numbers import Integral

from kernel_parameters import lengthscale_count


def bic_parameter_count(p, D, layer, kernel_type, *, sample_W=True):
    """Count W entries, latent lengthscales, and outer GP hyperparameters.

    Full models: pD + (layer-1)D + 2 + n_theta_y.
    Fixed/no-W variants omit pD. n_theta_y is one for isotropic kernels
    and D for separable kernels. The two outer scalars are tau2_y and g_y.
    This explicit rule excludes latent variances/nuggets, Q/R entries, and
    M/V/Lambda, irrespective of their sampling controls.
    """
    for name,value in (('p',p),('D',D)):
        if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
            raise ValueError(f'{name} must be a positive integer.')
    if layer not in (2,3):
        raise ValueError('This BIC parameter-count rule applies to layers 2 and 3.')
    w_count=p*D if sample_W else 0
    return int(w_count+(layer-1)*D+2+lengthscale_count(kernel_type,D))
