"""The same higher-is-better training criterion for every model variant."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from kernel_parameters import lengthscale_count
from predictive_metrics_cal import correlation, _at


def training_logpdf(inputs, outputs, theta, g, tau2, kernel, jitter):
    outputs = np.asarray(outputs, float).reshape(-1)
    matrix = correlation(inputs, inputs, theta, kernel)
    matrix[np.diag_indices_from(matrix)] += g+jitter
    factor = cholesky(tau2*matrix, lower=True, check_finite=False)
    residual = solve_triangular(factor, outputs, lower=True, check_finite=False)
    return -.5*(len(outputs)*np.log(2*np.pi)+2*np.log(np.diag(factor)).sum()+residual@residual)


def bic_draws(samples, data, *, layer, D, kernel, jitter, variant):
    """Per-state log likelihood minus k log(n_train)/2; higher is better.

    Latent likelihoods sum their D independent columns. The three-layer
    hierarchy is Y|Q, Q|R, R|XW. This is a posterior training criterion,
    rather than BIC evaluated at a maximum-likelihood estimate.
    """
    n, p = data['X_train'].shape
    count = len(samples.get('tau2_y', samples.get('tau2')))
    k = (p*D if variant == 'full' else 0)+(layer-1)*D+2+lengthscale_count(kernel,D)
    values = np.empty(count)
    for s in range(count):
        if 'W' in samples:
            inputs = data['X_train']@samples['W'][s]
        elif 'W_fixed' in samples:
            inputs = data['X_train']@samples['W_fixed']
        else:
            inputs = data['X_train'][:,np.asarray(samples.get('column_indices',np.arange(p)),int)]
        likelihood = 0.
        for name in (('R','Q') if layer == 3 else ('Q',) if layer == 2 else ()):
            outputs = np.asarray(samples[name][s]).reshape(n,D)
            suffix = name.lower()
            theta = _at(samples,s,(f'theta_{suffix}',),dimension=D)
            g = _at(samples,s,(f'g_{suffix}',),dimension=D,default=0.)
            tau = _at(samples,s,(f'tau2_{suffix}',),dimension=D,default=1.)
            for j in range(D):
                likelihood += training_logpdf(inputs[:,[j]], outputs[:,j],theta[j:j+1],g[j],tau[j],kernel,jitter)
            inputs = outputs
        theta = _at(samples,s,('theta_y','theta_D_y','theta_D'))
        if kernel.startswith('isotropic_'):
            theta = theta[:1]
        likelihood += training_logpdf(inputs,data['y_train'],theta,
            _at(samples,s,('g_y','g'))[0],_at(samples,s,('tau2_y','tau2'))[0],kernel,jitter)
        likelihood -= n*np.log(data.get('y_scale',1.))
        values[s] = likelihood-.5*k*np.log(n)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite training criterion; retained draws cannot be discarded.')
    return values, k
