"""Joint elliptical slice update for Q in a two-layer GP."""
import numpy as np
import gp_numerics


def _column_values(value, D, name, *, allow_zero=False):
    values=np.asarray(value,dtype=float).reshape(-1)
    invalid=np.any(values<0.) if allow_zero else np.any(values<=0.)
    if values.size not in (1,D) or not np.isfinite(values).all() or invalid:
        bound='nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{name} must contain finite, {bound} values, scalar or length {D}.')
    return np.full(D,values[0]) if values.size==1 else values.copy()


def sample_two_layer_q(Y, w_t, z_t, *, g_y, theta_y, theta_q, tau2_y,
                       g_q, tau2_q, kernel_type, kernel_factory,
                       ll_prev=None, prior_mean=None):
    """Sample the whole N x D Q matrix using one ESS angle and bracket.

    The likelihood is p(Y | Q, g_y, theta_y, tau2_y). Independent prior
    columns use tau2_q[j] * (C_q(z_t[:,j]; theta_q[j]) + g_q[j] I), matching
    the existing two-layer W/theta updates. A single input column may also
    be shared by all latent outputs. prior_mean defaults to zero.
    """
    w_prev=np.asarray(w_t,dtype=float).copy()
    if w_prev.ndim==1:
        w_prev=w_prev[:,None]
    if w_prev.ndim!=2 or not w_prev.size or not np.isfinite(w_prev).all():
        raise ValueError('Q must be a finite, nonempty N x D matrix.')
    N,D=w_prev.shape
    z_t=np.asarray(z_t,dtype=float)
    if z_t.ndim==1:
        z_t=z_t[:,None]
    if z_t.ndim!=2 or z_t.shape[0]!=N or z_t.shape[1] not in (1,D) or not np.isfinite(z_t).all():
        raise ValueError('Projected inputs must have shape (N,D) or (N,1) and be finite.')
    Y=np.asarray(Y,dtype=float).reshape(-1)
    if len(Y)!=N or not np.isfinite(Y).all():
        raise ValueError('Y must contain N finite observations.')
    if prior_mean is None:
        prior_mean=np.zeros((N,D))
    else:
        prior_mean=np.asarray(prior_mean,dtype=float)
        if D==1 and prior_mean.shape==(N,):
            prior_mean=prior_mean[:,None]
        if prior_mean.shape!=(N,D) or not np.isfinite(prior_mean).all():
            raise ValueError('prior_mean must be finite with shape (N,D).')

    g_y=float(_column_values(g_y,1,'g_y',allow_zero=True)[0])
    tau2_y=float(_column_values(tau2_y,1,'tau2_y')[0])
    theta_q=_column_values(theta_q,D,'theta_q')
    g_q=_column_values(g_q,D,'g_q',allow_zero=True)
    tau2_q=_column_values(tau2_q,D,'tau2_q')
    kernel_y=kernel_factory(kernel_type,theta_y,g_y,tau2_y,D)

    def log_likelihood(Q):
        try:
            value=float(kernel_y.log_likelihood(Y,Q))
        except (np.linalg.LinAlgError,FloatingPointError):
            return -np.inf
        return value if np.isfinite(value) else -np.inf

    if ll_prev is None:
        ll_prev=log_likelihood(w_prev)
    ll_prev=float(ll_prev)
    if not np.isfinite(ll_prev):
        raise ValueError('Initial Q log likelihood must be finite for elliptical slice sampling.')

    # Draw the prior matrix once. Each column has its own GP covariance.
    w_prior=np.empty((N,D))
    for j in range(D):
        z_j=z_t[:,j:j+1] if z_t.shape[1]==D else z_t
        kernel_q=kernel_factory(kernel_type,float(theta_q[j]),float(g_q[j]),float(tau2_q[j]),1)
        cov=kernel_q.compute_sigma(z_j)
        w_prior[:,j]=gp_numerics.sample_gp_gaussian(mean=prior_mean[:,j],cov=cov)

    a=np.random.uniform(0.,2.*np.pi)
    amin,amax=a-2.*np.pi,a
    with np.errstate(divide='ignore'):
        ll_threshold=ll_prev+np.log(np.random.uniform())

    while True:
        w_t=(prior_mean+(w_prev-prior_mean)*np.cos(a)
             +(w_prior-prior_mean)*np.sin(a))
        new_logl=log_likelihood(w_t)
        if np.isfinite(new_logl) and new_logl>=ll_threshold:
            return w_t
        if a<0.:
            amin=a
        else:
            amax=a
        if amin>=amax or np.nextafter(amin,amax)>=amax:
            raise FloatingPointError('Q ESS angle bracket collapsed before an acceptable proposal.')
        a=np.random.uniform(amin,amax)
