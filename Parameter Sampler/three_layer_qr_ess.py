"""Matrix elliptical slice updates for R and Q in a three-layer GP."""
import numpy as np
import gp_numerics

from two_layer_q_ess import _column_values, sample_two_layer_q


def _kernel_factory(w_t, factory):
    if factory is not None:
        return factory
    # Imports are deferred so the parameter modules can use these functions.
    array=np.asarray(w_t)
    D=array.shape[1] if array.ndim==2 else 1
    if D==1:
        from parameter_sampler_D1 import get_kernel_instance
    else:
        from parameter_sampler_Dgeneral import get_kernel_instance
    return get_kernel_instance


def sample_r(Y, w_t, z_t, g, theta_y, theta_w,
             ll_prev=None, prior_mean=None, tau2=None, *,
             g_r=0., tau2_r=1., kernel_type='isotropic_squared_exponential',
             kernel_factory=None):
    """Sample R as one matrix, with likelihood p(Q | R) and prior p(R | XW).

    Y is the current Q matrix. g/theta_y/tau2 describe its D conditional
    GP outputs. theta_w/g_r/tau2_r describe the independent R prior columns.
    Each conditional column uses its corresponding input column; one ESS
    angle rotates the entire R matrix. Scalars broadcast across D.
    """
    previous=np.asarray(w_t,dtype=float).copy()
    if previous.ndim==1:
        previous=previous[:,None]
    if previous.ndim!=2 or not previous.size or not np.isfinite(previous).all():
        raise ValueError('R must be a finite, nonempty N x D matrix.')
    N,D=previous.shape
    Q=np.asarray(Y,dtype=float)
    if D==1 and Q.shape==(N,):
        Q=Q[:,None]
    if Q.shape!=(N,D) or not np.isfinite(Q).all():
        raise ValueError('The Q response for R sampling must be finite with shape (N,D).')
    Z=np.asarray(z_t,dtype=float)
    if Z.ndim==1:
        Z=Z[:,None]
    if Z.ndim!=2 or Z.shape[0]!=N or Z.shape[1] not in (1,D) or not np.isfinite(Z).all():
        raise ValueError('Projected inputs must have shape (N,D) or (N,1) and be finite.')
    mean=np.zeros((N,D)) if prior_mean is None else np.asarray(prior_mean,dtype=float)
    if D==1 and mean.shape==(N,):
        mean=mean[:,None]
    if mean.shape!=(N,D) or not np.isfinite(mean).all():
        raise ValueError('prior_mean must be finite with shape (N,D).')

    g_q=_column_values(g,D,'g_q',allow_zero=True)
    theta_q=_column_values(theta_y,D,'theta_q')
    tau2_q=_column_values(1. if tau2 is None else tau2,D,'tau2_q')
    theta_r=_column_values(theta_w,D,'theta_r')
    g_r=_column_values(g_r,D,'g_r',allow_zero=True)
    tau2_r=_column_values(tau2_r,D,'tau2_r')
    factory=_kernel_factory(previous,kernel_factory)
    kernels_q=[factory(kernel_type,float(theta_q[j]),float(g_q[j]),float(tau2_q[j]),1)
               for j in range(D)]

    def log_likelihood(R):
        try:
            value=sum(float(kernels_q[j].log_likelihood(Q[:,j],R[:,j:j+1]))
                      for j in range(D))
        except (np.linalg.LinAlgError,FloatingPointError):
            return -np.inf
        return value if np.isfinite(value) else -np.inf

    if ll_prev is None:
        ll_prev=log_likelihood(previous)
    ll_prev=float(ll_prev)
    if not np.isfinite(ll_prev):
        raise ValueError('Initial R log likelihood must be finite for elliptical slice sampling.')

    prior=np.empty((N,D))
    for j in range(D):
        z_j=Z[:,j:j+1] if Z.shape[1]==D else Z
        kernel_r=factory(kernel_type,float(theta_r[j]),float(g_r[j]),float(tau2_r[j]),1)
        prior[:,j]=gp_numerics.sample_gp_gaussian(mean=mean[:,j],cov=kernel_r.compute_sigma(z_j))

    a=np.random.uniform(0.,2.*np.pi)
    amin,amax=a-2.*np.pi,a
    with np.errstate(divide='ignore'):
        ll_threshold=ll_prev+np.log(np.random.uniform())
    while True:
        proposal=mean+(previous-mean)*np.cos(a)+(prior-mean)*np.sin(a)
        new_logl=log_likelihood(proposal)
        if np.isfinite(new_logl) and new_logl>=ll_threshold:
            return proposal
        if a<0.:
            amin=a
        else:
            amax=a
        if amin>=amax or np.nextafter(amin,amax)>=amax:
            raise FloatingPointError('R ESS angle bracket collapsed before an acceptable proposal.')
        a=np.random.uniform(amin,amax)


def sample_q(Yout, w_t, z_t, g, theta_y, theta_w,
             ll_prev=None, prior_mean=None, tau2=1., *,
             g_q=0., tau2_q=1., kernel_type='isotropic_squared_exponential',
             kernel_factory=None):
    """Sample Q with likelihood p(Y | Q) and prior p(Q | updated R).

    g/theta_y/tau2 belong to the Y likelihood. theta_w/g_q/tau2_q belong
    to the Q prior. Uses the same matrix ESS algorithm as the two-layer Q.
    """
    return sample_two_layer_q(
        Yout,w_t,z_t,g_y=g,theta_y=theta_y,theta_q=theta_w,
        tau2_y=1. if tau2 is None else tau2,g_q=g_q,tau2_q=tau2_q,
        kernel_type=kernel_type,kernel_factory=_kernel_factory(w_t,kernel_factory),
        ll_prev=ll_prev,prior_mean=prior_mean)
