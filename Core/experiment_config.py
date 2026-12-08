"""Translate bdr_settings into runner and full-model sampler arguments."""

from pathlib import Path

import numpy as np

import bdr_settings as settings
from experiment_parallel import parallel_enabled
from gp_numerics import gp_numerical_jitter


INITIAL_KEYS = {
    "W_init", "M_init", "V_init", "Lambda_init", "prior_M", "prior_V",
    "Q_init", "R_init",
    *(f"{name}_{layer}_init" for name in ("tau2", "g", "theta") for layer in ("y", "q", "r")),
}


def _gp_initial_value(key, value, D):
    array = np.asarray(value,dtype=float)
    # A fixed latent GP can have no nugget. Sampled nuggets need a positive
    # start because their multiplicative proposal cannot move away from zero.
    switch = {'g_q_init':'SAMPLE_G_Q','g_r_init':'SAMPLE_G_R'}.get(key)
    allow_zero = switch is not None and not getattr(settings,switch,True)
    invalid = np.any(array < 0) if allow_zero else np.any(array <= 0)
    if not array.size or not np.isfinite(array).all() or invalid:
        bound = 'nonnegative' if allow_zero else 'positive'
        note = f' Zero requires {switch} = False.' if switch and not allow_zero else ''
        raise ValueError(f'{key} must contain finite, {bound} initial values.{note}')
    if key in ('tau2_y_init','g_y_init') and array.size != 1:
        raise ValueError(f'{key} must be a scalar.')
    if array.ndim > 1 or array.size not in (1,D):
        raise ValueError(f'{key} must be scalar or a length-{D} vector.')
    return float(array.reshape(-1)[0]) if array.size == 1 else array.copy()


def runner_defaults(*, application=False):
    result = {
        "n_chains": settings.N_CHAINS, "n_iterations": settings.N_ITERATIONS,
        "burn_in": settings.BURN_IN, "thin": settings.THIN,
        "seed": settings.SEED, "train_fraction": settings.TRAIN_FRACTION,
        "standardize_x":getattr(settings,'STANDARDIZE_X',False),
        "standardize_y":getattr(settings,'STANDARDIZE_Y',False),
        "parallel": parallel_enabled(getattr(settings, "PARALLEL", False)),
        "max_workers": getattr(settings, "MAX_WORKERS", 2),
        "threads_per_worker": getattr(settings, "THREADS_PER_WORKER", 1),
        "posterior_dimensions": list(settings.POSTERIOR_DIMENSIONS),
        "layers": list(settings.LAYERS), "mv_sampler": settings.MV_SAMPLER,
        "lambda_sampler": "slice_laplace", "rstiefel_rscol": settings.RSTIEFEL_RSCOL,
        "use_tf_gradients": settings.USE_TF_GRADIENTS,
        "sample_predictive_responses": True,
        "predictive_seed": settings.PREDICTIVE_SEED,
        "marginal_predictive": True,
        "marginal_predictive_pool_chains": False,
        "marginal_predictive_dpi": 600,
        "no_plots": not settings.SAVE_PLOTS, "no_save_samples": not settings.SAVE_SAMPLES,
        "metric_plots": getattr(settings, "SAVE_METRIC_PLOTS", True),
        "metric_tables": getattr(settings, "SAVE_METRIC_TABLES", True),
        "parameter_diagnostics": False,
        "continue_on_error": settings.CONTINUE_ON_ERROR, "verbose": settings.VERBOSE,
    }
    if application:
        result.update({
            "applications": list(getattr(settings, "APPLICATIONS", ["elliptical_pde", "onera"])),
            "elliptical_outputs": list(getattr(settings, "ELLIPTICAL_OUTPUTS", [1])),
            "onera_targets": list(getattr(settings, "ONERA_TARGETS", ["lift"])),
            "variants": list(getattr(settings, "APPLICATION_VARIANTS", ["full", "No_W_Selective"])),
            "variant_dimensions": getattr(settings, "APPLICATION_VARIANT_DIMENSIONS", None),
            "max_rows": settings.MAX_ROWS, "output_dir": Path(settings.APPLICATION_OUTPUT_DIR),
        })
    else:
        result.update({
            "sample_size": settings.SAMPLE_SIZE, "data_cases": list(settings.DATA_CASES),
            "data_dimensions": list(settings.DATA_DIMENSIONS), "w_variants": list(settings.W_VARIANTS),
            "variant_dimensions": getattr(settings, "VARIANT_DIMENSIONS", None), "kernel_type": settings.KERNEL_TYPE,
            "output_dir": Path(settings.SIMULATION_OUTPUT_DIR),
        })
    return result


def custom_initial_values(*, p, D, n_train, layer):
    values = dict(settings.initial_value_overrides(p=p, D=D, n_train=n_train, layer=layer))
    return validate_initial_values(values,p=p,D=D,n_train=n_train,layer=layer)


def validate_initial_values(values, *, p, D, n_train, layer):
    """Copy and validate automatic and user-supplied starts consistently."""
    unknown = values.keys() - INITIAL_KEYS
    if unknown:
        raise ValueError(f"Unknown initial_value_overrides keys: {sorted(unknown)}")
    values = {key: value for key, value in values.items() if value is not None}
    for key, value in values.items():
        array = np.asarray(value, dtype=float)
        if array.size == 0 or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain finite values.")
        if (key == 'R_init' or '_r_' in key) and layer < 3:
            raise ValueError(f'{key} applies only to layer 3 models.')
        if (key == 'Q_init' or '_q_' in key) and layer < 2:
            raise ValueError(f'{key} applies only to layer 2/3 models.')
        if key.startswith(("tau2_", "g_", "theta_")):
            values[key] = _gp_initial_value(key,value,D)
        elif key == 'Lambda_init':
            if array.shape == (D,D):
                diagonal = np.diag(array)
                if not np.allclose(array,np.diag(diagonal)):
                    raise ValueError('Lambda_init must be diagonal.')
                array = diagonal
            if array.shape != (D,) and not (D == 1 and array.ndim == 0):
                raise ValueError(f'Lambda_init must have shape ({D},) or ({D},{D}).')
            if np.any(array <= 0):
                raise ValueError('Lambda_init entries must be positive.')
            values[key] = np.array(array,dtype=float,copy=True).reshape(D)
        else:
            shapes = {'W_init':(p,D),'M_init':(p,D),'V_init':(D,D),
                      'prior_M':(p,D),'prior_V':(D,D),
                      'Q_init':(n_train,D),'R_init':(n_train,D)}
            shape = shapes[key]
            if D == 1 and array.ndim == 0 and shape == (1,1):
                array = array.reshape(1,1)
            if D == 1 and array.ndim == 1 and array.size == shape[0]:
                array = array[:,None]
            if array.shape != shape:
                raise ValueError(f'{key} must have shape {shape}, got {array.shape}.')
            if key in ('W_init','M_init','V_init') and not np.allclose(array.T@array,np.eye(D),atol=1e-7,rtol=1e-7):
                raise ValueError(f'{key} must have orthonormal columns; use an orthonormal matrix, for example np.eye(p,D) for W/M.')
            values[key] = array.copy()
    return values


def model_settings(D, *, full, initial_values, kernel_type=None):
    """Effective prior, initialization, and tuning settings for one model."""
    from kernel_parameters import lengthscale_initial_value
    kernel_type = settings.KERNEL_TYPE if kernel_type is None else kernel_type
    theta = settings.THETA_INIT
    result = {
        "eps_hmc": settings.HMC_STEP_SIZE,
        "T_step_hmc": settings.HMC_STEPS,
        "M_hmc": settings.HMC_SAMPLES,
        "alpha1_tau2": settings.TAU2_ALPHA1,
        "alpha2_tau2": settings.TAU2_ALPHA2,
        "beta1_g": settings.GAMMA_SHAPE,
        "beta2_g": settings.GAMMA_RATE_G_AND_THETA_Y,
        "gamma1_theta": settings.GAMMA_SHAPE,
        "gamma2_theta": settings.GAMMA_RATE_G_AND_THETA_Y,
        "gamma2_theta_y": settings.GAMMA_RATE_G_AND_THETA_Y,
        "gamma2_theta_q": settings.GAMMA_RATE_THETA_Q,
        "gamma2_theta_r": settings.GAMMA_RATE_THETA_R,
        "l_g": settings.SLIDING_WINDOW_L,
        "u_g": settings.SLIDING_WINDOW_U,
        "l_theta": settings.SLIDING_WINDOW_L,
        "u_theta": settings.SLIDING_WINDOW_U,
        "sampler_options": {
            "lambda_b1": settings.LAMBDA_GAMMA_SHAPE,
            "lambda_b2": settings.LAMBDA_GAMMA_RATE,
            "slice_width": settings.LAMBDA_SLICE_WIDTH,
            "slice_max_steps_out": settings.LAMBDA_SLICE_MAX_STEPS_OUT,
            "slice_max_shrink": settings.LAMBDA_SLICE_MAX_SHRINK,
            "sample_tau2_q": getattr(settings,'SAMPLE_TAU2_Q',True),
            "sample_g_q": getattr(settings,'SAMPLE_G_Q',True),
            "sample_tau2_r": getattr(settings,'SAMPLE_TAU2_R',True),
            "sample_g_r": getattr(settings,'SAMPLE_G_R',True),
        },
    }
    for name, value in (("tau2", settings.TAU2_INIT), ("g", settings.G_INIT), ("theta", theta)):
        for layer in ("y", "q", "r"):
            key = f'{name}_{layer}_init'
            start = initial_values.get(key,getattr(settings,f'{name.upper()}_{layer.upper()}_INIT',value))
            result[key] = _gp_initial_value(key,start,D)
    result.update({
        key: value for key, value in initial_values.items()
        if key in INITIAL_KEYS and (full or key in ('Q_init','R_init') or key.startswith(("tau2_", "g_", "theta_")))
    })
    if full:
        for layer in ('q','r'):
            key = f'theta_{layer}_init'
            value = np.asarray(result[key],dtype=float).reshape(-1)
            if value.size not in (1,D):
                raise ValueError(f'{key} must be scalar or a length-{D} vector.')
            result[key] = float(value[0]) if D == 1 else (np.full(D,value[0]) if value.size == 1 else value.copy())
    if full or kernel_type.startswith('isotropic_'):
        result['theta_y_init'] = lengthscale_initial_value(result['theta_y_init'],D,kernel_type,name='theta_y_init')
    return result


def apply_full_sampler_options(sampler, options):
    """Apply options before drawing the first Lambda prior value."""
    for key in ('sample_tau2_q','sample_g_q','sample_tau2_r','sample_g_r'):
        value=options.get(key,True)  # Direct-class/API calls retain their previous default.
        if not isinstance(value,(bool,np.bool_)):
            raise ValueError(f'{key} must be True or False.')
        setattr(sampler,key,bool(value))
    attrs = {
        "alpha1_tau2": "alpha1", "alpha2_tau2": "alpha2",
        "beta1_g": "beta1", "beta2_g": "beta2",
        "gamma1_theta": "gamma1", "gamma2_theta": "gamma2",
        "gamma2_theta_y": "gamma2_y", "gamma2_theta_q": "gamma2_q",
        "gamma2_theta_r": "gamma2_r", "l_g": "l", "u_g": "u",
        "eps_hmc": "eps_hmc", "T_step_hmc": "T_step_hmc",
        "lambda_b1": "lambda_b1", "lambda_b2": "lambda_b2",
    }
    for key, attr in attrs.items():
        if key in options and hasattr(sampler, attr):
            setattr(sampler, attr, options[key])
    sampler.M_hmc = options.get("M_hmc", 1)


def validate_experiment_settings(args):
    """Reject invalid shared controls before generating data or running chains."""
    gp_numerical_jitter()
    results_auto=getattr(settings,'RESULTS_PLOT_AUTO',True)
    if not isinstance(results_auto,(bool,np.bool_)):
        raise ValueError('RESULTS_PLOT_AUTO must be True or False.')
    if results_auto:
        chain=getattr(settings,'RESULTS_PLOT_CHAIN',1)
        if isinstance(chain,(bool,np.bool_)) or not isinstance(chain,(int,np.integer)) or not 1<=chain<=args.n_chains:
            raise ValueError('RESULTS_PLOT_CHAIN must select an available chain between 1 and N_CHAINS.')
    interval=getattr(settings,'PERFORMANCE_INTERVAL',.95)
    if isinstance(interval,bool) or not np.isfinite(interval) or not 0<interval<1:
        raise ValueError('PERFORMANCE_INTERVAL must be between zero and one.')
    if getattr(settings,'MIXTURE_POINT_PREDICTION','median') not in ('mean','median'):
        raise ValueError('MIXTURE_POINT_PREDICTION must be mean or median.')
    for name in ('DIAGNOSTIC_FONT_SIZE','DIAGNOSTIC_MAX_LAG','DIAGNOSTIC_PROJECTION_ROWS','DIAGNOSTIC_PROJECTION_COLUMNS'):
        value=getattr(settings,name,None)
        if value is not None and (isinstance(value,bool) or not isinstance(value,int) or value<1):
            raise ValueError(f'{name} must be a positive integer or None for projection limits.')
    kinds=getattr(settings,'DIAGNOSTIC_PLOT_KINDS',())
    if not isinstance(kinds,(tuple,list)) or any(kind not in ('traceplot','acf','histogram','density') for kind in kinds):
        raise ValueError('DIAGNOSTIC_PLOT_KINDS contains an unsupported plot kind.')
    for key in ('standardize_x','standardize_y'):
        if not isinstance(getattr(args,key,False),(bool,np.bool_)):
            raise ValueError(f'{key.upper()} must be True or False.')
    for key in ('SAMPLE_TAU2_Q','SAMPLE_G_Q','SAMPLE_TAU2_R','SAMPLE_G_R'):
        if not isinstance(getattr(settings,key,True),(bool,np.bool_)):
            raise ValueError(f'{key} must be True or False.')
    if not 0 < args.train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    for name in ("max_workers", "threads_per_worker"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(args.marginal_predictive_dpi, bool) or not isinstance(args.marginal_predictive_dpi, int) or args.marginal_predictive_dpi <= 0:
        raise ValueError("marginal_predictive_dpi must be a positive integer.")
    for name in (
        "HMC_STEP_SIZE", "TAU2_ALPHA1", "TAU2_ALPHA2", "GAMMA_SHAPE",
        "GAMMA_RATE_G_AND_THETA_Y", "GAMMA_RATE_THETA_Q", "GAMMA_RATE_THETA_R",
        "LAMBDA_GAMMA_SHAPE", "LAMBDA_GAMMA_RATE", "LAMBDA_SLICE_WIDTH",
        "TAU2_INIT", "G_INIT", "THETA_INIT",
    ):
        value = getattr(settings, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive in bdr_settings.py.")
    for name, minimum in (
        ("HMC_STEPS", 1), ("HMC_SAMPLES", 1), ("LAMBDA_SLICE_MAX_STEPS_OUT", 1),
        ("LAMBDA_SLICE_MAX_SHRINK", 1),
    ):
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum} in bdr_settings.py.")
    if not (np.isfinite(settings.SLIDING_WINDOW_L) and np.isfinite(settings.SLIDING_WINDOW_U)
            and 0 < settings.SLIDING_WINDOW_L < settings.SLIDING_WINDOW_U):
        raise ValueError("Require 0 < SLIDING_WINDOW_L < SLIDING_WINDOW_U.")
