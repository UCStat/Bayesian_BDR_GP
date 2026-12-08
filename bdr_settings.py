"""Edit these settings, then run python3 Run_Example/run_one_case.py."""

from pathlib import Path
import numpy as np
REPO_ROOT = Path(__file__).resolve().parent

# Run selection
RUN_MODE = "simulation" # "simulation" or "application"
SAMPLE_SIZE =350 #600, 500, 300
TRAIN_FRACTION = 0.8
MAX_ROWS = None

# Training-only standardization
STANDARDIZE_X = False
STANDARDIZE_Y = False
SEED = 1000

# Simulation models
DATA_CASES = ["case1"] # case2
DATA_DIMENSIONS = [1] #2
POSTERIOR_DIMENSIONS = [1] #1, 2, 3
LAYERS = [1] #1, 2, 3
W_VARIANTS = ["full"] #"full", "W_Known", "No_W_Selective"
VARIANT_DIMENSIONS = None
KERNEL_TYPE = "isotropic_squared_exponential"

# Application models
APPLICATIONS = ["onera"]
ELLIPTICAL_OUTPUTS = [2]
ONERA_TARGETS = ["drag"]
APPLICATION_VARIANTS = ["full","No_W_Selective"]
APPLICATION_VARIANT_DIMENSIONS = None
APPLICATION_KERNELS = {
    "elliptical_pde": "separable_matern32",
    "onera": "separable_squared_exponential",
}

# Parallel model jobs
PARALLEL = True
MAX_WORKERS = 3
THREADS_PER_WORKER = 1

# MCMC controls
N_CHAINS = 3
N_ITERATIONS = 2000
BURN_IN = 500
THIN = 3

# Sampling methods
MV_SAMPLER = "rstiefel"
RSTIEFEL_RSCOL = None
USE_TF_GRADIENTS = True

# HMC tuning
HMC_STEP_SIZE = 0.0015
HMC_STEPS = 18  # Integration steps per HMC transition (T_step).
HMC_SAMPLES = HMC_STEPS # HMC transitions per W update (M); Gibbs keeps the last state.
SLIDING_WINDOW_L = 1.0
SLIDING_WINDOW_U = 2.0

# Lambda slice tuning
LAMBDA_SLICE_WIDTH = 1.0
LAMBDA_SLICE_MAX_STEPS_OUT = 100
LAMBDA_SLICE_MAX_SHRINK = 10000

# Prior parameters
TAU2_ALPHA1 = 1
TAU2_ALPHA2 = 0.001
GAMMA_SHAPE = 3/4
GAMMA_RATE_G_AND_THETA_Y = 3.9
GAMMA_RATE_THETA_Q = 3.9 / 3.0
GAMMA_RATE_THETA_R = 3.9 / 6.0
LAMBDA_GAMMA_SHAPE = 5.0 / 2.0
LAMBDA_GAMMA_RATE = 10.0 / 3.0

# Initial values
TAU2_INIT = 1e-2
G_INIT = 1e-5
THETA_INIT = 0.1
TAU2_Y_INIT = TAU2_INIT
G_Y_INIT = G_INIT
THETA_Y_INIT = THETA_INIT
THETA_Q_INIT = THETA_INIT
THETA_R_INIT = THETA_INIT

# Latent variance/nugget updates
SAMPLE_TAU2_Q = False
TAU2_Q_INIT = 1
SAMPLE_G_Q = False
G_Q_INIT = 9e-5
SAMPLE_TAU2_R = False
TAU2_R_INIT = 0.005
SAMPLE_G_R = False
G_R_INIT = 2e-6

# Numerical regularization
GP_NUMERICAL_JITTER = 9e-6
def matrix_initial_values(*, p, D, seed, run_mode="simulation", data_dim=None, true_W=None):
    """Full-model starts; D is ONE selected POSTERIOR_DIMENSIONS value.

    F ~ iid N(0,1), F = U diag(s) Vt. The sampler stores V=Vt.T.
    Flattened prior draws are reshaped to the required concentration matrices.
    Simulation matching dimensions start W at truth (polar-correcting small
    rounding errors in the stored generator matrices); all other W starts use
    rstiefel::rmf.matrix(U diag(s) Vt). Experimental/application data always
    use that draw for every D and layer; no W_true is needed or consulted.
    """
    import sys
    sampler_dir = str(REPO_ROOT / "Parameter Sampler")
    if sampler_dir not in sys.path:
        sys.path.insert(0,sampler_dir)
    from rstiefel_backend import rmf_matrix_rstiefel
    if not 1<=D<=p:
        raise ValueError('Initial matrices require 1 <= posterior D <= p.')
    rng = np.random.RandomState(seed)
    F = rng.randn(p,D)
    U, Ll, Vt = np.linalg.svd(F,full_matrices=False)
    M_init = U[:,:D]
    Lambda_init = np.diag(Ll)
    V_init = Vt.T
    match = run_mode=="simulation" and data_dim==D and true_W is not None
    if match:
        W_init = np.asarray(true_W,dtype=float)
        if D==1 and W_init.shape==(p,):
            W_init = W_init[:,None]
        if W_init.shape!=(p,D):
            raise ValueError(f'W_true must have shape ({p},{D}).')
        W_init = W_init.copy()
        if not np.isfinite(W_init).all():
            raise ValueError('W_true must be finite.')
        gram = W_init.T@W_init
        if not np.allclose(gram,np.eye(D),atol=1e-7,rtol=1e-7):
            if np.max(np.abs(gram-np.eye(D)))>1e-3:
                raise ValueError('W_true must have orthonormal columns; only small rounding errors are corrected.')
            U_true, _, Vt_true = np.linalg.svd(W_init,full_matrices=False)
            W_init = U_true@Vt_true  # Nearest Stiefel point; same column space.
    else:
        W_init = rmf_matrix_rstiefel((M_init@Lambda_init)@Vt,seed=int(rng.randint(2147483647)))
    prior_M = rmf_matrix_rstiefel(M_init.reshape(-1,1),seed=int(rng.randint(2147483647))).reshape(p,D)
    prior_V = rmf_matrix_rstiefel(V_init.reshape(-1,1),seed=int(rng.randint(2147483647))).reshape(D,D)
    return dict(M_init=M_init,Lambda_init=Lambda_init,V_init=V_init,W_init=W_init,
                prior_M=prior_M,prior_V=prior_V)
def latent_initial_value(value, *, n_train, D, name):
    """Independent N_D(0,I) rows for Q/R, freshly drawn inside EACH chain.

    Used by full, W_Known, No_W_Selective (and No_W) samplers. Explicit profile
    arrays override this rule; matrices always have shape (n_train,D).
    """
    if value is None:
        return np.random.normal(loc=0.,scale=1.,size=(n_train,D))
    array = np.asarray(value,dtype=float)
    if D==1 and array.shape==(n_train,):
        array = array[:,None]
    if array.shape!=(n_train,D) or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite with shape ({n_train},{D}).')
    return array.copy()
def initialization_description(*, run_mode, data_dim, D, layer, variant):
    full = variant in (None,'full')
    overrides = [key for key,value in INITIAL_VALUES_BY_MODEL.get((layer,D),{}).items()
                 if value is not None and (full or key in ('Q_init','R_init') or key.startswith(('tau2_','g_','theta_')))]
    return {
        'matrix_rule':'F_ij iid N(0,1); U,s,Vt=svd(F); M=U[:,:D]; Lambda=diag(s); V=Vt.T' if full else 'not used by this variant',
        'prior_rule':'rstiefel::rmf.matrix(flattened M/V column), reshaped to (p,D)/(D,D)' if full else 'not used by this variant',
        'W_rule':(('rstiefel::rmf.matrix(M Lambda V.T); no W_true used' if run_mode=='application' else
                   'W_true when simulation data_D==posterior_D; otherwise rstiefel::rmf.matrix(M Lambda V.T)') if full else
                  'fixed W_true' if variant=='W_Known' else 'selected input columns'),
        'W_default_source':('W_true' if run_mode=='simulation' and data_dim==D else 'rstiefel::rmf.matrix') if full else None,
        'rounded_truth_rule':('keep orthonormal W_true exactly; polar-correct Gram rounding error <=1e-3 for HMC; generated data unchanged'
                              if run_mode=='simulation' and full else None),
        'latent_rule':'Q/R rows independently N_D(0,I), drawn separately per chain and latent matrix; n=n_train',
        'explicit_profile_overrides':overrides,
    }

# Per-model initial overrides
INITIAL_VALUES_BY_MODEL = {
    # Layer 1: Y only.
    (1, 1): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
    },
    (1, 2): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
    },
    (1, 3): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
    },

    # Layer 2: Y and Q.
    (2, 1): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
    },
    (2, 2): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
    },
    (2, 3): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
    },

    # Layer 3: Y, Q and R.
    (3, 1): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
        "R_init": None,
        "tau2_r_init": TAU2_R_INIT, "theta_r_init": THETA_R_INIT, "g_r_init": G_R_INIT,
    },
    (3, 2): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
        "R_init": None,
        "tau2_r_init": TAU2_R_INIT, "theta_r_init": THETA_R_INIT, "g_r_init": G_R_INIT,
    },
    (3, 3): {
        "M_init": None, "V_init": None, "W_init": None, "Lambda_init": None,
        "tau2_y_init": TAU2_Y_INIT, "theta_y_init": THETA_Y_INIT, "g_y_init": G_Y_INIT,
        "Q_init": None,
        "tau2_q_init": TAU2_Q_INIT, "theta_q_init": THETA_Q_INIT, "g_q_init": G_Q_INIT,
        "R_init": None,
        "tau2_r_init": TAU2_R_INIT, "theta_r_init": THETA_R_INIT, "g_r_init": G_R_INIT,
    },
}
def initial_value_overrides(*, p, D, n_train, layer):
    """Resolve the selected profile once per model, in either run mode.

    Matrix functions can use the actual input/training dimensions instead of
    hard-coded sizes. None leaves the corresponding automatic start in place.
    Optional prior_M/prior_V entries are also accepted. Returned arrays are
    copied and validated by experiment_config before reaching a sampler.
    """
    profile = INITIAL_VALUES_BY_MODEL.get((layer, D), {})
    return {
        key: value(p=p, D=D, n_train=n_train, layer=layer) if callable(value) else value
        for key, value in profile.items() if value is not None
    }

# Prediction and saved reports
PREDICTIVE_SEED = 42
SIMULATION_OUTPUT_DIR = REPO_ROOT / "simulation_outputs"
APPLICATION_OUTPUT_DIR = REPO_ROOT / "application_outputs"
SAVE_PLOTS = True
SAVE_METRIC_PLOTS = True  # Metric_replicate RMSPE/MLPPD/CRPS boxplots; other methods save tables and values.
SAVE_METRIC_TABLES = True
SAVE_TIMING_PLOTS = True
SAVE_DIAGNOSTIC_TABLES = True
DIAGNOSTIC_TABLE_CI = 0.95
DIAGNOSTIC_STATIONARITY_ALPHA = 0.05
DIAGNOSTIC_RSCRIPT = None
SAVE_SAMPLES = True
CONTINUE_ON_ERROR = False
VERBOSE = False

# All three performance reports and parameter diagnostics are enabled by default.
# TC(mins): all-chain sampling + Gaussian approximation metrics/reports + parameter diagnostics.
# Additional mixture/replicate processing and prediction plots have separate timers.
PERFORMANCE_INTERVAL = 0.95
MIXTURE_POINT_PREDICTION = "median"
DIAGNOSTIC_PLOT_KINDS = ("traceplot", "acf", "histogram", "density")
DIAGNOSTIC_FONT_SIZE = 26
DIAGNOSTIC_MAX_LAG = 50
DIAGNOSTIC_PROJECTION_ROWS = 2  # None includes every unique projection row.
DIAGNOSTIC_PROJECTION_COLUMNS = 5  # None includes every unique projection column.
SAVE_PREDICTIVE_COMPONENTS = True

# Comparisons across completed models, saved outside simulation/application outputs.
RESULTS_PLOT_AUTO = True  # Requires every selected method to finish layers 1, 2 and 3 in the same batch.
RESULTS_PLOT_CHAIN = 1
RESULTS_PLOT_OUTPUT_DIR = REPO_ROOT / "Results_Plot"
