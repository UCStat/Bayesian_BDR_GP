"""
Run Multi-Chain Gibbs Sampler - Complete Interface with All Parameters

This is the main entry point for running multi-chain MCMC sampling.
ALL hyperparameters are exposed for user configuration.
"""

import numpy as np
import sys
import os
import json
from pathlib import Path
from typing import Optional, Union, List, Dict
from scipy.linalg import svd

base_dir = Path(__file__).resolve().parents[1]
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

# User-editable defaults are shared with the experiment runners.
import bdr_settings as settings
from data_standardization import DataStandardization

LAMBDA_GAMMA_SHAPE = settings.LAMBDA_GAMMA_SHAPE
LAMBDA_GAMMA_RATE = settings.LAMBDA_GAMMA_RATE


def _draw_prior_lambda_diag(D: int) -> np.ndarray:
    """
    Draw diagonal Lambda prior values from Gamma(5/2, 10/3) and return diag matrix.
    Uses scipy/numpy shape-scale parameterization with scale = 1/rate.
    """
    draws = np.random.gamma(
        shape=LAMBDA_GAMMA_SHAPE,
        scale=1.0 / LAMBDA_GAMMA_RATE,
        size=D
    ).astype(float)
    return np.diag(draws)

# Add module directories to path
for folder in ["Multichain", "Gibbs Sampling", "Parameter Sampler", "Metrics and Plots", "Data Generation"]:
    folder_path = str(base_dir / folder)
    if folder_path not in sys.path:
        sys.path.insert(0, folder_path)

from multichain_sampler_D1 import MultiChainSampler as MultiChainSampler_D1  # type: ignore[import]
from multichain_sampler_Dgeneral import MultiChainSampler as MultiChainSampler_Dgeneral  # type: ignore[import]
from multichain_sampler_L1_variants import MultiChainSampler_L1_Variants  # type: ignore[import]
from multichain_sampler_L2_variants import MultiChainSampler_L2_Variants  # type: ignore[import]
from multichain_sampler_L3_variants import MultiChainSampler_L3_Variants  # type: ignore[import]
from Data_generation import generate_case1_1d, generate_case1_2d  # type: ignore[import]
from BDR_metrics import compute_chain_metrics_summary, compute_normal_predictive_case  # type: ignore[import]
from BDR_marginal_predictive import compute_marginal_predictive, write_marginal_predictive
from sampling_timing import write_sampling_timing
from run_artifacts import artifact_path
from posterior_storage import save_posterior_samples
from lambda_sampler_backend import LAMBDA_SAMPLERS
from parameter_sampler_D1 import rmf_matrixN, rmf_matrix  # type: ignore[import]
from parameter_sampler_Dgeneral import rmf_matrixN as rmf_matrixN_Dgeneral, rmf_matrix as rmf_matrix_Dgeneral  # type: ignore[import]

# Import Layer 1 variants
try:
    from gibbs_sampler_layers_L1_variants import (  # type: ignore[import]
        GibbsSampler1Layer_W_Known,
        GibbsSampler1Layer_No_W,
        GibbsSampler1Layer_No_W_Selective
    )
except ImportError:
    print("Warning: Could not import Layer 1 variant samplers")

# Import Layer 2 variants
try:
    from gibbs_sampler_layers_L2_variants import (  # type: ignore[import]
        GibbsSampler2Layer_W_Known,
        GibbsSampler2Layer_No_W,
        GibbsSampler2Layer_No_W_Selective
    )
except ImportError:
    print("Warning: Could not import Layer 2 variant samplers")

# Import Layer 3 variants
try:
    from gibbs_sampler_layers_L3_variants import (  # type: ignore[import]
        GibbsSampler3Layer_W_Known,
        GibbsSampler3Layer_No_W,
        GibbsSampler3Layer_No_W_Selective
    )
except ImportError:
    print("Warning: Could not import Layer 3 variant samplers")


def _get_r_coda_handles(r_home: Optional[str] = None):
    """Load R/coda via rpy2."""
    if r_home is not None:
        os.environ["R_HOME"] = r_home
    
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr, isinstalled
        from rpy2.robjects import pandas2ri
        from rpy2.robjects.conversion import localconverter
    except Exception as exc:
        raise RuntimeError(
            "rpy2 could not load R. Make sure R is installed and R_HOME is correct."
        ) from exc
    
    if not isinstalled("coda"):
        utils = importr("utils")
        utils.install_packages("coda", repos="https://cloud.r-project.org")
    
    coda = importr("coda")
    return ro, coda, pandas2ri, localconverter


def _component_names(prefix: str, shape: tuple) -> List[str]:
    """Generate parameter component names for vector/tensor parameters."""
    if len(shape) == 0:
        return [prefix]
    
    names: List[str] = []
    for idx in np.ndindex(shape):
        idx1 = ",".join(str(i + 1) for i in idx)
        names.append(f"{prefix}[{idx1}]")
    return names


def _extract_parameter_array(
    chain: dict,
    parameter: str,
    burn: int = 500,
    use_projection_for_W: bool = False
) -> tuple[np.ndarray, List[str]]:
    """
    Extract parameter draws as a 2D array (n_draws, n_components).
    Special handling for W matrix chains with optional W W^T projection.
    """
    if parameter not in chain:
        raise KeyError(f"Parameter '{parameter}' not found in chain keys: {list(chain.keys())}")
    
    arr = np.asarray(chain[parameter], dtype=float)
    if arr.ndim < 1:
        raise ValueError(f"Expected at least 1D array for '{parameter}', got shape {arr.shape}")
    
    arr = arr[burn:]
    if arr.shape[0] == 0:
        raise ValueError(f"No draws left for '{parameter}' after burn={burn}")
    
    if parameter == "W" and arr.ndim == 3:
        n, p, d = arr.shape
        rows = []
        
        if use_projection_for_W:
            for W in arr:
                rows.append((W @ W.T).ravel())
            X = np.vstack(rows)
            names = [f"WWT[{i+1},{j+1}]" for i in range(p) for j in range(p)]
        else:
            for W in arr:
                rows.append(W.ravel())
            X = np.vstack(rows)
            names = [f"W[{i+1},{j+1}]" for i in range(p) for j in range(d)]
        
        return X, names
    
    n = arr.shape[0]
    tail_shape = tuple(arr.shape[1:])
    X = arr.reshape(n, -1)
    names = _component_names(parameter, tail_shape)
    return X, names


def _parameter_diagnostics_from_arrays(
    arrays: List[np.ndarray],
    param_names: List[str],
    ci: float,
    ro,
    coda,
    pandas2ri,
    localconverter
) -> Dict[str, "pd.DataFrame"]:
    """Compute summary, Heidelberger-Welch/ESS, and R-hat from extracted arrays."""
    import pandas as pd
    
    alpha = 1.0 - ci
    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0
    
    summary_rows = []
    for chain_id, X in enumerate(arrays, start=1):
        for j, nm in enumerate(param_names):
            x = X[:, j]
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            
            summary_rows.append({
                "chain": chain_id,
                "parameter": nm,
                "median": float(np.median(x)),
                "mean": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                f"ci_{100*q_low:.1f}%": float(np.quantile(x, q_low)),
                f"ci_{100*q_high:.1f}%": float(np.quantile(x, q_high)),
                "n": int(x.size)
            })
    
    summary_df = pd.DataFrame(summary_rows)
    
    heidel_rows = []
    for chain_id, X in enumerate(arrays, start=1):
        for j, nm in enumerate(param_names):
            x = X[:, j]
            x = x[np.isfinite(x)]
            if x.size < 5:
                continue
            
            r_vec = ro.FloatVector(x.tolist())
            mcmc_obj = coda.mcmc(r_vec, start=1)
            
            out = coda.heidel_diag(mcmc_obj)
            ess = coda.effectiveSize(mcmc_obj)
            
            with localconverter(ro.default_converter + pandas2ri.converter):
                df = ro.conversion.rpy2py(out)
                ess_py = ro.conversion.rpy2py(ess)
            
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            
            if df.shape[1] >= 6:
                df = df.iloc[:, :6].copy()
            else:
                # Fallback if conversion shape differs
                vals = df.to_numpy().ravel()
                vals = np.pad(vals, (0, max(0, 6 - vals.size)), constant_values=np.nan)[:6]
                df = pd.DataFrame([vals])
            
            df.columns = ["stest", "start", "pvalue", "htest", "mean", "halfwidth"]
            df["stest"] = df["stest"].map({1.0: "passed", 0.0: "failed"}).fillna(df["stest"])
            df["htest"] = df["htest"].map({1.0: "passed", 0.0: "failed"}).fillna(df["htest"])
            df["ess"] = float(np.asarray(ess_py).squeeze())
            
            df.insert(0, "parameter", nm)
            df.insert(0, "chain", chain_id)
            heidel_rows.append(df)
    
    heidel_df = pd.concat(heidel_rows, ignore_index=True) if heidel_rows else pd.DataFrame()
    
    n = min(a.shape[0] for a in arrays)
    arrays_trunc = [a[:n, :] for a in arrays]
    m = len(arrays_trunc)
    
    if m < 2:
        raise ValueError("Need at least 2 chains for R-hat.")
    
    chain_means = np.vstack([a.mean(axis=0) for a in arrays_trunc])
    chain_vars = np.vstack([a.var(axis=0, ddof=1) for a in arrays_trunc])
    
    W_within = chain_vars.mean(axis=0)
    mean_of_means = chain_means.mean(axis=0)
    B = (n / (m - 1)) * ((chain_means - mean_of_means) ** 2).sum(axis=0)
    var_hat = ((n - 1) / n) * W_within + (1 / n) * B
    
    rhat = np.full_like(W_within, np.nan, dtype=float)
    ok = W_within > 0
    rhat[ok] = np.sqrt(var_hat[ok] / W_within[ok])
    
    rhat_df = pd.DataFrame({"parameter": param_names, "rhat": rhat})
    
    return {"summary": summary_df, "heidel": heidel_df, "rhat": rhat_df}


def parameter_diagnostics(
    chains: List[dict],
    parameter: str,
    burn: int = 500,
    ci: float = 0.95,
    r_home: Optional[str] = None,
    use_projection_for_W: bool = False
) -> Dict[str, "pd.DataFrame"]:
    """
    Full diagnostics for one parameter across chains (summary, Heidel/ESS, R-hat).
    """
    ro, coda, pandas2ri, localconverter = _get_r_coda_handles(r_home=r_home)
    extracted = [
        _extract_parameter_array(ch, parameter, burn=burn, use_projection_for_W=use_projection_for_W)
        for ch in chains
    ]
    
    arrays = [item[0] for item in extracted]
    param_names = extracted[0][1]
    return _parameter_diagnostics_from_arrays(arrays, param_names, ci, ro, coda, pandas2ri, localconverter)


def W_diagnostics(
    chains: List[dict],
    burn: int = 500,
    ci: float = 0.95,
    use_projection: bool = False,
    r_home: Optional[str] = None
) -> Dict[str, "pd.DataFrame"]:
    """
    Full diagnostics for W across chains.

    Returns a dictionary with:
      - 'summary': median, mean, sd, CI for each chain and W component
      - 'heidel': Heidelberger-Welch + ESS for each chain and component
      - 'rhat': Gelman-Rubin R-hat for each component
    """
    return parameter_diagnostics(
        chains=chains,
        parameter="W",
        burn=burn,
        ci=ci,
        r_home=r_home,
        use_projection_for_W=use_projection
    )


def compute_multichain_parameter_diagnostics(
    chains: List[dict],
    burn: int = 500,
    ci: float = 0.95,
    use_projection_for_W: bool = False,
    r_home: Optional[str] = None,
    parameters: Optional[List[str]] = None
) -> Dict[str, Dict[str, "pd.DataFrame"]]:
    """
    Compute coda diagnostics for multiple parameters; W uses matrix-specific handling.
    """
    if len(chains) < 2:
        raise ValueError("Need at least 2 chains for multi-chain diagnostics.")
    
    if parameters is None:
        # Core model parameters across all sampler variants/layers
        default_order = [
            "tau2_y", "g_y", "theta_D_y",
            "tau2", "g", "theta_D",
            "g_q", "g_r",
            "theta_y", "theta_q", "theta_r",
            "W"
        ]
        chain_keys = set(chains[0].keys())
        parameters = [p for p in default_order if p in chain_keys]
    
    if len(parameters) == 0:
        raise ValueError("No matching parameters found for diagnostics.")
    
    ro, coda, pandas2ri, localconverter = _get_r_coda_handles(r_home=r_home)
    diagnostics: Dict[str, Dict[str, "pd.DataFrame"]] = {}
    
    for param in parameters:
        extracted = [
            _extract_parameter_array(
                ch,
                parameter=param,
                burn=burn,
                use_projection_for_W=(use_projection_for_W if param == "W" else False)
            )
            for ch in chains
        ]
        
        arrays = [item[0] for item in extracted]
        param_names = extracted[0][1]
        diagnostics[param] = _parameter_diagnostics_from_arrays(
            arrays, param_names, ci, ro, coda, pandas2ri, localconverter
        )
    
    return diagnostics


# =============================================================================
# HELPER FUNCTION FOR INITIALIZATION (D=1)
# =============================================================================

def initialize_M_Lambda_V_W_D1(p: int, D: int = 1, seed: Optional[int] = None) -> dict:
    """
    Initialize M, Lambda, V, W, and their priors for D=1 using SVD-based procedure.
    
    Args:
        p: Input dimension
        D: Reduced dimension (must be 1)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with:
            - M_init: Initial M matrix (p, D)
            - Lambda_init: Initial Lambda matrix (D, D)
            - V_init: Initial V matrix (D, D)
            - W_init: Initial W matrix (p, D)
            - prior_M: Prior for M (p, D)
            - prior_V: Prior for V (D, D)
            - prior_Lambda: Prior for Lambda (D, D)
    """
    if D != 1:
        raise ValueError("This function only supports D=1")
    
    if seed is not None:
        np.random.seed(seed)
    
    # Step 1: Generate random matrix
    F = np.random.randn(p, D)
    
    # Step 2: SVD
    Mm_init, Ll, V_init = svd(F, full_matrices=False)
    
    # Step 3: Extract M_init (for D=1, take first column)
    M_init = Mm_init[:, :D]  # Shape: (p, 1)
    
    # Step 4: Lambda_init from SVD singular values
    Lambda_init = np.diag(Ll)  # Shape: (1, 1)
    # Step 5: Compute priors
    prior_M = rmf_matrixN(M=M_init.reshape(-1, 1))  # Shape: (p, 1)
    prior_V = rmf_matrix(M=V_init)  # Shape: (1, 1)
    prior_Lambda = _draw_prior_lambda_diag(D)  # Shape: (1, 1), Gamma(5/2, 10/3)
    
    # Step 6: Compute W_init
    # W_init = rmf_matrixN(M=(M_init.reshape(-1, 1) @ Lambda_init) @ V_init)
    # For D=1: M_init is (p, 1), Lambda_init is (1, 1), V_init is (1, 1)
    W_init = rmf_matrixN(M=(M_init @ Lambda_init) @ V_init)  # Shape: (p, 1)
    
    return {
        'M_init': M_init,
        'Lambda_init': Lambda_init,
        'V_init': V_init,
        'W_init': W_init,
        'prior_M': prior_M,
        'prior_V': prior_V,
        'prior_Lambda': prior_Lambda
    }


# =============================================================================
# HELPER FUNCTION FOR INITIALIZATION (D>1)
# =============================================================================

def initialize_M_Lambda_V_W_Dgeneral(p: int, D: int, seed: Optional[int] = None) -> dict:
    """
    Initialize M, Lambda, V, W, and their priors for D>1 using SVD-based procedure.
    
    Args:
        p: Input dimension
        D: Reduced dimension (must be >1, e.g., 2, 3, 5)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with:
            - M_init: Initial M matrix (p, D)
            - Lambda_init: Initial Lambda matrix (D, D)
            - V_init: Initial V matrix (D, D)
            - W_init: Initial W matrix (p, D)
            - prior_M: Prior for M (p, D)
            - prior_V: Prior for V (D, D)
            - prior_Lambda: Prior for Lambda (D, D)
    """
    if D < 2:
        raise ValueError("This function only supports D>1. For D=1, use initialize_M_Lambda_V_W_D1")
    
    if seed is not None:
        np.random.seed(seed)
    
    # Step 1: F = np.random.randn(p, D)
    F = np.random.randn(p, D)
    
    # Step 2: Mm_init, Ll, V_init = svd(F)
    Mm_init, Ll, V_init = svd(F, full_matrices=False)
    
    # Step 3: M_init = Mm_init[:, :D]
    M_init = Mm_init[:, :D]
    
    # Step 4: Lambda_init = np.diag(Ll)
    Lambda_init = np.diag(Ll)
    
    # Step 5: prior_M = rmf_matrixN(M=M_init)
    prior_M = rmf_matrixN_Dgeneral(M=M_init)
    
    # Step 6: prior_V = rmf_matrix(M=V_init)
    prior_V = rmf_matrix_Dgeneral(M=V_init)
    
    # Step 7: prior_Lambda ~ Gamma(5/2, 10/3) componentwise on the diagonal
    prior_Lambda = _draw_prior_lambda_diag(D)
    
    # Step 8: W_init = rmf_matrixN(M=(M_init @ Lambda_init) @ V_init.T)
    W_init = rmf_matrixN_Dgeneral(M=(M_init @ Lambda_init) @ V_init.T)
    
    return {
        'M_init': M_init,
        'Lambda_init': Lambda_init,
        'V_init': V_init,
        'W_init': W_init,
        'prior_M': prior_M,
        'prior_V': prior_V,
        'prior_Lambda': prior_Lambda
    }


# =============================================================================
# CONFIGURATION FUNCTIONS FOR DIFFERENT D AND LAYER COMBINATIONS
# =============================================================================

def get_default_config(D: int, layer: int, n_train: int, p: int) -> dict:
    """
    Get default configuration for specific D and layer combination.
    
    Args:
        D: Reduced dimension (1, 2, 3, 4, 5, ...)
        layer: Layer architecture (1, 2, or 3)
        n_train: Number of training samples
        p: Input dimension
        
    Returns:
        Dictionary with all configuration parameters
    """
    config = {
        # Model
        'D': D,
        'layer': layer,
        
        # MCMC defaults
        'n_chains': 3,
        'n_iterations': 2000,
        'burn_in': 500,
        'thin': 2,
        
        # Estimation
        'use_mle_tau2': False,
        'use_mle_g': False,
        'use_mle_theta': False,
        'use_mle_all': False,
        'use_tf_gradients': True if D > 1 else False,
        
        # Kernel selection (for D=1, Layer=1)
        'kernel_type': 'isotropic_squared_exponential',
        
        # HMC parameters
        'eps_hmc': 0.001,
        'T_step_hmc': 17,
        'M_hmc': 1,
        
        # Priors: tau2
        'alpha1_tau2': 1.0,
        'alpha2_tau2': 1000.0,
        
        # Priors: g (nugget)
        'beta1_g': 0.01,
        'beta2_g': 0.005,
        'l_g': 1.0,
        'u_g': 2.0,
        
        # Priors: theta (lengthscale) - Gamma(3/2, b)
        'gamma1_theta': 1.5,
        'l_theta': 1.0,
        'u_theta': 2.0,
        
        # Priors: Lambda
        'lambda_sampler': 'slice_laplace',
        
        # Priors: M and V
        'prior_M': None,  # Default: zeros(p, D)
        'prior_V': None,  # Default: zeros(D, D)
        'mv_sampler': 'python',
        'rstiefel_rscol': None,
        
        # Initialization: common
        'W_init': None,  # Will be randomly initialized
        'tau2_y_init': 0.005,
    }
    
    # Layer-specific initialization and priors
    if layer == 1:
        config.update({
            'gamma2_theta': 3.9,  # b_theta = 3.9 for 1-layer
            'g_y_init': 0.00009,
            'theta_y_init': np.ones(D) if D > 1 else 1.0,
        })
    elif layer == 2:
        config.update({
            'gamma2_theta_y': 3.9,    # Outer layer: b_y = 3.9
            'gamma2_theta_q': 3.9/3,  # Inner layer: b_q = 3.9/3 = 1.3
            'tau2_q_init': 0.005,
            'g_y_init': 0.00009,
            'g_q_init': 0.00009,
            'theta_y_init': np.ones(D) if D > 1 else 1.0,
            'theta_q_init': np.ones(D) if D > 1 else 1.0,
            'Q_init': None,  # Will be randomly initialized
        })
    else:  # layer == 3
        config.update({
            'gamma2_theta_y': 3.9,    # Outer layer: b_y = 3.9
            'gamma2_theta_q': 3.9/3,  # Middle layer: b_q = 3.9/3 = 1.3
            'gamma2_theta_r': 3.9/6,  # Inner layer: b_r = 3.9/6 = 0.65
            'tau2_q_init': 0.005,
            'tau2_r_init': 0.005,
            'g_y_init': 0.00009,
            'g_q_init': 0.00009,
            'g_r_init': 0.00009,
            'theta_y_init': np.ones(D) if D > 1 else 1.0,
            'theta_q_init': np.ones(D) if D > 1 else 1.0,
            'theta_r_init': np.ones(D) if D > 1 else 1.0,
            'Q_init': None,
            'R_init': None,
        })
    
    return config


def create_config_D1_L1(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=1, Layer=1 (simplest case).
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 1, 'layer': 1,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'use_mle_all': False, 'use_tf_gradients': False,
        'kernel_type': 'isotropic_squared_exponential',
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5, 'gamma2_theta': 3.9, 'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'g_y_init': 0.00009, 'theta_y_init': 1.0,
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_D1(p=p, D=1, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D1_L2(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=1, Layer=2 (2-layer Deep GP).
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 1, 'layer': 2,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False,      # Individual MLE flag for tau2 (Y layer)
        'use_mle_g_y': False,       # Individual MLE flag for g_y (Y layer)
        'use_mle_theta_y': False,   # Individual MLE flag for theta_y (Y layer)
        'use_mle_all': False,       # Joint MLE for all (overrides individual flags)
        'use_tf_gradients': False,
        'kernel_type': 'isotropic_squared_exponential',  # Kernel selection
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9,     # Outer layer: b_y = 3.9
        'gamma2_theta_q': 3.9/3,   # Inner layer: b_q = 3.9/3 = 1.3
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009,
        'theta_y_init': 1.0, 'theta_q_init': 1.0,
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_D1(p=p, D=1, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D1_L3(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=1, Layer=3 (3-layer Deep GP).
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 1, 'layer': 3,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False,      # Individual MLE flag for tau2 (Y layer)
        'use_mle_g_y': False,       # Individual MLE flag for g_y (Y layer)
        'use_mle_theta_y': False,   # Individual MLE flag for theta_y (Y layer)
        'use_mle_all': False,       # Joint MLE for all (overrides individual flags)
        'use_tf_gradients': False,
        'kernel_type': 'isotropic_squared_exponential',  # Kernel selection
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9,     # Outer layer: b_y = 3.9
        'gamma2_theta_q': 3.9/3,   # Middle layer: b_q = 3.9/3 = 1.3
        'gamma2_theta_r': 3.9/6,   # Inner layer: b_r = 3.9/6 = 0.65
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'tau2_r_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009, 'g_r_init': 0.00009,
        'theta_y_init': 1.0, 'theta_q_init': 1.0, 'theta_r_init': 1.0,
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_D1(p=p, D=1, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D2_L1(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=2, Layer=1.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 2, 'layer': 1,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'use_mle_g_y': False, 'use_mle_theta_y': False,
        'use_mle_all': False, 'use_tf_gradients': True,
        'kernel_type': 'separable_squared_exponential',  # TF recommended for D>1
        'kernel_type': 'separable_squared_exponential',
        'eps_hmc': 0.09, 'T_step_hmc': 15,
        'alpha1_tau2': 0.001, 'alpha2_tau2': 0.001,
        'beta1_g': 3/2, 'beta2_g': 3.9, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5, 'gamma2_theta': 3.9, 'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'g_y_init': 0.00009, 'theta_y_init': np.ones(2),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=2, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D2_L2(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=2, Layer=2.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 2, 'layer': 2,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': False, 'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009,
        'theta_y_init': np.ones(2), 'theta_q_init': np.ones(2),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=2, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D2_L3(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=2, Layer=3.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 2, 'layer': 3,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': False, 'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3, 'gamma2_theta_r': 3.9/6,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'tau2_r_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009, 'g_r_init': 0.00009,
        'theta_y_init': np.ones(2), 'theta_q_init': np.ones(2), 'theta_r_init': np.ones(2),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=2, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D3_L1(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=3, Layer=1.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 3, 'layer': 1,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'use_mle_g_y': False, 'use_mle_theta_y': False,
        'use_mle_all': False, 'use_tf_gradients': True,
        'kernel_type': 'separable_squared_exponential',
        'kernel_type': 'separable_squared_exponential',
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5, 'gamma2_theta': 3.9, 'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'g_y_init': 0.00009, 'theta_y_init': np.ones(3),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=3, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D3_L2(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=3, Layer=2.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 3, 'layer': 2,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': False, 'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009,
        'theta_y_init': np.ones(3), 'theta_q_init': np.ones(3),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=3, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D3_L3(p: Optional[int] = None, seed: Optional[int] = None, **kwargs) -> dict:
    """
    Configuration for D=3, Layer=3.
    
    Args:
        p: Input dimension. If provided, will initialize M, Lambda, V, W using SVD procedure.
        seed: Random seed for initialization (if p is provided).
        **kwargs: Additional configuration overrides.
    """
    base = {
        'D': 3, 'layer': 3,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': False, 'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3, 'gamma2_theta_r': 3.9/6,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'tau2_r_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009, 'g_r_init': 0.00009,
        'theta_y_init': np.ones(3), 'theta_q_init': np.ones(3), 'theta_r_init': np.ones(3),
        'W_init': None, 'M_init': None, 'V_init': None, 'Lambda_init': None,
    }
    
    # If p is provided, initialize M, Lambda, V, W using SVD procedure
    if p is not None:
        init_dict = initialize_M_Lambda_V_W_Dgeneral(p=p, D=3, seed=seed)
        base.update({
            'W_init': init_dict['W_init'],
            'M_init': init_dict['M_init'],
            'V_init': init_dict['V_init'],
            'Lambda_init': init_dict['Lambda_init'],
            'prior_M': init_dict['prior_M'],
            'prior_V': init_dict['prior_V'],
        })
    
    base.update(kwargs)
    return base


def create_config_D5_L1(**kwargs) -> dict:
    """Configuration for D=5, Layer=1."""
    base = {
        'D': 5, 'layer': 1,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': True,  # MLE recommended for higher D
        'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5, 'gamma2_theta': 3.9, 'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'g_y_init': 0.00009, 'theta_y_init': np.ones(5),
    }
    base.update(kwargs)
    return base


def create_config_D5_L2(**kwargs) -> dict:
    """Configuration for D=5, Layer=2."""
    base = {
        'D': 5, 'layer': 2,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': True,
        'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009,
        'theta_y_init': np.ones(5), 'theta_q_init': np.ones(5),
    }
    base.update(kwargs)
    return base


def create_config_D5_L3(**kwargs) -> dict:
    """Configuration for D=5, Layer=3."""
    base = {
        'D': 5, 'layer': 3,
        'n_chains': 3, 'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_all': True,
        'use_tf_gradients': True,
        'eps_hmc': 0.001, 'T_step_hmc': 17,
        'alpha1_tau2': 1.0, 'alpha2_tau2': 1000.0,
        'beta1_g': 0.01, 'beta2_g': 0.005, 'l_g': 1.0, 'u_g': 2.0,
        'gamma1_theta': 1.5,
        'gamma2_theta_y': 3.9, 'gamma2_theta_q': 3.9/3, 'gamma2_theta_r': 3.9/6,
        'l_theta': 1.0, 'u_theta': 2.0,
        'prior_M': None, 'prior_V': None,
        'tau2_y_init': 0.005, 'tau2_q_init': 0.005, 'tau2_r_init': 0.005, 'g_y_init': 0.00009, 'g_q_init': 0.00009, 'g_r_init': 0.00009,
        'theta_y_init': np.ones(5), 'theta_q_init': np.ones(5), 'theta_r_init': np.ones(5),
    }
    base.update(kwargs)
    return base


# =============================================================================
# CONFIGURATION FUNCTIONS FOR LAYER 1 VARIANTS
# =============================================================================

def create_config_L1_W_Known(W_fixed: np.ndarray, **kwargs) -> dict:
    """
    Configuration for Layer 1 with known/fixed W.
    
    Args:
        W_fixed: Fixed projection matrix (p, D) - must be provided
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler1Layer_W_Known
    """
    p, D = W_fixed.shape
    
    base = {
        'variant': 'W_Known',
        'W_fixed': W_fixed,
        'D': D,
        'layer': 1,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'kernel_type': 'isotropic_squared_exponential' if D == 1 else 'separable_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2': 3.9,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L1_No_W(**kwargs) -> dict:
    """
    Configuration for Layer 1 without W (using X directly).
    
    Args:
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler1Layer_No_W
    """
    base = {
        'variant': 'No_W',
        'layer': 1,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'kernel_type': 'separable_squared_exponential',  # Default for multi-dimensional X
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2': 3.9,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L1_No_W_Selective(D: int, column_indices: Optional[np.ndarray] = None, **kwargs) -> dict:
    """
    Configuration for Layer 1 without W, using selected columns of X.
    
    Args:
        D: Number of columns to use from X (must be <= p)
        column_indices: Optional array of column indices to use. 
                       If None, uses first D columns. Shape: (D,)
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler1Layer_No_W_Selective
    """
    base = {
        'variant': 'No_W_Selective',
        'D': D,
        'column_indices': column_indices,  # None means use first D columns
        'layer': 1,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g': False, 'use_mle_theta': False,
        'kernel_type': 'separable_squared_exponential' if D > 1 else 'isotropic_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2': 3.9,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


# =============================================================================
# CONFIGURATION FUNCTIONS FOR LAYER 2 VARIANTS
# =============================================================================

def create_config_L2_W_Known(W_fixed: np.ndarray, **kwargs) -> dict:
    """
    Configuration for Layer 2 with known/fixed W.
    
    Args:
        W_fixed: Fixed projection matrix (p, D) - must be provided
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler2Layer_W_Known
    """
    p, D = W_fixed.shape
    
    base = {
        'variant': 'W_Known',
        'W_fixed': W_fixed,
        'D': D,
        'layer': 2,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'isotropic_squared_exponential' if D == 1 else 'separable_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L2_No_W(**kwargs) -> dict:
    """
    Configuration for Layer 2 without W (using X directly).
    
    Args:
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler2Layer_No_W
    """
    base = {
        'variant': 'No_W',
        'layer': 2,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'separable_squared_exponential',  # Default for multi-dimensional X
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L2_No_W_Selective(D: int, column_indices: Optional[np.ndarray] = None, **kwargs) -> dict:
    """
    Configuration for Layer 2 without W, using selected columns of X.
    
    Args:
        D: Number of columns to use from X (must be <= p)
        column_indices: Optional array of column indices to use. 
                       If None, uses first D columns. Shape: (D,)
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler2Layer_No_W_Selective
    """
    base = {
        'variant': 'No_W_Selective',
        'D': D,
        'column_indices': column_indices,  # None means use first D columns
        'layer': 2,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'separable_squared_exponential' if D > 1 else 'isotropic_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


# =============================================================================
# CONFIGURATION FUNCTIONS FOR LAYER 3 VARIANTS
# =============================================================================

def create_config_L3_W_Known(W_fixed: np.ndarray, **kwargs) -> dict:
    """
    Configuration for Layer 3 with known/fixed W.
    
    Args:
        W_fixed: Fixed projection matrix (p, D) - must be provided
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler3Layer_W_Known
    """
    p, D = W_fixed.shape
    
    base = {
        'variant': 'W_Known',
        'W_fixed': W_fixed,
        'D': D,
        'layer': 3,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'isotropic_squared_exponential' if D == 1 else 'separable_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3, 'gamma2_r': 3.9/6,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L3_No_W(**kwargs) -> dict:
    """
    Configuration for Layer 3 without W (using X directly).
    
    Args:
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler3Layer_No_W
    """
    base = {
        'variant': 'No_W',
        'layer': 3,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'separable_squared_exponential',  # Default for multi-dimensional X
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3, 'gamma2_r': 3.9/6,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


def create_config_L3_No_W_Selective(D: int, column_indices: Optional[np.ndarray] = None, **kwargs) -> dict:
    """
    Configuration for Layer 3 without W, using selected columns of X.
    
    Args:
        D: Number of columns to use from X (must be <= p)
        column_indices: Optional array of column indices to use. 
                       If None, uses first D columns. Shape: (D,)
        **kwargs: Additional configuration overrides.
        
    Returns:
        Configuration dictionary for GibbsSampler3Layer_No_W_Selective
    """
    base = {
        'variant': 'No_W_Selective',
        'D': D,
        'column_indices': column_indices,  # None means use first D columns
        'layer': 3,
        'n_iterations': 2000, 'burn_in': 500, 'thin': 2,
        'use_mle_tau2': False, 'use_mle_g_y': False, 'use_mle_theta_y': False,
        'kernel_type': 'separable_squared_exponential' if D > 1 else 'isotropic_squared_exponential',
        'alpha1': 1.0, 'alpha2': 1000.0,
        'beta1': 0.01, 'beta2': 0.005,
        'gamma1': 1.5, 'gamma2_y': 3.9, 'gamma2_q': 3.9/3, 'gamma2_r': 3.9/6,
        'l': 1.0, 'u': 2.0,
    }
    
    base.update(kwargs)
    return base


# Quick access dictionary
CONFIG_FUNCTIONS = {
    (1, 1): create_config_D1_L1,
    (1, 2): create_config_D1_L2,
    (1, 3): create_config_D1_L3,
    (2, 1): create_config_D2_L1,
    (2, 2): create_config_D2_L2,
    (2, 3): create_config_D2_L3,
    (3, 1): create_config_D3_L1,
    (3, 2): create_config_D3_L2,
    (3, 3): create_config_D3_L3,
    (5, 1): create_config_D5_L1,
    (5, 2): create_config_D5_L2,
    (5, 3): create_config_D5_L3,
}


def get_config_for(D: int, layer: int, **overrides) -> dict:
    """
    Get configuration for specific D and layer combination.
    
    Args:
        D: Reduced dimension (1, 2, 3, 5)
        layer: Layer architecture (1, 2, 3)
        **overrides: Any parameters to override
        
    Returns:
        Configuration dictionary
        
    Example:
        >>> config = get_config_for(D=2, layer=1, use_mle_all=True, n_iterations=5000)
        >>> results = run_multichain_analysis(Y_train, X_train, Y_test, X_test, **config)
    """
    if (D, layer) in CONFIG_FUNCTIONS:
        return CONFIG_FUNCTIONS[(D, layer)](**overrides)
    else:
        # Fallback: use generic config
        print(f"Warning: No preset for D={D}, layer={layer}. Using generic config.")
        return get_default_config(D, layer, n_train=100, p=10)


def run_multichain_analysis(
    # ========================================================================
    # DATA
    # ========================================================================
    Y_train: np.ndarray,
    X_train: np.ndarray,
    Y_test: np.ndarray,
    X_test: np.ndarray,
    
    # ========================================================================
    # MODEL SPECIFICATION
    # ========================================================================
    D: int = 1,
    layer: int = 1,
    variant: Optional[str] = None,  # W variants for layers 1/2/3: 'W_Known', 'No_W', 'No_W_Selective'
    W_fixed: Optional[np.ndarray] = None,  # For W_Known variant
    column_indices: Optional[np.ndarray] = None,  # For No_W_Selective variant
    
    # ========================================================================
    # MCMC SETTINGS
    # ========================================================================
    n_chains: int = 3,
    n_iterations: int = 2000,
    burn_in: int = 500,
    thin: int = 1,
    
    # ========================================================================
    # ESTIMATION METHOD OPTIONS
    # ========================================================================
    use_mle_tau2: bool = False,
    use_mle_g: bool = False,
    use_mle_theta: bool = False,
    use_mle_g_y: bool = False,      # For Layer 2: MLE for g_y (Y layer)
    use_mle_theta_y: bool = False,   # For Layer 2: MLE for theta_y (Y layer)
    use_mle_all: bool = False,
    use_tf_gradients: bool = False,
    
    # ========================================================================
    # KERNEL SELECTION (for D=1, Layer 1 and 2)
    # ========================================================================
    kernel_type: str = 'isotropic_squared_exponential',  # Options: 'isotropic_squared_exponential', 'separable_squared_exponential', 'isotropic_matern32', 'separable_matern32'
    
    # ========================================================================
    # HMC PARAMETERS (for W sampling on Stiefel manifold)
    # ========================================================================
    eps_hmc: float = 0.09,
    T_step_hmc: int = 15,
    M_hmc: int = 1,
    
    # ========================================================================
    # PRIOR HYPERPARAMETERS - TAU2 (observation noise)
    # ========================================================================
    alpha1_tau2: float = settings.TAU2_ALPHA1,      # InvGamma shape
    alpha2_tau2: float = settings.TAU2_ALPHA2,   # InvGamma scale
    
    # ========================================================================
    # PRIOR HYPERPARAMETERS - G (nugget)
    # ========================================================================
    beta1_g: float = settings.GAMMA_SHAPE,         # Gamma shape
    beta2_g: float = settings.GAMMA_RATE_G_AND_THETA_Y,        # Gamma rate
    l_g: float = 1.0,              # MH proposal lower multiplier
    u_g: float = 2.0,              # MH proposal upper multiplier
    
    # ========================================================================
    # PRIOR HYPERPARAMETERS - THETA (lengthscale)
    # For multi-layer: specify per-layer rates (gamma2_theta_y, gamma2_theta_q, gamma2_theta_r)
    # Standard hierarchical values: b_y=3.9, b_q=3.9/3, b_r=3.9/6
    # ========================================================================
    gamma1_theta: float = 1.5,     # Gamma shape (3/2)
    gamma2_theta: float = 3.9,     # Gamma rate (1-layer or theta_y for multi-layer)
    gamma2_theta_y: float = 3.9,   # Gamma rate for outer layer (Y)
    gamma2_theta_q: float = 3.9/3, # Gamma rate for middle layer (Q)
    gamma2_theta_r: float = 3.9/6, # Gamma rate for inner layer (R)
    l_theta: float = 1.0,          # MH proposal lower multiplier
    u_theta: float = 2.0,          # MH proposal upper multiplier
    
    # ========================================================================
    # PRIOR HYPERPARAMETERS - LAMBDA (Matrix Langevin concentration)
    # ========================================================================
    
    # ========================================================================
    # PRIOR PARAMETERS - M and V (Matrix Langevin)
    # ========================================================================
    prior_M: Optional[np.ndarray] = None,  # Prior for M (default: zeros(p, D))
    prior_V: Optional[np.ndarray] = None,  # Prior for V (default: zeros(D, D))
    mv_sampler: str = 'python',            # M/V sampler backend: 'python' or 'rstiefel'
    rstiefel_rscol: Optional[int] = None,  # Optional rstiefel simultaneous column update count
    
    # ========================================================================
    # INITIALIZATION VALUES (optional - will use defaults if None)
    # ========================================================================
    W_init: Optional[np.ndarray] = None,
    M_init: Optional[np.ndarray] = None,
    V_init: Optional[np.ndarray] = None,
    Lambda_init: Optional[np.ndarray] = None,
    tau2_init: Optional[float] = None,  # Backward-compatible alias for tau2_y_init
    g_init: Optional[float] = None,     # Backward-compatible alias for g_y_init
    theta_init: Optional[Union[float, np.ndarray]] = None,  # Alias for theta_y_init
    tau2_y_init: float = 0.005,
    tau2_q_init: Optional[Union[float, np.ndarray]] = 0.005,
    tau2_r_init: Optional[Union[float, np.ndarray]] = 0.005,
    
    # For multi-layer models
    g_y_init: float = 0.00009,
    g_q_init: float = 0.00009,
    g_r_init: float = 0.00009,
    theta_y_init: Optional[Union[float, np.ndarray]] = 1.0,
    theta_q_init: Optional[Union[float, np.ndarray]] = 1.0,
    theta_r_init: Optional[Union[float, np.ndarray]] = 1.0,
    
    # ========================================================================
    # LATENT VARIABLE SAMPLING PARAMETERS
    # ========================================================================
    Q_init: Optional[np.ndarray] = None,  # Initial Q for 2/3-layer
    R_init: Optional[np.ndarray] = None,  # Initial R for 3-layer
    
    # ========================================================================
    # OUTPUT OPTIONS
    # ========================================================================
    output_dir: str = './diagnostics',
    save_samples: bool = True,
    save_plots: bool = True,
    verbose: bool = True,
    
    # ========================================================================
    # OPTIONAL CODA/R DIAGNOSTICS (W + OTHER PARAMETERS)
    # ========================================================================
    compute_parameter_diagnostics: bool = True,
    diagnostics_burn: Optional[int] = None,
    diagnostics_ci: float = 0.95,
    diagnostics_use_projection_for_W: bool = False,
    diagnostics_r_home: Optional[str] = None,
    diagnostics_parameters: Optional[List[str]] = None,
    sample_predictive_responses: bool = False,
    predictive_seed: int = 42,
    lambda_sampler: str = "slice_laplace",
    sampler_options: Optional[Dict] = None,
    marginal_predictive: bool = False,
    marginal_predictive_pool_chains: bool = False,
    marginal_predictive_dpi: int = 600,
    marginal_predictive_save_plots: Optional[bool] = None,
    standardize_x: bool = False,
    standardize_y: bool = False,
    save_metric_plots: Optional[bool] = None,
):
    """Sample model parameters; the runners create reports from retained states."""
    
    if lambda_sampler not in LAMBDA_SAMPLERS:
        raise ValueError(f"lambda_sampler must be one of {LAMBDA_SAMPLERS}.")

    if verbose:
        print("="*70)
        print("MULTI-CHAIN GIBBS SAMPLER FOR BAYESIAN DIMENSIONALITY REDUCTION")
        print("="*70)
        print(f"\n{'MODEL CONFIGURATION':-^70}")
        print(f"  Reduced dimension (D): {D}")
        print(f"  Layer architecture: {layer}-layer")
        if layer == 1:
            print(f"    Structure: X → Z → Y")
            print(f"    Parameters: tau2_y, g_y, theta_D_y, W, M, V, Lambda")
        elif layer == 2:
            print(f"    Structure: X → Z → Q → Y")
            print(f"    Parameters: tau2_y, g_y, g_q, theta_y, theta_q, Q, W, M, V, Lambda")
        else:
            print(f"    Structure: X → Z → R → Q → Y")
            print(f"    Parameters: tau2_y, g_y, g_q, g_r, theta_y, theta_q, theta_r, R, Q, W, M, V, Lambda")
        
        print(f"\n{'MCMC CONFIGURATION':-^70}")
        print(f"  Number of chains: {n_chains}")
        print(f"  Iterations per chain: {n_iterations}")
        print(f"  Burn-in: {burn_in}")
        print(f"  Thinning: {thin}")
        print(f"  Saved samples per chain: {(n_iterations // thin) - burn_in}")
        
        print(f"\n{'ESTIMATION METHOD':-^70}")
        if use_mle_all:
            print(f"  Hyperparameters: MLE (all) - FAST")
        else:
            print(f"  tau2: {'MLE' if use_mle_tau2 else 'MCMC'}")
            print(f"  g: {'MLE' if use_mle_g else 'MCMC'}")
            print(f"  theta: {'MLE' if use_mle_theta else 'MCMC'}")
        print(f"  W gradients: {'TensorFlow' if use_tf_gradients else 'NumPy analytical'}")
        print(f"  M/V sampler: {mv_sampler}" + (f" (rstiefel rscol={rstiefel_rscol})" if rstiefel_rscol else ""))
        print(f"  Lambda sampler: {lambda_sampler if variant is None else 'not applicable'}")
        
        print(f"\n{'HMC PARAMETERS':-^70}")
        print(f"  Step size (eps): {eps_hmc}")
        print(f"  Leapfrog steps (T_step): {T_step_hmc}")
        print(f"  Samples per iteration (M): {M_hmc}")
        
        print(f"\n{'PRIOR HYPERPARAMETERS':-^70}")
        print(f"  tau2 ~ InvGamma({alpha1_tau2}, {alpha2_tau2})")
        print(f"  g ~ Gamma({beta1_g}, {beta2_g}) with MH bounds [{l_g}, {u_g}]")
        print(f"  theta ~ Gamma({gamma1_theta}, {gamma2_theta:.4f}) with MH bounds [{l_theta}, {u_theta}]")
        lambda_prior = dict(sampler_options or {})
        print(f"  Lambda prior: Gamma(shape={lambda_prior.get('lambda_b1', settings.LAMBDA_GAMMA_SHAPE)}, "
              f"rate={lambda_prior.get('lambda_b2', settings.LAMBDA_GAMMA_RATE)})")
        if lambda_sampler == "slice_laplace":
            print("  Lambda support: lambda_1 > ... > lambda_D > 0; Laplace normalizer")
        
        print("="*70)

    # Fit only on training observations; test responses remain in original units.
    standardization=DataStandardization.fit(
        X_train,Y_train,standardize_x=standardize_x,standardize_y=standardize_y)
    original_X_test=np.asarray(X_test).copy()
    if standardize_x:
        X_train=standardization.transform_x(X_train)
        X_test=standardization.transform_x(X_test)
    if standardize_y:
        Y_train=standardization.transform_y(Y_train)

    # Backward-compatible alias resolution for initialization parameters
    effective_tau2_y_init = tau2_y_init if tau2_init is None else float(tau2_init)
    effective_tau2_q_init = effective_tau2_y_init if tau2_q_init is None else tau2_q_init
    effective_tau2_r_init = effective_tau2_q_init if tau2_r_init is None else tau2_r_init
    effective_g_y_init = g_y_init if g_init is None else float(g_init)
    effective_theta_y_init = theta_y_init if theta_init is None else theta_init
    
    full_sampler_options = {
        "eps_hmc": eps_hmc, "T_step_hmc": T_step_hmc, "M_hmc": M_hmc,
        "alpha1_tau2": alpha1_tau2, "alpha2_tau2": alpha2_tau2,
        "beta1_g": beta1_g, "beta2_g": beta2_g,
        "gamma1_theta": gamma1_theta, "gamma2_theta": gamma2_theta,
        "gamma2_theta_y": gamma2_theta_y, "gamma2_theta_q": gamma2_theta_q,
        "gamma2_theta_r": gamma2_theta_r, "l_g": l_g, "u_g": u_g,
        **dict(sampler_options or {}),
    }

    # Select and configure sampler
    # Check if using Layer 1 variants
    if variant is not None and layer == 1:
        # Use Layer 1 variants multi-chain sampler
        multichain = MultiChainSampler_L1_Variants(
            variant=variant,
            n_chains=n_chains,
            n_iterations=n_iterations,
            burn_in=burn_in,
            thin=thin,
            use_mle_tau2=use_mle_tau2,
            use_mle_g=use_mle_g,
            use_mle_theta=use_mle_theta,
            kernel_type=kernel_type,
            W_fixed=W_fixed,
            D=D if variant == 'No_W_Selective' else None,
            column_indices=column_indices,
            alpha1=alpha1_tau2,
            alpha2=alpha2_tau2,
            beta1=beta1_g,
            beta2=beta2_g,
            gamma1=gamma1_theta,
            gamma2=gamma2_theta,
            l=l_g,
            u=u_g,
            tau2_init=effective_tau2_y_init,
            g_init=effective_g_y_init,
            theta_init=effective_theta_y_init
        )
    # Check if using Layer 2 variants
    elif variant is not None and layer == 2:
        # Use Layer 2 variants multi-chain sampler
        multichain = MultiChainSampler_L2_Variants(
            variant=variant,
            n_chains=n_chains,
            n_iterations=n_iterations,
            burn_in=burn_in,
            thin=thin,
            use_mle_tau2=use_mle_tau2,
            use_mle_g_y=use_mle_g_y,
            use_mle_theta_y=use_mle_theta_y,
            kernel_type=kernel_type,
            W_fixed=W_fixed,
            D=D if variant == 'No_W_Selective' else None,
            column_indices=column_indices,
            alpha1=alpha1_tau2,
            alpha2=alpha2_tau2,
            beta1=beta1_g,
            beta2=beta2_g,
            gamma1=gamma1_theta,
            gamma2_y=gamma2_theta_y,
            gamma2_q=gamma2_theta_q,
            l=l_g,
            u=u_g,
            tau2_y_init=effective_tau2_y_init,
            tau2_q_init=effective_tau2_q_init,
            g_y_init=effective_g_y_init,
            g_q_init=g_q_init,
            theta_y_init=effective_theta_y_init,
            theta_q_init=theta_q_init,
            Q_init=Q_init
        )
    # Check if using Layer 3 variants
    elif variant is not None and layer == 3:
        # Use Layer 3 variants multi-chain sampler
        multichain = MultiChainSampler_L3_Variants(
            variant=variant,
            n_chains=n_chains,
            n_iterations=n_iterations,
            burn_in=burn_in,
            thin=thin,
            use_mle_tau2=use_mle_tau2,
            use_mle_g_y=use_mle_g_y,
            use_mle_theta_y=use_mle_theta_y,
            kernel_type=kernel_type,
            W_fixed=W_fixed,
            D=D if variant == 'No_W_Selective' else None,
            column_indices=column_indices,
            alpha1=alpha1_tau2,
            alpha2=alpha2_tau2,
            beta1=beta1_g,
            beta2=beta2_g,
            gamma1=gamma1_theta,
            gamma2_y=gamma2_theta_y,
            gamma2_q=gamma2_theta_q,
            gamma2_r=gamma2_theta_r,
            l=l_g,
            u=u_g,
            tau2_y_init=effective_tau2_y_init,
            tau2_q_init=effective_tau2_q_init,
            tau2_r_init=effective_tau2_r_init,
            g_y_init=effective_g_y_init,
            g_q_init=g_q_init,
            g_r_init=g_r_init,
            theta_y_init=effective_theta_y_init,
            theta_q_init=theta_q_init,
            theta_r_init=theta_r_init,
            Q_init=Q_init, R_init=R_init
        )
    elif D == 1:
        multichain = MultiChainSampler_D1(
            n_chains=n_chains,
            layer=layer,
            n_iterations=n_iterations,
            burn_in=burn_in,
            thin=thin,
            use_mle_tau2=use_mle_tau2,
            use_mle_g=use_mle_g,
            use_mle_theta=use_mle_theta,
            use_mle_g_y=use_mle_g_y,
            use_mle_theta_y=use_mle_theta_y,
            use_mle_all=use_mle_all,
            use_tf_gradients=use_tf_gradients,
            kernel_type=kernel_type,
            prior_M=prior_M,
            prior_V=prior_V,
            W_init=W_init,
            M_init=M_init,
            V_init=V_init,
            Lambda_init=Lambda_init,
            tau2_y_init=effective_tau2_y_init,
            tau2_q_init=effective_tau2_q_init,
            tau2_r_init=effective_tau2_r_init,
            g_y_init=effective_g_y_init,
            g_q_init=g_q_init,
            g_r_init=g_r_init,
            theta_y_init=effective_theta_y_init,
            theta_q_init=theta_q_init,
            theta_r_init=theta_r_init,
            Q_init=Q_init,
            R_init=R_init,
            tau2_init=tau2_init,
            g_init=g_init,
            theta_init=theta_init,
            mv_sampler=mv_sampler,
            rstiefel_rscol=rstiefel_rscol,
            lambda_sampler=lambda_sampler,
            sampler_options=full_sampler_options,
        )
    else:  # D > 1
        multichain = MultiChainSampler_Dgeneral(
            D=D,
            n_chains=n_chains,
            layer=layer,
            n_iterations=n_iterations,
            burn_in=burn_in,
            thin=thin,
            use_mle_tau2=use_mle_tau2,
            use_mle_g=use_mle_g,
            use_mle_theta=use_mle_theta,
            use_mle_g_y=use_mle_g_y,
            use_mle_theta_y=use_mle_theta_y,
            use_mle_all=use_mle_all,
            use_tf_gradients=use_tf_gradients,
            kernel_type=kernel_type,
            prior_M=prior_M,
            prior_V=prior_V,
            W_init=W_init,
            M_init=M_init,
            V_init=V_init,
            Lambda_init=Lambda_init,
            tau2_y_init=effective_tau2_y_init,
            tau2_q_init=effective_tau2_q_init,
            tau2_r_init=effective_tau2_r_init,
            g_y_init=effective_g_y_init,
            g_q_init=g_q_init,
            g_r_init=g_r_init,
            theta_y_init=effective_theta_y_init,
            theta_q_init=theta_q_init,
            theta_r_init=theta_r_init,
            Q_init=Q_init,
            R_init=R_init,
            tau2_init=tau2_init,
            g_init=g_init,
            theta_init=theta_init,
            mv_sampler=mv_sampler,
            rstiefel_rscol=rstiefel_rscol,
            lambda_sampler=lambda_sampler,
            sampler_options=full_sampler_options,
        )
    
    # The common reporting pipeline handles predictions/diagnostics once.
    multichain.sampling_only = True
    multichain.input_dimension = X_train.shape[1]
    multichain.checkpoint_dir = Path(output_dir) if save_samples else None
    # Run chains
    multichain.response_mean=standardization.y_mean
    multichain.response_scale=standardization.y_scale
    results = multichain.run_chains(Y_train, X_train, Y_test, X_test, verbose=verbose)
    results['data_standardization']=standardization.as_dict()
    results['prediction_test_data']={
        'y_test':np.asarray(Y_test).reshape(-1).copy(),'X_test':original_X_test,
    }
    results['lambda_sampler'] = lambda_sampler if variant is None else 'not_applicable'
    results['crps_convention'] = 'positive_crps_lower_is_better'
    results['postprocessing_complete'] = False
    results['sampling_complete'] = True
    return results



# =============================================================================
# EXAMPLE USAGE
# =============================================================================

