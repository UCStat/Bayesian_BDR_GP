# Parameter updates

Configure updates in [bdr_settings.py](../bdr_settings.py).

| Parameter | Active implementation | User choices |
| --- | --- | --- |
| W, D=1 | `sample_W_HMC_stiefel` in `parameter_sampler_D1.py`, using sphere rotations. | `HMC_STEP_SIZE`, `HMC_STEPS`, `HMC_SAMPLES`, `USE_TF_GRADIENTS`. |
| W, D>1 | `sample_W_HMC_stiefel` in `parameter_sampler_Dgeneral.py`, using Cayley updates and QR. | The same HMC settings. |
| Lambda | `lambda_sampler_backend.py` calls `lambda_slice_sampling.py`. Coordinate-wise slice sampling uses the Laplace normalizer. | Slice width/limits and Gamma shape/rate; no sampler-selection setting is needed. |
| M and V | Matrix-von-Mises-Fisher updates in the dimension-specific sampler files. | `MV_SAMPLER = "rstiefel"` or `"python"`. |
| Q, two layers | `two_layer_q_ess.py`. | Q initialization and latent GP hyperparameters. |
| Q and R, three layers | `three_layer_qr_ess.py`. | Q/R initialization and latent GP hyperparameters. |

Q/R use elliptical slice sampling. The Gibbs runners call the dimension-specific W routines listed above.

### Tuning and backends

| Setting | Accepted value |
| --- | --- |
| `HMC_STEP_SIZE` | Positive step size. |
| `HMC_STEPS` | Positive integer leapfrog-step count. |
| `HMC_SAMPLES` | Positive integer transition count, including rejections; the Gibbs sampler uses the last returned W state. |
| `USE_TF_GRADIENTS` | `False` for NumPy; `True` requests TensorFlow when available. |
| `LAMBDA_SLICE_WIDTH` | Positive initial bracket width. |
| `LAMBDA_SLICE_MAX_STEPS_OUT` | Integer at least 1. |
| `LAMBDA_SLICE_MAX_SHRINK` | Integer at least 1; reaching the cap raises an error. |
| `LAMBDA_GAMMA_SHAPE`, `LAMBDA_GAMMA_RATE` | Positive Gamma prior shape and rate. |
| `RSTIEFEL_RSCOL` | `None` to use R's default, or a positive column-update count for the R Gibbs backend. |

Each HMC transition makes one proposal and applies the Metropolis acceptance rule in log space. Rejected proposals retain the current W and count toward `HMC_SAMPLES`; there is no retry-until-acceptance loop. Nonfinite energy differences are rejected.

The Gibbs timing wrapper records each HMC decision and the Metropolis decisions for g and theta. Parameter summary tables report their acceptance percentages over retained sampling iterations. Direct Gibbs draws and slice/ESS updates have `N/A` in that column.

Lambda starts and samples must satisfy `lambda_1 > ... > lambda_D > 0`. Supply a length-D vector or a diagonal D-by-D matrix.

The R backend calls `rstiefel::rmf.matrix.gibbs`; one-column draws use `rstiefel::rmf.matrix`. Automatic full-model initialization also uses R/rstiefel when subsequent M/V updates use the Python backend. Install R, `rpy2`, and `rstiefel` as described in the [setup guide](../README.md#setup).

### Initial values and priors

Set `TAU2_Y_INIT`, `G_Y_INIT`, `THETA_Y_INIT`, and corresponding Q/R values in `bdr_settings.py`. Variances and lengthscales must be positive. Sampled nuggets must be positive; fixed latent nuggets may be zero when `SAMPLE_G_Q` or `SAMPLE_G_R` is `False`.

`TAU2_ALPHA1`/`TAU2_ALPHA2` supply inverse-Gamma shape/scale. `GAMMA_SHAPE` supplies the nugget/lengthscale Gamma shape. Rates are set by `GAMMA_RATE_G_AND_THETA_Y`, `GAMMA_RATE_THETA_Q`, and `GAMMA_RATE_THETA_R`.

For model-specific starts, edit `INITIAL_VALUES_BY_MODEL[(layer, D)]`. A `None` entry uses the automatic start. Here p is the original input-column count and `n_train` is the training-row count:

| Profile key | Required shape |
| --- | --- |
| `W_init`, `M_init` | `(p, D)`, with orthonormal columns. |
| `V_init` | `(D, D)`, orthogonal. |
| `Lambda_init` | `(D,)` or diagonal `(D, D)`, positive and decreasing. |
| `Q_init` | `(n_train, D)`, for layers 2/3. |
| `R_init` | `(n_train, D)`, for layer 3. |

Automatic matrix starts use an SVD and rstiefel draws. Matching-dimension simulations initialize W from the stored truth; application and mismatched-dimension models use a matrix draw. Automatic Q/R starts are independent standard Normal arrays for each chain.
