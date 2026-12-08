# Gibbs samplers

Select model depth, fitted dimension, and variant in [bdr_settings.py](../bdr_settings.py).

| `LAYERS` choice | Model hierarchy | Latent states |
| --- | --- | --- |
| `[1]` | `XW -> Y` | None. |
| `[2]` | `XW -> Q -> Y` | Q of shape `(n_train, D)`. |
| `[3]` | `XW -> R -> Q -> Y` | Q and R, each of shape `(n_train, D)`. |

Use `[1, 2, 3]` to run all depths. `POSTERIOR_DIMENSIONS` accepts positive fitted dimensions up to the number of input columns.

| Variant name | Projection/input treatment | Available modes |
| --- | --- | --- |
| `"full"` | Sample W, M, V, and Lambda. | Simulation and application. |
| `"W_Known"` | Fix W at the true simulated matrix; fitted D must equal true D. | Simulation. |
| `"No_W_Selective"` | Use the first D original input columns without learning W. | Simulation and application. |
| `"No_W"` | Use every original input column without learning W. | Simulation and application. |

Set `W_VARIANTS` for simulations or `APPLICATION_VARIANTS` for applications. A list may contain multiple variant names. Per-variant dimensions are optional through `VARIANT_DIMENSIONS` or `APPLICATION_VARIANT_DIMENSIONS`.

Full-model dispatch uses `gibbs_sampler_layers_D1.py` for D=1 and `gibbs_sampler_layers_Dgeneral.py` for D>1. Comparison variants use `gibbs_sampler_layers_L1_variants.py`, `gibbs_sampler_layers_L2_variants.py`, and `gibbs_sampler_layers_L3_variants.py` for the selected depth. For `No_W`, the effective input dimension is the full number of columns p.

To fix the latent variance and nugget in a two-layer model:

```python
LAYERS = [2]
SAMPLE_TAU2_Q = False
TAU2_Q_INIT = 1.0
SAMPLE_G_Q = False
G_Q_INIT = 0.0
```

For three layers, use the corresponding `SAMPLE_TAU2_R`, `TAU2_R_INIT`, `SAMPLE_G_R`, and `G_R_INIT` settings as well. `True` enables an update; `False` keeps the supplied initial value. A zero latent nugget is allowed when its sampling switch is `False`. Q/R states and their lengthscale updates still run; the outer response GP updates its variance, nugget, and lengthscale.

Set starts and priors through the [parameter-sampling guide](<../Parameter Sampler/README.md>). Each completed chain saves retained parameters to `samples/parameters_chainN.pkl` when `SAVE_SAMPLES = True`, and update durations to `time/timing_chainN.pkl`.
