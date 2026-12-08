# Simulation data

Choose a generator in [bdr_settings.py](../bdr_settings.py). All supplied simulations have 10 original input columns.

| `DATA_CASES` value | `DATA_DIMENSIONS` value | Response surface | Input design |
| --- | --- | --- | --- |
| `"case1"` | `1` | Quadratic polynomial of `z = X @ W_true`. | Standard Normal inputs. |
| `"case1"` | `2` | Quadratic polynomial of the two projected coordinates. | Standard Normal inputs. |
| `"case2"` | `1` | Piecewise cosine/constant response. | Latin hypercube inputs in `[0, 1]^10`. |
| `"case2"` | `2` | `10*z1*exp(-z1**2-z2**2)` after the `scale_z` transformation. | Latin hypercube inputs in `[0, 1]^10`. |

All four generators add Normal response noise with standard deviation 0.1. The response functions, coefficients, and stored true W matrices are in [Data_generation.py](Data_generation.py).

Example selecting all four case/dimension combinations:

```python
RUN_MODE = "simulation"
DATA_CASES = ["case1", "case2"]
DATA_DIMENSIONS = [1, 2]
SAMPLE_SIZE = 350
TRAIN_FRACTION = 0.8
SEED = 1000
```

`DATA_DIMENSIONS` is the true generator dimension. `POSTERIOR_DIMENSIONS` is the fitted dimension and is selected separately. Each eligible dataset/model combination is run.

Training size is `int(SAMPLE_SIZE * TRAIN_FRACTION)`; the remaining observations form the test set:

| Total observations | Training fraction | Training | Test |
| --- | --- | --- | --- |
| 350 | 0.8 | 280 | 70 |
| 600 | 0.8 | 480 | 120 |
| 300 | 0.8 | 240 | 60 |
| 500 | 0.8 | 400 | 100 |

Run `python3 Run_Example/run_one_case.py --mode simulation` from the project root. Each model result contains `data.pkl` with its training/test arrays. The `W_Known` variant uses the generator's stored W and requires matching true and fitted dimensions.
