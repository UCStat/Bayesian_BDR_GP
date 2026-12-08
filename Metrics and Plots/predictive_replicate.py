"""One loss/score per posterior draw; pooled empirical CP and interval width."""
import numpy as np
from scipy.special import ndtr


DRAW_METRICS = ('RMSPE', 'NSME', 'CRPS', 'MLPPD', 'BIC', 'Score', 'JointLPD')




def evaluate_components(components, actual, bic, *, interval_probability=.95):
    actual = np.asarray(actual, float).reshape(-1)
    means, variances = np.asarray(components.means, float), np.asarray(components.variances, float)
    responses = np.asarray(components.response_samples, float)
    joint = np.asarray(components.joint_log_densities, float)
    bic = np.asarray(bic, float)
    if (means.ndim != 2 or not all(means.shape) or variances.shape != means.shape
            or responses.shape != means.shape or actual.shape != (means.shape[1],)
            or joint.shape != (len(means),) or bic.shape != (len(means),)
            or len(components.posterior_indices) != len(means)):
        raise ValueError('Each retained state requires one response vector, conditional moments, and BIC value.')
    if (not all(np.isfinite(value).all() for value in (actual, means, variances, responses, joint, bic))
            or np.any(variances <= 0) or not 0 < interval_probability < 1):
        raise ValueError('Predictive arrays must be finite with positive variance and a valid interval level.')
    sst = float(((actual - actual.mean()) ** 2).sum())
    if sst <= 0:
        raise ValueError('NSME is undefined for constant test responses.')
    # RMSPE/NSME use the predictive RESPONSE drawn at each state.
    sse = ((responses - actual) ** 2).sum(axis=1)
    # Distribution scores use the ORIGINAL conditional Normal, not a Normal
    # recentered on the sampled response or a density fitted to one response.
    sigma = np.sqrt(variances)
    z = (actual - means) / sigma
    phi = np.exp(-.5 * z ** 2) / np.sqrt(2 * np.pi)
    crps = sigma * (z * (2 * ndtr(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    if np.any(crps < -1e-12 * sigma):
        raise FloatingPointError('Negative Gaussian CRPS beyond roundoff.')
    crps = np.maximum(crps, 0)
    mlppd = -.5 * (np.log(2 * np.pi * variances) + z ** 2).mean(axis=1)
    samples = {'RMSPE': np.sqrt(sse / len(actual)), 'NSME': 1 - sse / sst,
               'CRPS': crps.mean(axis=1), 'MLPPD': mlppd, 'BIC': bic,
               'Score': 2 * joint + len(actual) * np.log(2 * np.pi),
               'JointLPD': joint, 'SSE': sse, 'SST': np.full(len(means), sst)}
    if not all(np.isfinite(value).all() for value in samples.values()):
        raise FloatingPointError('Nonfinite draw-level metrics; no draws were silently filtered.')
    alpha = (1 - interval_probability) / 2
    # Empirical quantiles of the S sampled responses at EACH test observation.
    # NumPy's default linear interpolation is recorded in the report metadata.
    lower, median, upper = np.quantile(responses, (alpha, .5, 1 - alpha), axis=0)
    covered = (lower <= actual) & (actual <= upper)
    lengths = upper - lower
    metrics = {name: float(np.median(samples[name])) for name in DRAW_METRICS}
    metrics.update(CP=float(covered.mean()), ALCI=float(lengths.mean()))
    points = {'actual': actual, 'pooled_median': median, 'lower': lower, 'upper': upper,
              'interval_length': lengths, 'covered': covered}
    summaries = {}
    for name in DRAW_METRICS:
        values = samples[name]
        q = np.quantile(values, (.025, .25, .75, .975))
        summaries[name] = {'count': len(values), 'mean': float(values.mean()),
                           'median': float(np.median(values)),
                           'sd': float(values.std(ddof=1)) if len(values) > 1 else 0.,
                           'q025': float(q[0]), 'q25': float(q[1]),
                           'q75': float(q[2]), 'q975': float(q[3])}
    return metrics, samples, points, summaries
