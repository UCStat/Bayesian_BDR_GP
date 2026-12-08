"""Evaluate fixed input mappings with the full model's metric definitions."""

import importlib

import numpy as np


def compute_fixed_w_metrics(samples, X_train, Y_train, X_test, Y_test, W_fixed,
                            layer, kernel_type, quantiles=(0.025, 0.975),
                            response_mean=0., response_scale=1.):
    """Hold W fixed and reuse the full model pipeline for the selected D/layer.

    This includes all latent predictive mappings, conditional covariances,
    Gaussian moment aggregation, and per-draw metrics. BIC keeps the full
    model's log-likelihood-minus-penalty convention, with the p*D W entries
    excluded from the penalty. Variant output aliases preserve callers' API.
    """
    W = np.asarray(W_fixed, dtype=float)
    if W.ndim != 2 or W.shape[0] != X_train.shape[1] or not W.shape[1] or not np.isfinite(W).all():
        raise ValueError("W_Known requires a finite W_fixed matrix with shape (p, D).")
    tau2_samples = samples['tau2_y'] if 'tau2_y' in samples else samples['tau2']
    n_draws = len(tau2_samples)
    if not n_draws:
        raise ValueError("W_Known metrics require at least one retained posterior draw.")
    p, D = W.shape
    full_samples = dict(samples)
    # A read-only broadcast avoids allocating a separate W matrix per draw.
    full_samples['W'] = np.broadcast_to(W, (n_draws, p, D))
    module = importlib.import_module(
        'multichain_sampler_D1' if D == 1 else 'multichain_sampler_Dgeneral')
    metrics = module.Bayesian_Metrics_with_quantiles(
        full_samples, X_train, Y_train, X_test, Y_test, layer=layer,
        kernel_type=kernel_type, quantiles=quantiles,
        response_mean=response_mean, response_scale=response_scale)

    # Remove only the estimated-W contribution from the full-model penalty.
    bic_samples = metrics['BIC_samples'] + 0.5 * p * D * np.log(len(Y_train))
    metrics.update(BIC_samples=bic_samples, bic_samples=bic_samples,
                   bic=float(np.mean(bic_samples)))
    for variant_key, full_key in (
        ('RMSPE', 'rmspe'), ('NSME', 'nsme'), ('CRPS', 'crps'),
        ('Score', 'score'), ('BIC', 'bic'), ('MLPPD', 'mlppd'),
        ('CP', 'cp'), ('ALCI', 'alci'),
    ):
        metrics[variant_key] = metrics[full_key]
        metrics[variant_key + '_samples'] = metrics[full_key + '_samples']
    metrics.update(
        pred_mean=metrics['y_pred_mean'], pred_var=metrics['y_pred_var'],
        pred_quantiles=metrics['y_pred_quantiles'],
        pred_means_all=metrics['y_pred_samples'].T,
        pred_vars_all=metrics['y_pred_var_samples'].T)
    return metrics


def compute_selected_input_metrics(samples, X_train, Y_train, X_test, Y_test,
                                   column_indices, layer, kernel_type,
                                   quantiles=(0.025, 0.975),
                                   response_mean=0., response_scale=1.):
    """Use the fitted selected columns, preserving their order, with no W fit.

    Gibbs output records the actual selection even when the runner's option
    was None. Legacy deep-model samples can recover the default first D
    columns from Q; legacy one-layer calls without selection metadata retain
    their all-input default.
    """
    columns = samples.get('column_indices') if column_indices is None else column_indices
    latent_D = None
    if layer > 1:
        Q = np.asarray(samples['Q'])
        latent_D = Q.shape[2] if Q.ndim == 3 else 1
    if columns is None:
        selected = samples.get('X_selected')
        if latent_D is not None:
            D = latent_D
        elif selected is not None:
            D = np.asarray(selected).shape[1]
        else:
            D = X_train.shape[1]
        columns = np.arange(D)
    columns = np.asarray(columns)
    if (columns.ndim != 1 or not columns.size or
            not np.issubdtype(columns.dtype, np.integer) or
            np.any(columns < 0) or np.any(columns >= X_train.shape[1])):
        raise ValueError("No_W_Selective column_indices must be a nonempty vector of valid integer input columns.")
    if latent_D is not None and columns.size != latent_D:
        raise ValueError("No_W_Selective must select one input column per latent dimension.")
    # Identity is only an input mapping for the shared evaluation routine.
    # No W parameters are estimated or counted in this variant.
    return compute_fixed_w_metrics(
        samples, X_train[:, columns], Y_train, X_test[:, columns], Y_test,
        np.eye(columns.size), layer, kernel_type, quantiles,
        response_mean, response_scale)
