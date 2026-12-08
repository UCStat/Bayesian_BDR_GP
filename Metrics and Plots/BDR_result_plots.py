"""Render saved predictions and metric draws without recalculating predictions."""

from pathlib import Path
from run_artifacts import artifact_path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from BDR_plot_style import CHAIN_COLORS, save_figure
from BDR_metrics import positive_crps_results
from sampling_timing import sampling_iteration_seconds


def _write_chain_boxplot(draws, output_dir, metric, *, ylabel=None, chains=None,
                        thin_lines=False, dpi=300):
    """Use the same box, whisker, median, and legend style for every metric."""
    if chains is None:
        chains = list(range(1, len(draws)+1))
    fig=Figure(figsize=(10,7.5))
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    # Timing boxes can be shorter than a standard median line is thick.
    # Keep their colored faces visible without changing quartiles or outliers.
    boxes=ax.boxplot(draws,patch_artist=True,
                     boxprops={'linewidth':.5} if thin_lines else {},
                     medianprops={'color':'white','linewidth':.4 if thin_lines else 2})
    handles=[]
    for chain,box in zip(chains,boxes['boxes']):
        color=CHAIN_COLORS[(chain-1)%len(CHAIN_COLORS)]
        box.set_facecolor(color)
        handles.append(Line2D([0],[0],color=color,linewidth=3,label=f'Chain {chain}'))
    ax.set(xlabel='Chain',ylabel=ylabel or metric.upper())
    ax.set_xticks(np.arange(1,len(chains)+1),list(map(str,chains)))
    ax.legend(handles=handles)
    base=artifact_path(Path(output_dir)/'metrics'/metric/f'{metric}_chains')
    save_figure(fig,base,dpi=dpi)
    fig.clear()
    return str(base)


def write_tc_boxplot(results, output_dir, *, dpi=300):
    """Separate chain boxes of all raw iteration costs, in seconds."""
    seconds=sampling_iteration_seconds(results)
    if not seconds:
        return None
    chains=[timing.get('chain',i+1) for i,timing in enumerate(results['chains_timing'])]
    return _write_chain_boxplot(seconds,output_dir,'tc',ylabel='TC(sec)',
                               chains=chains,thin_lines=True,dpi=dpi)


def write_result_plots(results, output_dir, *, y_test=None, dpi=300,
                       legacy_prediction=None, include_metrics=True):
    from BDR_plot import plot_actual_vs_predicted, plot_marginal_actual_vs_predicted
    results = positive_crps_results(results)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = results.get('chains_metrics', [])
    if y_test is None:
        y_test = results.get('prediction_test_data', {}).get('y_test')
    files = []
    if y_test is not None:
        for i, values in enumerate(metrics, 1):
            mean = values.get('y_pred_mean', values.get('pred_mean'))
            bounds = values.get('y_pred_quantiles', values.get('pred_quantiles'))
            if mean is None or bounds is None:
                continue
            base = artifact_path(output/'predictions'/f'chain_{i}_actual_vs_predicted')
            plot_actual_vs_predicted(y_test, mean, bounds, chain_id=i, save_path=base)
            files.append(str(base))
            if i == 1 and legacy_prediction:
                plot_actual_vs_predicted(y_test, mean, bounds, chain_id=i,
                                         save_path=output/legacy_prediction)
    marginal = list(results.get('chains_marginal_predictive', []))
    if results.get('pooled_marginal_predictive'):
        marginal.append(results['pooled_marginal_predictive'])
    for prediction in marginal:
        chain = prediction['chain']
        base = artifact_path(output/'marginal_predictive'/f'chain_{chain}_actual_vs_predicted')
        plot_marginal_actual_vs_predicted(
            prediction['y_true'], prediction['y_pred_quantiles'], save_stem=base,
            dpi=max(dpi, 600), chain_id=None if chain == 'pooled' else int(chain))
        files.append(str(base))
    if include_metrics:
        files.extend(write_metric_boxplots(results, output, dpi=dpi))
    return files


def write_metric_boxplots(results, output_dir, *, dpi=300):
    """Save metric-only figures without invoking parameter or prediction plots."""
    from BDR_plot import plot_metrics_boxplot

    results = positive_crps_results(results)
    output = Path(output_dir)
    metrics = results.get('chains_metrics', [])
    files = []
    tc_iterations=sampling_iteration_seconds(results)
    tc_seconds=np.concatenate(tc_iterations) if tc_iterations else None
    if metrics:
        plot_metrics_boxplot(metrics, save_path=output/'metrics_boxplot.pdf',tc_seconds=tc_seconds)
    tc_plot=write_tc_boxplot(results,output,dpi=dpi)
    if tc_plot:
        files.append(tc_plot)
    # Each box is a single chain's saved per-draw metric, not pooled chain means.
    for metric in ('rmspe', 'nsme', 'crps', 'score', 'mlppd', 'bic', 'cp', 'alci'):
        key = metric+'_samples'
        variant_key = ('Score' if metric == 'score' else metric.upper())+'_samples'
        raw_draws = [values.get(key, values.get(variant_key)) for values in metrics]
        if not metrics or any(values is None for values in raw_draws):
            continue
        draws = [np.asarray(values, dtype=float).reshape(-1) for values in raw_draws]
        if not all(values.size and np.isfinite(values).all() for values in draws):
            continue
        files.append(_write_chain_boxplot(draws,output,metric,dpi=dpi))
    return files
