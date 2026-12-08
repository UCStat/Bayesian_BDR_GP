"""One chain trace per posterior parameter component, in a consistent style."""

from __future__ import annotations

import json
from itertools import chain
from pathlib import Path
from run_artifacts import artifact_path, run_id_for

import numpy as np
import bdr_settings as settings
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter
from scipy.stats import gaussian_kde
from BDR_plot_style import CHAIN_COLORS, FONT_SIZE, save_figure
from BDR_parameter_labels import parameter_axis_label


PARAMETERS = ('W', 'WW^T', 'M', 'V', 'Lambda', 'Q', 'R')
DIAGNOSTIC_RENDERING = {
    'density': {'legend_keys_and_text_match_chain_colors':True,
                'legend_order':'Chain 1 red, Chain 2 blue, Chain 3 black'},
    'acf': {'style':'vertical_stems_with_markers', 'zero_baseline':True,
            'reference_bounds':'approximate white-noise 95%: +/-1.96/sqrt(n)',
            'estimator':'sum((x[t]-mean)*(x[t+k]-mean))/sum((x[t]-mean)^2)',
            'chain_lag_offsets':'small display offsets around each integer lag',
            'y_axis_limits':'per-component ACF extrema across chains, zero and reference bounds, with 5% padding',
            'constant_chain':'undefined'},
    'histogram': {'style':'filled_bars', 'bins':30, 'shared_bin_edges':True,
                  'statistic':'frequency_per_chain', 'alpha':.45,
                  'legend_keys_and_text_match_chain_colors':True,
                  'legend_order':'Chain 1 red, Chain 2 blue, Chain 3 black'},
}
HYPERPARAMETERS = {
    'tau2_y': (('tau2_y', 'tau2'), r'\hat{\tau}^{2}', 'y'),
    'tau2_q': (('tau2_q',), r'\hat{\tau}^{2}', 'q'),
    'tau2_r': (('tau2_r',), r'\hat{\tau}^{2}', 'r'),
    'g_y': (('g_y', 'g'), r'\hat{g}', 'y'),
    'g_q': (('g_q',), r'\hat{g}', 'q'),
    'g_r': (('g_r',), r'\hat{g}', 'r'),
    'theta_y': (('theta_D_y', 'theta_y', 'theta_D'), r'\hat{\theta}', 'y'),
    'theta_q': (('theta_q', 'theta_D_q'), r'\hat{\theta}', 'q'),
    'theta_r': (('theta_r', 'theta_D_r'), r'\hat{\theta}', 'r'),
}


def _parameter_arrays(chains):
    """Validate once; use views of retained draws without additional burn-in."""
    if not chains:
        raise ValueError('At least one posterior chain is required.')
    arrays = {}
    for parameter in PARAMETERS:
        if parameter == 'WW^T':
            continue
        present = [parameter in chain for chain in chains]
        if not any(present):
            continue
        if not all(present):
            raise ValueError(f'{parameter} is missing from one or more posterior chains.')
        values = []
        for chain in chains:
            value = np.asarray(chain[parameter], dtype=float)
            if parameter == 'Lambda':
                if value.ndim == 1:
                    value = value[:, None]
                elif value.ndim == 3 and value.shape[1] == value.shape[2]:
                    diagonal = np.diagonal(value, axis1=1, axis2=2)
                    if not np.allclose(value, diagonal[:, :, None]*np.eye(value.shape[1])):
                        raise ValueError('Saved Lambda matrices must be diagonal.')
                    value = diagonal
                if value.ndim != 2:
                    raise ValueError('Lambda must have shape (draws,D) or (draws,D,D).')
            else:
                if value.ndim == 1:
                    value = value[:, None, None]
                elif value.ndim == 2:
                    value = value[:, :, None]
                if value.ndim != 3:
                    raise ValueError(f'{parameter} must have shape (draws,rows,columns).')
            if any(size == 0 for size in value.shape) or not np.isfinite(value).all():
                raise ValueError(f'{parameter} draws must be finite and nonempty.')
            values.append(value)
        if any(value.shape[1:] != values[0].shape[1:] for value in values):
            raise ValueError(f'{parameter} entry dimensions must match across chains.')
        arrays[parameter] = values
    return arrays


def iter_matrix_entry_traces(chains):
    """Yield every entry, including both triangles of W W-transpose.

    Projection entries are calculated on demand so large latent matrices and
    W projections do not require keeping all entry traces in memory at once.
    Lambda vectors/diagonal matrices yield D traces, not D-squared traces.
    """
    arrays = _parameter_arrays(chains)
    for parameter in PARAMETERS:
        if parameter == 'WW^T':
            if 'W' not in arrays:
                continue
            values = arrays['W']
            rows = columns = values[0].shape[1]
        elif parameter in arrays:
            values = arrays[parameter]
            if parameter == 'Lambda':
                D = values[0].shape[1]
                for j in range(D):
                    label = r'$\hat{\lambda}$' if D == 1 else rf'$\hat{{\lambda}}_{{{j+1}}}$'
                    yield {'parameter':parameter, 'index':[j+1], 'ylabel':label,
                           'stem':f'Lambda_{j+1}', 'chains':[value[:, j] for value in values]}
                continue
            rows, columns = values[0].shape[1:]
        else:
            continue
        for i in range(rows):
            for j in range(columns):
                if parameter == 'WW^T' and j < i:
                    continue
                if parameter=='WW^T':
                    row_limit=getattr(settings,'DIAGNOSTIC_PROJECTION_ROWS',None)
                    column_limit=getattr(settings,'DIAGNOSTIC_PROJECTION_COLUMNS',None)
                    if (row_limit is not None and i>=row_limit) or (column_limit is not None and j>=column_limit):
                        continue
                if parameter == 'WW^T':
                    traces = [np.einsum('sd,sd->s', value[:, i, :], value[:, j, :]) for value in values]
                    label = rf'$(\hat{{W}}\hat{{W}}^{{\mathsf{{T}}}})[{i+1},{j+1}]$'
                    stem = f'WWT_{i+1}_{j+1}'
                else:
                    traces = [value[:, i, j] for value in values]
                    label = rf'$\hat{{{parameter}}}[{i+1},{j+1}]$'
                    stem = f'{parameter}_{i+1}_{j+1}'
                yield {'parameter':parameter, 'index':[i+1,j+1], 'ylabel':label,
                       'stem':stem, 'chains':traces}


def iter_hyperparameter_traces(chains):
    """Yield every scalar/vector GP hyperparameter, deduplicating saved aliases."""
    if not chains:
        raise ValueError('At least one posterior chain is required.')
    parameters = {}
    for parameter, (aliases, symbol, layer) in HYPERPARAMETERS.items():
        keys = [next((name for name in aliases if name in samples), None) for samples in chains]
        if not any(keys):
            continue
        if not all(keys):
            raise ValueError(f'{parameter} is missing from one or more posterior chains.')
        values = []
        for samples, key in zip(chains, keys):
            value = np.asarray(samples[key], dtype=float)
            if value.ndim == 1:
                value = value[:, None]
            if value.ndim != 2:
                raise ValueError(f'{parameter} must have shape (draws,) or (draws,components).')
            if any(size == 0 for size in value.shape) or not np.isfinite(value).all():
                raise ValueError(f'{parameter} draws must be finite and nonempty.')
            values.append(value)
        if any(value.shape[1:] != values[0].shape[1:] for value in values):
            raise ValueError(f'{parameter} component dimensions must match across chains.')
        parameters[parameter] = (values, keys, symbol, layer)
    for parameter, (values, keys, symbol, layer) in parameters.items():
        size = values[0].shape[1]
        for j in range(size):
            yield {'parameter':parameter, 'index':[] if size == 1 else [j+1],
                   'ylabel':parameter_axis_label(parameter,None if size==1 else [j+1]),
                   'stem':parameter if size == 1 else f'{parameter}_{j+1}',
                   'source_keys':keys, 'chains':[value[:, j] for value in values]}


def plot_matrix_entry_trace(chains, ylabel, save_base=None, *, dpi=300,
                            kind='trace', max_lag=50, iterations=None, chain_ids=None):
    """No title; 26-point text; horizontal chain legend below the x label."""
    if not chains:
        raise ValueError('At least one chain is required.')
    fig = Figure(figsize=(10, 7.5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    draw_entry_diagnostic(ax, chains, ylabel, kind=kind, max_lag=max_lag,
                          iterations=iterations, chain_ids=chain_ids)
    fig.subplots_adjust(left=.22, right=.97, top=.97, bottom=.34)
    save_figure(fig, save_base, dpi=dpi)
    return fig


def draw_entry_diagnostic(ax, chains, ylabel, *, kind='trace', max_lag=50,
                          iterations=None, chain_ids=None):
    """Draw onto a supplied axis, shared by individual and overview figures."""
    if kind not in ('trace', 'density', 'histogram', 'acf'):
        raise ValueError(f'Unknown diagnostic plot kind: {kind}')
    chain_ids = list(range(1,len(chains)+1)) if chain_ids is None else list(chain_ids)
    if (len(chain_ids) != len(chains) or len(set(chain_ids)) != len(chain_ids)
            or any(not isinstance(number,(int,np.integer)) or number<1 for number in chain_ids)):
        raise ValueError('Each chain needs a unique positive integer chain ID.')
    if iterations is not None and len(iterations) != len(chains):
        raise ValueError('Iteration indices must match the number of chains.')
    undefined_acf = []
    acf_range_values = []
    constant_density = []
    histogram_bins = None
    if kind == 'histogram':
        # Common edges make chain frequencies directly comparable. Filled bars
        # show the bins themselves, rather than only the histogram outline.
        histogram_bins = np.histogram_bin_edges(np.concatenate(chains), bins=30)
    if kind == 'acf':
        ax.axhline(0, color='0.4', linewidth=1., label='_nolegend_')
    for idx, values in enumerate(chains):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError('An entry trace must be a finite, nonempty one-dimensional array.')
        chain_id = chain_ids[idx]
        color = CHAIN_COLORS[(chain_id-1) % len(CHAIN_COLORS)]
        label = f'Chain {chain_id}'
        constant = values.size < 2 or np.ptp(values) == 0
        if kind == 'trace':
            indices = np.arange(1,values.size+1) if iterations is None else np.asarray(iterations[idx])
            if (indices.shape != values.shape or not np.isfinite(indices).all()
                    or np.any(np.diff(indices)<=0)):
                raise ValueError('Each trace needs matching, increasing iteration indices.')
            ax.plot(indices, values, color=color,
                    linewidth=1.2, label=label)
        elif kind == 'histogram':
            ax.hist(values, bins=histogram_bins, histtype='bar', alpha=.45,
                    edgecolor=color, linewidth=.7, color=color, label=label)
        elif kind == 'density':
            if constant:
                constant_density.append(str(chain_id))
                ax.axvline(values[0], color=color, linewidth=1.8, label=label)
            else:
                kde = gaussian_kde(values)
                margin = .1*np.ptp(values)
                grid = np.linspace(values.min()-margin, values.max()+margin, 256)
                ax.plot(grid, kde(grid), color=color, linewidth=1.8, label=label)
        else:
            lags = np.arange(min(max_lag, values.size-1)+1)
            if constant:
                undefined_acf.append(str(chain_id))
                ax.plot([], [], color=color, label=label)
            else:
                centered = values-values.mean()
                # The biased sample ACF remains defined when a lagged segment
                # is constant; a completely constant chain has no defined ACF.
                if values.size > 1024:
                    fft_size = 1 << (2*values.size-1).bit_length()
                    spectrum = np.fft.rfft(centered, n=fft_size)
                    covariance = np.fft.irfft(spectrum*np.conj(spectrum), n=fft_size)[:values.size]
                else:
                    covariance = np.correlate(centered, centered, mode='full')[values.size-1:]
                acf = covariance[lags]/covariance[0]
                # Small offsets distinguish chains at the same integer lag.
                offset = .5*(idx-(len(chains)-1)/2)/max(1,len(chains))
                marker, stems, baseline = ax.stem(lags+offset, acf,
                                                linefmt='-', markerfmt='o',
                                                basefmt=' ', label=label)
                marker.set(color=color, markersize=3.5)
                stems.set(color=color, linewidth=1.2)
                baseline.set_visible(False)
                # Conventional approximate 95% white-noise reference bounds.
                bound = 1.96/np.sqrt(values.size)
                acf_range_values.extend(acf.tolist())
                acf_range_values.extend((0., -bound, bound))
                ax.axhline(bound, color='0.55', linestyle='--', linewidth=.8,
                           label='_nolegend_')
                ax.axhline(-bound, color='0.55', linestyle='--', linewidth=.8,
                           label='_nolegend_')
    x_label = {'trace':'Iteration', 'density':ylabel, 'histogram':ylabel, 'acf':'Lag'}[kind]
    y_label = {'trace':ylabel, 'density':'Density', 'histogram':'Frequency',
               'acf':f'ACF of {ylabel}'}[kind]
    ax.set_xlabel(x_label, fontsize=FONT_SIZE, labelpad=10)
    ax.set_ylabel(y_label, fontsize=FONT_SIZE, labelpad=12)
    if undefined_acf:
        ax.text(.5, .5, 'ACF undefined\nConstant chains: '+', '.join(undefined_acf),
                transform=ax.transAxes, ha='center', va='center', fontsize=FONT_SIZE,
                wrap=True)
    if constant_density:
        ax.text(.5, .95, 'Constant chains shown as vertical lines: '+', '.join(constant_density),
                transform=ax.transAxes, ha='center', va='top', fontsize=FONT_SIZE, wrap=True)
    if kind == 'acf' and acf_range_values:
        lower, upper = min(acf_range_values), max(acf_range_values)
        padding = .05*(upper-lower)
        ax.set_ylim(lower-padding, upper+padding)
    ax.tick_params(axis='both', which='both', labelsize=FONT_SIZE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=kind in ('trace','acf')))
    # All-constant chains have no defined ACF or quantitative y-axis scale.
    ax.yaxis.set_major_locator(NullLocator() if kind == 'acf' and not acf_range_values
                              else MaxNLocator(nbins=5))
    for axis in (ax.xaxis, ax.yaxis):
        formatter = ScalarFormatter(useOffset=False, useMathText=True)
        formatter.set_powerlimits((-3, 4))
        axis.set_major_formatter(formatter)
        axis.get_offset_text().set_fontsize(FONT_SIZE)
    legend_options = {}
    if kind == 'histogram':
        # Keep legend keys fully colored while the plotted bars remain translucent.
        legend_options['handles'] = [
            Patch(facecolor=CHAIN_COLORS[(number-1) % len(CHAIN_COLORS)],
                  edgecolor=CHAIN_COLORS[(number-1) % len(CHAIN_COLORS)], label=f'Chain {number}')
            for number in chain_ids]
    legend = ax.legend(loc='upper center', bbox_to_anchor=(.5, -.28),
                       ncol=len(chains), fontsize=FONT_SIZE, frameon=False,
                       borderaxespad=0, columnspacing=1., handlelength=1.4,
                       **legend_options)
    if kind in ('density', 'histogram'):
        for idx, text in enumerate(legend.get_texts()):
            text.set_color(CHAIN_COLORS[(chain_ids[idx]-1) % len(CHAIN_COLORS)])


def write_matrix_entry_plots(chains, output_dir, *, dpi=300):
    """Save every matrix entry and scalar/vector hyperparameter in its own folder."""
    output = Path(output_dir)
    manifest = {
        'plot_type':'retained_chain_entry_diagnostics', 'font_size':FONT_SIZE,
        'run_id':run_id_for(output),
        'plot_kinds':['trace','density','histogram','acf'],
        'diagnostic_rendering':DIAGNOSTIC_RENDERING,
        'chain_colors':[CHAIN_COLORS[i % len(CHAIN_COLORS)] for i in range(len(chains))],
        'legend':'horizontal_below_x_axis_label', 'figure_titles':False,
        'x_axis':'Iteration', 'png_dpi':dpi, 'formats':['png','pdf'],
        'burn_in_or_thinning_applied_again':False,
        'parameters':{},
    }
    count = 0
    # Validate the small hyperparameter collection before writing any figures.
    hyperparameters = list(iter_hyperparameter_traces(chains))
    for entry in chain(iter_matrix_entry_traces(chains), hyperparameters):
        parameter = entry['parameter']
        raw_base = output / parameter / entry['stem']
        base = artifact_path(raw_base)
        group = manifest['parameters'].setdefault(parameter, {'folder':parameter, 'entries':[]})
        record = {
            'index':entry['index'], 'ylabel':entry['ylabel'],
            'png':str(base.with_suffix('.png').relative_to(output)),
            'pdf':str(base.with_suffix('.pdf').relative_to(output)),
            'draws_per_chain':[len(value) for value in entry['chains']],
        }
        for kind in manifest['plot_kinds']:
            plot_base = base if kind == 'trace' else artifact_path(raw_base.with_name(f'{raw_base.name}_{kind}'))
            fig = plot_matrix_entry_trace(entry['chains'], entry['ylabel'], plot_base,
                                          dpi=dpi, kind=kind)
            fig.clear()
            if kind != 'trace':
                record[kind] = {suffix:str(plot_base.with_suffix('.'+suffix).relative_to(output))
                                for suffix in ('png','pdf')}
        if 'source_keys' in entry:
            record['source_keys'] = entry['source_keys']
        group['entries'].append(record)
        count += 1
    output.mkdir(parents=True, exist_ok=True)
    manifest['entry_count'] = count
    manifest['figure_count'] = count*len(manifest['plot_kinds'])
    manifest['parameters_not_present'] = [name for name in (*PARAMETERS, *HYPERPARAMETERS)
                                          if name not in manifest['parameters']]
    path = artifact_path(output / 'matrix_entry_plots.json')
    path.write_text(json.dumps(manifest, indent=2))
    return {'manifest_json':str(path), 'entry_count':count,
            'figure_file_count':manifest['figure_count']*2,
            'folders':{name:str(output / name) for name in manifest['parameters']}}
