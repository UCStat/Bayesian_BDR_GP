"""Diagnostics of measured parameter-update durations, without sampling again."""

import csv
import json
from pathlib import Path

import numpy as np

from run_artifacts import artifact_path, run_id_for
from sampling_timing import ALL_TIME_COLUMNS, PARAMETERS, UPDATE_TIME_COLUMNS, parameter_update_total
from BDR_matrix_entry_plots import DIAGNOSTIC_RENDERING, plot_matrix_entry_trace
from BDR_plot_style import CHAIN_COLORS, FONT_SIZE, save_figure
from BDR_parameter_labels import parameter_timing_label


SCOPES = {'all_iterations':'iterations', 'retained_samples':'retained'}
SERIES = [('Lambda','lambda_seconds'), *((name,name+'_seconds') for name in PARAMETERS),
          ('parameter_total','parameter_total_seconds'), ('iteration_wall','iteration_seconds')]
# Plot the two requested cases: each measured parameter and their per-draw sum.
# Whole-iteration/cumulative durations remain available in raw exports/tables.
PLOT_SERIES = [pair for pair in SERIES if pair[0]!='iteration_wall']


def timing_frames(results):
    """Keep original iteration IDs and NaN measurements; add a derived sum."""
    frames = {scope:[] for scope in SCOPES}
    seen = set()
    for index,timing in enumerate(results.get('chains_timing', []),1):
        number = timing.get('chain',index)
        if not isinstance(number,(int,np.integer)) or number<1 or number in seen:
            raise ValueError('Timing chains need unique positive integer IDs.')
        seen.add(number)
        for scope,key in SCOPES.items():
            source = timing.get(key)
            if source is None:
                continue
            iterations = np.asarray(source['iteration'])
            if (iterations.ndim != 1 or not np.isfinite(iterations).all()
                    or np.any(iterations<1) or np.any(iterations!=np.floor(iterations))
                    or np.any(np.diff(iterations)<=0)):
                raise ValueError(f'{scope}: timing iteration IDs must be increasing positive integers.')
            if not iterations.size:
                continue
            data = {'iteration':iterations}
            for column in ALL_TIME_COLUMNS:
                if column == 'parameter_total_seconds' or column not in source:
                    continue
                values = np.asarray(source[column],dtype=float)
                if values.shape != iterations.shape or np.isinf(values).any() or np.any(values<0):
                    raise ValueError(f'{column} must match iteration IDs and contain nonnegative durations or NaN.')
                data[column] = values
            data['parameter_total_seconds'] = parameter_update_total(data)
            included = [column for column in UPDATE_TIME_COLUMNS
                        if column in data and np.isfinite(data[column]).any()]
            frames[scope].append({'chain':int(number),'data':data,'sum_columns':included})
    for group in frames.values():
        group.sort(key=lambda frame:frame['chain'])
    return frames


def _label(parameter, *, acf=False):
    return parameter_timing_label(parameter,units=not acf,axis=True)


def write_sampling_timing_plots(results, output_dir, *, dpi=300, enabled=None, time_scale=None):
    """Export per-parameter and summed-update timing diagnostics in seconds.

    Only retained samples enter trace/density/histogram/ACF plots. Trace
    indices run from 1 through the retained count, regardless of original
    burn-in/thinning iteration IDs. Fixed or unmeasured parameters remain
    missing; a partially missing chain is excluded rather than compressing
    gaps into consecutive ACF lags. Chain IDs/colors remain unchanged.
    time_scale multiplies plotted durations only; recorded/CSV seconds stay
    unchanged. ACF remains dimensionless and invariant to this display scale.
    """
    if enabled is None or time_scale is None:
        import bdr_settings as settings
    if enabled is None:
        enabled = getattr(settings,'SAVE_TIMING_PLOTS',True)
    if not enabled or not results.get('chains_timing'):
        return {}
    if isinstance(dpi,bool) or not isinstance(dpi,int) or dpi<=0:
        raise ValueError('Timing plot dpi must be a positive integer.')
    if time_scale is None:
        time_scale = getattr(settings,'TIMING_PLOT_SCALE',1.0)
    if isinstance(time_scale,(bool,np.bool_)):
        raise ValueError('Timing display scale must be finite and positive.')
    time_scale = float(time_scale)
    if not np.isfinite(time_scale) or time_scale<=0:
        raise ValueError('Timing display scale must be finite and positive.')
    scale_note = f'Displayed time = measured seconds × {time_scale:g}' if time_scale!=1 else None
    frames = {'retained_samples':timing_frames(results)['retained_samples']}
    if not any(frames.values()):
        return {}
    output = Path(output_dir)
    root = output/'timing'
    root.mkdir(parents=True,exist_ok=True)
    manifest = {
        'run_id':run_id_for(output), 'unit':'seconds', 'font_size':FONT_SIZE,
        'time_display_scale':time_scale, 'time_display_note':scale_note,
        'timing_values_csv_unit':'unscaled measured seconds',
        'acf_scale':'dimensionless correlations; not multiplied by time_display_scale',
        'figure_titles':False, 'legend':'horizontal_below_x_axis_label',
        'trace_x_axis':'Iteration (retained-sample index, 1 through retained count)',
        'sample_scope':'retained samples only',
        'plot_cases':{'individual':'sampling duration for each hatted parameter',
                      'overall':'sum of individual parameter update times at the same retained iteration'},
        'plot_kinds':['trace','acf','histogram','density'], 'png_dpi':dpi,
        'diagnostic_rendering':DIAGNOSTIC_RENDERING,
        'parameter_time_scope':'whole parameter/matrix update; repeated coordinate calls summed',
        'parameter_total_scope':'sum of recorded individual updates, including Lambda and any joint update, excluding iteration/elapsed totals',
        'iteration_wall_scope':'measured whole iteration, includes update/orchestration overhead',
        'missing_measurements':'NaN; never replaced by artificial zero durations',
        'burn_in_or_thinning_applied_again':False,
        'scopes':{},
    }
    count = 0
    for scope,group in frames.items():
        scoped = {'series':{},'not_measured':[],
                  'acf_lag_unit':'retained samples',
                  'sum_columns_by_chain':{str(frame['chain']):frame['sum_columns'] for frame in group}}
        manifest['scopes'][scope] = scoped
        for parameter,column in PLOT_SERIES:
            available = []
            excluded = []
            for frame in group:
                data = frame['data']
                values = data.get(column)
                if values is None or not np.isfinite(values).any():
                    excluded.append({'chain':frame['chain'],'reason':'not measured or fixed'})
                elif not np.isfinite(values).all():
                    excluded.append({'chain':frame['chain'],'reason':'missing durations; gaps not compressed'})
                else:
                    available.append(frame)
            if not available:
                scoped['not_measured'].append({'parameter':parameter,'excluded_chains':excluded})
                continue
            ids = [frame['chain'] for frame in available]
            values = [frame['data'][column]*time_scale for frame in available]
            original_iterations = [frame['data']['iteration'] for frame in available]
            indices = [np.arange(1,len(value)+1) for value in values]
            record = {'column':column,'chain_ids':ids,
                      'chain_colors':[CHAIN_COLORS[(number-1)%len(CHAIN_COLORS)] for number in ids],
                      'draws_per_chain':[len(x) for x in values], 'excluded_chains':excluded,
                      'iteration_ranges':[[int(x[0]),int(x[-1])] for x in original_iterations],
                      'retained_sample_ranges':[[1,len(x)] for x in values],
                      'axis_label':_label(parameter), 'files':{}}
            for kind in manifest['plot_kinds']:
                base = artifact_path(root/scope/parameter/f'{parameter}_time_{kind}')
                fig = plot_matrix_entry_trace(values,_label(parameter),kind=kind,
                                              iterations=indices,chain_ids=ids)
                if kind == 'acf':
                    fig.axes[0].set_ylabel('ACF of '+_label(parameter,acf=True),fontsize=FONT_SIZE)
                elif kind == 'trace':
                    fig.axes[0].set_ylim(bottom=max(0.,fig.axes[0].get_ylim()[0]))
                    last = max(map(len,values))
                    fig.axes[0].set_xlim((1,last) if last>1 else (.5,1.5))
                    fig.axes[0].set_xticks(np.unique(np.linspace(1,last,min(5,last),dtype=int)))
                else:
                    fig.axes[0].set_xlim(left=max(0.,fig.axes[0].get_xlim()[0]))
                if kind!='acf' and scale_note:
                    fig.text(.97,.015,scale_note,ha='right',va='bottom',fontsize=FONT_SIZE)
                save_figure(fig,base,dpi=dpi)
                fig.clear()
                record['files'][kind] = {suffix:str(base.with_suffix('.'+suffix).relative_to(output))
                                         for suffix in ('png','pdf')}
                count += 1
            scoped['series'][parameter] = record
    csv_path = artifact_path(root/'timing_values.csv')
    with csv_path.open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=['scope','chain','retained_sample','iteration',*ALL_TIME_COLUMNS])
        writer.writeheader()
        for scope,group in frames.items():
            for frame in group:
                data = frame['data']
                for i,iteration in enumerate(data['iteration']):
                    writer.writerow({'scope':scope,'chain':frame['chain'],'retained_sample':i+1,'iteration':int(iteration),
                                     **{column:float(data[column][i]) if column in data and np.isfinite(data[column][i]) else ''
                                        for column in ALL_TIME_COLUMNS}})
    manifest['timing_values_csv'] = str(csv_path.relative_to(output))
    manifest['figure_count'] = count
    path = artifact_path(root/'timing_plots.json')
    path.write_text(json.dumps(manifest,indent=2))
    return {'manifest_json':str(path),'timing_values_csv':str(csv_path),'figure_file_count':count*2}
