"""Combined parameter/timing tables using retained draws and R/coda diagnostics."""

import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from BDR_matrix_entry_plots import iter_hyperparameter_traces, iter_matrix_entry_traces
from BDR_timing_plots import SERIES, timing_frames
from run_artifacts import artifact_path, run_id_for
from BDR_parameter_labels import parameter_timing_label


TABLE_COLUMNS = ['Parameter', 'Mean', 'Median (SD)', 'CI (low, high)',
                 'R_hat', 'S.test (p-value)', 'n_eff', 'Acceptance rate (%)']
DETAIL_COLUMNS = ['parameter', 'kind', 'chain', 'n_retained', 'n_finite',
                  'mean', 'median', 'sd', 'ci_low', 'ci_high', 'R_hat', 'n_eff',
                  'stationarity', 'stationarity_pvalue', 'stationarity_start_retained_index',
                  'stationarity_start_iteration', 'stationarity_discarded_fraction',
                  'diagnostic_note', 'acceptance_accepted', 'acceptance_proposed',
                  'acceptance_rate', 'acceptance_algorithm', 'acceptance_parameter']
PARAMETER_ORDER = ['theta_y', 'g_y', 'tau2_y', 'theta_q', 'g_q', 'tau2_q',
                   'theta_r', 'g_r', 'tau2_r', 'Lambda', 'W', 'WW^T', 'V', 'M', 'Q', 'R']


def retained_series(results):
    """One entry per scalar/vector/matrix component and recorded update time."""
    chains = results.get('chains_samples', [])
    series = []
    timing = timing_frames(results)['retained_samples']
    ids = [frame['chain'] for frame in timing] if len(timing)==len(chains) else list(range(1,len(chains)+1))
    if chains:
        # Timing record order normally matches posterior chain order. Require
        # that convention rather than silently assigning another chain's ID.
        if len(timing)==len(chains):
            ids = [int(record.get('chain', i)) for i,record in enumerate(results['chains_timing'],1)]
        entries = [*iter_hyperparameter_traces(chains), *iter_matrix_entry_traces(chains)]
        entries.sort(key=lambda entry:PARAMETER_ORDER.index(entry['parameter']))
        for entry in entries:
            parameter = entry['parameter']
            if parameter == 'Lambda':
                name = 'lambda' if sum(e['parameter']=='Lambda' for e in entries)==1 else f"lambda[{entry['index'][0]}]"
            else:
                name = parameter + ('['+','.join(map(str,entry['index']))+']' if entry['index'] else '')
            series.append({'parameter':name, 'label':entry['ylabel'], 'kind':'parameter',
                           'chains':dict(zip(ids,entry['chains']))})
    time_order = ['theta_y','g_y','tau2_y','theta_q','g_q','tau2_q',
                  'theta_r','g_r','tau2_r','Lambda','W','M','V','Q','R',
                  'joint_y','parameter_total','iteration_wall']
    for parameter,column in sorted(SERIES,key=lambda pair:time_order.index(pair[0])):
        arrays = {frame['chain']:frame['data'][column] for frame in timing
                  if column in frame['data'] and np.isfinite(frame['data'][column]).any()}
        if not arrays:
            continue
        name = ('Overall time' if parameter=='parameter_total' else
                'Iteration wall time' if parameter=='iteration_wall' else
                'Time_'+('lambda' if parameter=='Lambda' else parameter))
        label = parameter_timing_label(parameter)
        series.append({'parameter':name, 'label':label,
                       'kind':'time_seconds', 'chains':arrays})
    return series, {frame['chain']:frame['data']['iteration'] for frame in timing}


def classic_rhat(chains):
    """Classical unsplit Gelman--Rubin variance-ratio estimate, common prefix."""
    if len(chains)<2 or any(not np.isfinite(x).all() for x in chains):
        return np.nan
    n = min(map(len,chains))
    if n<2:
        return np.nan
    x = np.stack([values[:n] for values in chains])
    constant = np.ptp(x,axis=1)==0
    if constant.all():
        return np.inf if np.ptp(x[:,0])>0 else np.nan
    within = np.where(constant,0.,np.var(x,axis=1,ddof=1)).mean()
    between = n*np.var(x.mean(axis=1),ddof=1)
    if within==0:
        return np.inf if between>0 else np.nan
    return float(np.sqrt(((n-1)*within/n + between/n)/within))


def coda_diagnostics(tasks, *, alpha=.05, rscript=None):
    """Use the actual sequential Heidelberger--Welch test and spectral ESS.

    Each task is a single retained chain. Missing/constant/short chains are
    explicit; no substitute stationarity test or invented p-value is used.
    """
    answers = {i:{'stest':'unavailable', 'pvalue':np.nan, 'start':np.nan,
                  'ESS':np.nan, 'diagnostic_note':'Rscript/coda unavailable'} for i in range(len(tasks))}
    if not tasks:
        return answers, {'backend':'not_needed'}
    executable = rscript or shutil.which('Rscript')
    if not executable:
        return answers, {'backend':'unavailable','reason':'Rscript not found on PATH'}
    script = Path(__file__).with_name('coda_table_diagnostics.R')
    try:
        with tempfile.TemporaryDirectory(prefix='bdr-coda-table-') as directory:
            source, target = Path(directory)/'chains.csv', Path(directory)/'diagnostics.csv'
            with source.open('w',newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['task_id','value'])
                for i,values in enumerate(tasks):
                    writer.writerows((i,float(value)) for value in values)
            process = subprocess.run([str(executable),'--vanilla',str(script),str(source),str(target),str(alpha)],
                                     capture_output=True,text=True,timeout=180)
            if process.returncode:
                raise RuntimeError(process.stderr.strip() or process.stdout.strip())
            with target.open() as handle:
                for row in csv.DictReader(handle):
                    record = {**row}
                    for key in ('pvalue','start','ESS'):
                        record[key] = float(row[key]) if row[key] else np.nan
                    answers[int(row['task_id'])] = record
            return answers, {'backend':'Rscript/coda','version':process.stdout.strip()}
    except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
        return answers, {'backend':'unavailable','reason':str(exc)}


def _moments(values, ci):
    x = np.concatenate(values)
    x = x[np.isfinite(x)]
    if not len(x):
        return {key:np.nan for key in ('mean','median','sd','ci_low','ci_high')}
    low,high = np.quantile(x,[(1-ci)/2,1-(1-ci)/2])
    return {'mean':float(x.mean()),'median':float(np.median(x)),
            'sd':float(x.std(ddof=1)) if len(x)>1 else np.nan,
            'ci_low':float(low),'ci_high':float(high)}


def _number(value):
    if not np.isfinite(value):
        return 'inf' if np.isposinf(value) else 'N/A'
    return f'{value:.5g}'


def _stationarity_cell(record):
    p = _number(record['stationarity_pvalue'])
    state = record['stationarity']
    if state=='passed' and record['stationarity_start_retained_index']>1:
        return p+' (pass after discard)'
    return p+' ('+({'passed':'pass','failed':'fail'}.get(state,state))+')'


def _retained_acceptance(results):
    """Sum recorded proposal decisions over retained sampling iterations."""
    output = {}
    for index, timing in enumerate(results.get('chains_timing', []), 1):
        acceptance = timing.get('acceptance')
        if acceptance is None:
            continue
        retained = acceptance.get('retained', {})
        ids = np.asarray(retained.get('iteration', []))
        expected = np.asarray(timing.get('retained', {}).get('iteration', []))
        if ids.ndim != 1 or not np.array_equal(ids, expected):
            raise ValueError('Acceptance records must align with retained timing iterations.')
        chain = output.setdefault(int(timing.get('chain', index)), {})
        for parameter, counts in retained.get('parameters', {}).items():
            accepted = np.asarray(counts['accepted'])
            proposed = np.asarray(counts['proposed'])
            if (accepted.shape != ids.shape or proposed.shape != ids.shape
                    or not np.isfinite(accepted).all() or not np.isfinite(proposed).all()
                    or np.any(accepted < 0) or np.any(proposed < accepted)
                    or np.any(accepted != np.floor(accepted)) or np.any(proposed != np.floor(proposed))):
                raise ValueError(f'Invalid acceptance counts for {parameter}.')
            a, n = int(accepted.sum()), int(proposed.sum())
            chain[parameter] = {
                'acceptance_accepted': a, 'acceptance_proposed': n,
                'acceptance_rate': a/n if n else np.nan,
                'acceptance_algorithm': acceptance.get('algorithms', {}).get(parameter),
                'acceptance_parameter': parameter,
            }
    return output


def _entry_acceptance(entry, chain):
    if entry['kind'] == 'parameter':
        name = entry['parameter']
        base = name.split('[', 1)[0]
        if base == 'WW^T':
            base = 'W'
        for key in (name, base):
            if key in chain:
                return chain[key]
    return {'acceptance_accepted': None, 'acceptance_proposed': None,
            'acceptance_rate': np.nan, 'acceptance_algorithm': None,
            'acceptance_parameter': None}


def _display_row(name, moments, rhat, ess, stationarity, acceptance=np.nan):
    return {'Parameter':name, 'Mean':_number(moments['mean']),
            'Median (SD)':_number(moments['median'])+' ('+_number(moments['sd'])+')',
            'CI (low, high)':'('+_number(moments['ci_low'])+', '+_number(moments['ci_high'])+')',
            'R_hat':_number(rhat),'S.test (p-value)':stationarity,'n_eff':_number(ess),
            'Acceptance rate (%)':_number(100*acceptance)}


def build_parameter_timing_diagnostics(results, *, ci=.95, alpha=.05, rscript=None):
    if not 0<ci<1 or not 0<alpha<1:
        raise ValueError('CI probability and stationarity alpha must lie between 0 and 1.')
    series, iteration_ids = retained_series(results)
    acceptance = _retained_acceptance(results)
    tasks, positions = [], {}
    for i,entry in enumerate(series):
        for chain,values in entry['chains'].items():
            positions[(i,chain)] = len(tasks)
            tasks.append(np.asarray(values,dtype=float))
    diagnostics, backend = coda_diagnostics(tasks,alpha=alpha,rscript=rscript)
    combined, per_chain, details, labels = [], {}, [], {}
    for i,entry in enumerate(series):
        name = entry['parameter']
        labels[name] = entry['label']
        arrays = list(entry['chains'].values())
        rhat = classic_rhat(arrays)
        chain_details = []
        for chain,values in entry['chains'].items():
            x = np.asarray(values,dtype=float)
            diagnostic = diagnostics[positions[(i,chain)]]
            start = diagnostic['start']
            ids = iteration_ids.get(chain)
            original_start = (int(ids[int(start)-1]) if np.isfinite(start) and ids is not None
                              and len(ids)==len(x) and 1<=start<=len(x) else np.nan)
            moments = _moments([x],ci)
            record = {'parameter':name,'kind':entry['kind'],'chain':chain,
                      'n_retained':len(x),'n_finite':int(np.isfinite(x).sum()), **moments,
                      'R_hat':rhat,'n_eff':diagnostic['ESS'], 'stationarity':diagnostic['stest'],
                      'stationarity_pvalue':diagnostic['pvalue'],
                      'stationarity_start_retained_index':start,'stationarity_start_iteration':original_start,
                      'stationarity_discarded_fraction':(start-1)/len(x) if np.isfinite(start) else np.nan,
                      'diagnostic_note':diagnostic['diagnostic_note'],
                      **_entry_acceptance(entry, acceptance.get(chain, {}))}
            details.append(record)
            chain_details.append(record)
            per_chain.setdefault(chain,[]).append(_display_row(name,moments,rhat,record['n_eff'],_stationarity_cell(record),record['acceptance_rate']))
        ess_values = [record['n_eff'] for record in chain_details]
        total_ess = math.fsum(ess_values) if all(np.isfinite(ess_values)) else np.nan
        stationarity = '\n'.join(f"C{record['chain']}: {_stationarity_cell(record)}" for record in chain_details)
        pooled_rate = np.nan
        if all(record['acceptance_proposed'] is not None for record in chain_details):
            attempts = sum(record['acceptance_proposed'] for record in chain_details)
            if attempts:
                pooled_rate = sum(record['acceptance_accepted'] for record in chain_details)/attempts
        combined.append(_display_row(name,_moments(arrays,ci),rhat,total_ess,stationarity,pooled_rate))
    methods = {
        'ci_probability':ci, 'ci_definition':'equal-tailed empirical quantiles of retained draws; not a confidence interval for the MCMC mean',
        'sd_definition':'sample SD (ddof=1); pooled table includes all retained chain draws',
        'rhat_definition':'classical unsplit Gelman-Rubin sqrt(((n-1)/n W + B/n)/W); equal-length prefixes only if lengths differ; not rank-normalized split Rhat',
        'rhat_single_or_identical_constant_chains':'unavailable; differing constant chain means with zero within-chain variance give infinity',
        'stationarity_definition':'R coda::heidel.diag sequential Cramer-von Mises / Brownian bridge test; discards 0,10,...,50 percent diagnostically',
        'stationarity_alpha':alpha, 'stationarity_pooled_cell':'separate chain results, never averaged or calculated by concatenating chains',
        'stationarity_start':'one-based index within retained chain; original iteration mapped when timing IDs are available',
        'stationarity_discard_scope':'diagnostic only; reported moments, credible intervals, ESS and saved samples use the full retained chain',
        'ess_definition':'R coda::effectiveSize (spectral density at zero via AR); pooled value is sum of chain ESS when all are available',
        'degenerate_or_missing_chains':'no invented stationarity p-values or ESS; missing gaps are not compressed',
        'missing_value_summaries':'moments use finite retained values; detailed CSV records total/finite counts; missing values make chain diagnostics unavailable',
        'timing_scope':'retained iteration update durations in seconds; Overall time sums recorded individual updates including Lambda, excludes iteration/cumulative elapsed totals',
        'projection_shape':'W W^T has p by p entries; both triangles included',
        'acceptance_definition':'100 * actual accepted/proposed MH or HMC decisions in retained sampling iterations; every HMC_SAMPLES proposal is counted',
        'acceptance_scope':'retained iterations only; excludes burn-in and thinned-out iterations; all-iteration counts remain in time/timing_chainN.pkl',
        'acceptance_blocks':'W and derived WW^T entries share the W block rate; coordinate updates have separate rates; jointly proposed theta entries share their block rate',
        'acceptance_not_applicable':'N/A for direct draws, slice/ESS updates, MLE, fixed parameters, timing rows, or old runs without recorded decisions; sample changes are not used to invent acceptance',
        'acceptance_pooled':'sum accepted / sum proposed across chains; unavailable if any chain lacks counts',
        'additional_burn_in_or_thinning':False,'backend':backend,'pdf_font_size':26,
    }
    return combined, per_chain, details, methods, labels


def _write_csv(rows,columns,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:('' if isinstance(value,(float,np.floating)) and np.isnan(value) else value)
                             for key,value in row.items() if key in columns})


def _write_pdf(rows,path,labels,methods):
    """Paginated, title-free table with 26-point text and mathematical labels."""
    headers = ['Parameter','Mean','Median (SD)',f"{100*methods['ci_probability']:g}% CI (low, high)",
               r'$\hat{R}$','S.test (p-value)',r'$n_{\mathrm{eff}}$','Acceptance rate (%)']
    max_lines = max((str(row['S.test (p-value)']).count('\n')+1 for row in rows),default=1)
    page_size = max(3, min(14, 28//max_lines))
    path.parent.mkdir(parents=True,exist_ok=True)
    with PdfPages(path,metadata={'Title':'Parameter and timing diagnostics',
                               'Subject':json.dumps(methods)}) as pdf:
        for first in range(0,len(rows),page_size):
            group = rows[first:first+page_size]
            fig = Figure(figsize=(30,16))
            ax = fig.add_subplot(111)
            ax.axis('off')
            cells = [[labels[row['Parameter']] if col=='Parameter' else row[col] for col in TABLE_COLUMNS] for row in group]
            table = ax.table(cellText=cells,colLabels=headers,cellLoc='center',colLoc='center',
                             colWidths=[.17,.085,.15,.16,.07,.19,.07,.105],bbox=[0,0,1,1])
            table.auto_set_font_size(False)
            table.set_fontsize(26)
            for (r,c),cell in table.get_celld().items():
                cell.set_edgecolor('.8')
                if r==0:
                    cell.set_facecolor('.9')
                    cell.set_text_props(weight='bold')
                elif r%2==0:
                    cell.set_facecolor('.97')
            fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
            pdf.savefig(fig,bbox_inches='tight')
            fig.clear()


def write_parameter_timing_diagnostics(results,output_dir,*,write_pdf=True,enabled=None,ci=None,alpha=None,rscript=None):
    import bdr_settings as settings
    if enabled is None:
        enabled = settings.SAVE_DIAGNOSTIC_TABLES
    if not enabled:
        return {}
    ci = settings.DIAGNOSTIC_TABLE_CI if ci is None else ci
    alpha = settings.DIAGNOSTIC_STATIONARITY_ALPHA if alpha is None else alpha
    rscript = settings.DIAGNOSTIC_RSCRIPT if rscript is None else rscript
    combined,chains,details,methods,labels = build_parameter_timing_diagnostics(results,ci=ci,alpha=alpha,rscript=rscript)
    if not combined:
        return {}
    output = Path(output_dir)
    methods.update(run_id=run_id_for(output),row_count=len(combined),chains=sorted(chains))
    paths = {}
    tables = {'parameter_timing_diagnostics':combined,
              **{f'parameter_timing_diagnostics_chain_{chain}':rows for chain,rows in chains.items()}}
    for stem,rows in tables.items():
        csv_path = artifact_path(output/(stem+'.csv'))
        _write_csv(rows,TABLE_COLUMNS,csv_path)
        paths[stem+'_csv'] = str(csv_path)
        if write_pdf:
            pdf_path = artifact_path(output/(stem+'.pdf'))
            _write_pdf(rows,pdf_path,labels,methods)
            paths[stem+'_pdf'] = str(pdf_path)
    detail_path = artifact_path(output/'parameter_timing_diagnostics_details.csv')
    _write_csv(details,DETAIL_COLUMNS,detail_path)
    paths['parameter_timing_diagnostics_details_csv'] = str(detail_path)
    methods_path = artifact_path(output/'parameter_timing_diagnostics_methods.json')
    methods['files'] = {key:str(Path(value).relative_to(output)) for key,value in paths.items()}
    methods_path.write_text(json.dumps(methods,indent=2)+'\n')
    paths['parameter_timing_diagnostics_methods_json'] = str(methods_path)
    return paths
