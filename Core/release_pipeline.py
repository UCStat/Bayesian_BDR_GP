"""One postprocessing pass for each newly sampled model."""
from pathlib import Path
from contextlib import contextmanager
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
for folder in (ROOT,ROOT/'Metrics and Plots'):
    path=str(folder)
    if path not in sys.path:sys.path.insert(0,path)

import bdr_settings as settings
from predictive_metrics_cal import generate_components, evaluate_components as mixture_metrics
from training_metrics_cal import bic_draws
from predictive_gauss_approx import evaluate_components as gaussian_metrics
from predictive_replicate import evaluate_components as replicate_metrics
from performance_reporting import metric_rows, save_table, metric_plots
from parameter_reports import write_parameter_reports
from prediction_plots import write_prediction_plots
from release_io import save_pickle, save_json
from sampling_timing import parameter_update_total
from run_artifacts import PlotNames

METHODS=('Gauss_Approx_Performance_Metrics','Metric_replicate','Metrics_Cal')
TC_STAGES=('conditional_prediction_seconds','training_criterion_seconds',
           'gaussian_metrics_seconds','gaussian_reports_seconds',
           'parameter_plots_and_diagnostics_seconds')


@contextmanager
def timed_stage(stages, name):
    started=time.perf_counter()
    try:
        yield
    finally:
        stages[name]=stages.get(name,0.)+time.perf_counter()-started


def model_data(data, standardization):
    """Use exactly the training transform used for the saved posterior states."""
    x_mean=np.asarray(standardization['x_mean']);x_scale=np.asarray(standardization['x_scale'])
    y_mean,y_scale=standardization['y_mean'],standardization['y_scale']
    return {'X_train':(np.asarray(data['X_train'])-x_mean)/x_scale,
            'X_test':(np.asarray(data['X_test'])-x_mean)/x_scale,
            'y_train':(np.asarray(data['y_train']).reshape(-1)-y_mean)/y_scale,
            'y_test':np.asarray(data['y_test']).reshape(-1),'y_mean':y_mean,'y_scale':y_scale}


def finish_model(results, data, config, folder, *, args, model_started):
    folder=Path(folder)
    stages={};stage_started=time.perf_counter()
    raw={key:np.asarray(data[key]).copy() for key in ('X_train','X_test','y_train','y_test')}
    save_pickle(folder/'data.pkl',raw)
    parameter_files=[];timing_files=[]
    for number,(chain,timing) in enumerate(zip(results['chains_samples'],results['chains_timing']),1):
        parameter_file=folder/'samples'/f'parameters_chain{number}.pkl'
        timing_file=folder/'time'/f'timing_chain{number}.pkl'
        if config.get('save_samples',True):
            if not parameter_file.exists():save_pickle(parameter_file,chain)
            parameter_files.append(str(parameter_file.relative_to(folder)))
        if not timing_file.exists():save_pickle(timing_file,timing)
        timing_files.append(str(timing_file.relative_to(folder)))
    data=model_data(raw,results['data_standardization'])
    save_json(folder/'data_standardization.json',results['data_standardization'])
    variant=config.get('variant') or 'full'
    D=(data['X_train'].shape[1] if variant=='No_W' else int(config.get('posterior_D',config.get('D'))))
    layer=int(config['layer'])
    names=PlotNames.from_config(config,len(raw['y_train']),dimension=D)
    kernel=config['kernel_type'];jitter=float(config['gp_numerical_jitter'])
    probability=getattr(settings,'PERFORMANCE_INTERVAL',.95)
    records={name:[] for name in METHODS};points={name:[] for name in METHODS}
    model=('GP' if layer==1 else f'DGP {layer}-layer')+f' ({D}) '+(
        'BDR' if variant=='full' else 'Oracle' if variant=='W_Known' else 'W/o')
    seed=config.get('predictive_seed')
    seed=int(config.get('seed',42) if seed is None else seed)
    streams=np.random.SeedSequence(seed).spawn(len(results['chains_samples']))
    component_folder=folder/'predictive'
    stages['shared_artifacts_seconds']=time.perf_counter()-stage_started
    predictive_times=[]
    for number,(samples,stream) in enumerate(zip(results['chains_samples'],streams),1):
        print(f'  Predictive metrics: Chain {number}',flush=True)
        component_times={}
        components=generate_components(samples,data,layer=layer,kernel=kernel,jitter=jitter,
            seed=int(stream.generate_state(1)[0]),latent_draws=1,response_draws=1,timings=component_times)
        predictive_times.append({'chain':number,**component_times})
        for name,duration in component_times.items():stages[name]=stages.get(name,0.)+duration
        with timed_stage(stages,'training_criterion_seconds'):
            bic,k=bic_draws(samples,data,layer=layer,D=D,kernel=kernel,jitter=jitter,variant=variant)
        if getattr(settings,'SAVE_PREDICTIVE_COMPONENTS',True):
            with timed_stage(stages,'shared_artifacts_seconds'):
                save_pickle(component_folder/f'components_chain{number}.pkl',
                            {**vars(components),'training_criterion':bic,'bic_parameter_count':k})
        with timed_stage(stages,'gaussian_metrics_seconds'):
            g,g_points,_=gaussian_metrics(components,data['y_test'],interval_probability=probability)
        with timed_stage(stages,'mixture_metrics_seconds'):
            m,m_points,_=mixture_metrics(components,data['y_test'],
                point_prediction=getattr(settings,'MIXTURE_POINT_PREDICTION','median'),interval_probability=probability)
        with timed_stage(stages,'replicate_metrics_seconds'):
            r,r_samples,r_points,r_summaries=replicate_metrics(components,data['y_test'],bic,
                                                             interval_probability=probability)
        g['BIC']=m['BIC']=float(bic.mean())
        for name,metric,point in zip(METHODS,(g,r,m),(g_points,r_points,m_points)):
            metric['TC(mins)']=float('nan')  # Filled after report rendering and diagnostics.
            record={'chain':number,'metrics':metric}
            if name=='Metric_replicate':record.update(samples=r_samples,summaries=r_summaries)
            records[name].append(record);points[name].append({'chain':number,'points':point})
    with timed_stage(stages,'gaussian_reports_seconds'):
        directory=folder/METHODS[0]
        save_table(directory/'table',metric_rows(model,records[METHODS[0]]),write_pdf=args.metric_tables)
    with timed_stage(stages,'parameter_plots_and_diagnostics_seconds'):
        write_parameter_reports(results,config,folder/'Parameters Plots and Summaries',
            plots=not args.no_plots,tables=getattr(settings,'SAVE_DIAGNOSTIC_TABLES',True),names=names)

    # One model TC covers every chain, all sampling iterations, the Gaussian
    # approximation, and parameter diagnostics. Other predictive reports remain
    # available, but their additional work is timed separately and excluded.
    sampling_seconds=float(np.sum(results['computation_times']))
    tc_seconds=sampling_seconds+sum(stages[name] for name in TC_STAGES)
    totals=[float(np.nansum(parameter_update_total(timing['iterations']))) for timing in results['chains_timing']]
    runtime={'tc_minutes':tc_seconds/60.,'tc_seconds':tc_seconds,'tc_minutes_per_chain':None,
             'parameter_sampling_seconds_per_chain':totals,'parameter_sampling_wall_seconds':sampling_seconds,
             'chain_sampling_wall_seconds':results['computation_times'],'stage_seconds':stages,
             'predictive_seconds_per_chain':predictive_times,
             'tc_included_stages':list(TC_STAGES),
             'tc_scope':'sum of sampling wall time across all chains including burn-in, conditional and latent predictions, training criterion, Gaussian approximation metrics and reports, and parameter plots and diagnostics; additional mixture/replicate processing, prediction plots, shared artifact storage, setup and final timing-value stamping excluded',
             'timing_unit':'seconds','timing_plot_scope':'retained parameter updates; Overall time sums individual updates in each retained iteration'}
    rows={}
    for name in METHODS:
        for record in records[name]:record['metrics']['TC(mins)']=runtime['tc_minutes']
        rows[name]=metric_rows(model,records[name])
        stage_name={'Gauss_Approx_Performance_Metrics':'final_timing_stamping_seconds',
                    'Metric_replicate':'replicate_reports_seconds','Metrics_Cal':'mixture_reports_seconds'}[name]
        with timed_stage(stages,stage_name):
            save_pickle(folder/name/'metrics_values.pkl',records[name])
            save_table(folder/name/'table',rows[name],write_pdf=args.metric_tables)
            if name=='Metric_replicate' and args.metric_plots:
                metric_plots(folder/name/'plot',records[name],draw_level=True,names=names)
    with timed_stage(stages,'prediction_reports_seconds'):
        prediction_folder=folder/'Results_Prediction_plots'
        save_pickle(prediction_folder/'plot_values.pkl',points)
        write_prediction_plots(prediction_folder/'plot',points,enabled=not args.no_plots)
    runtime['tc_excluded_stages']=[name for name in stages if name not in TC_STAGES]
    runtime['model_elapsed_seconds']=time.perf_counter()-model_started
    save_json(folder/'time'/'runtime.json',runtime)
    save_pickle(folder/'time'/'runtime.pkl',runtime)
    results['runtime_summary']=runtime;results['report_rows']=rows
    results['report_folders']=[*METHODS,'Results_Prediction_plots','Parameters Plots and Summaries']
    # Keep the runner's small aggregate summary compatible, using the Gaussian report.
    results['metrics_summary']={}
    for key in ('RMSPE','NSME','CRPS','MLPPD','CP','ALCI','Score','BIC'):
        values=np.array([record['metrics'][key] for record in records[METHODS[0]]])
        results['metrics_summary'][key.lower()]={'mean':float(values.mean()),'median':float(np.median(values)),
            'std':float(values.std()),'ci_lower':float(np.quantile(values,.025)),
            'ci_upper':float(np.quantile(values,.975))}
    results['postprocessing_complete']=True
    save_json(folder/'manifest.json',{'model':folder.name,'reports':results['report_folders'],
        'parameter_files':parameter_files, 'timing_files':timing_files,
        'predictive_components':'predictive/components_chainN.pkl' if getattr(settings,'SAVE_PREDICTIVE_COMPONENTS',True) else None,
        'prediction_plot_values':'Results_Prediction_plots/plot_values.pkl',
        'bic_convention':'posterior log training likelihood minus k*log(n_train)/2; higher is better',
        'interval_probability':probability,
        'mixture_point_prediction':getattr(settings,'MIXTURE_POINT_PREDICTION','median'),
        'replicate_table_summary':'median across retained draw-level metric values; CP and ALCI from pooled response intervals',
        'tc_minutes':runtime['tc_minutes'],'postprocessing_complete':True})
    print(f'  Complete: {folder.name}; TC={runtime["tc_minutes"]:.3f} mins',flush=True)


def write_batch_reports(rows, folder, *, write_pdf=True):
    for method in METHODS:
        records=[record for row in rows for record in row.get('report_rows',{}).get(method,[])]
        if not records:continue
        for chain in sorted({record['Chain'] for record in records}):
            selected=[record for record in records if record['Chain']==chain]
            save_table(Path(folder)/method/'table',selected,write_pdf=write_pdf,stem=f'models_chain{chain}')
