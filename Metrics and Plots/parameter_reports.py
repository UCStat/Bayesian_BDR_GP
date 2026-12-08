"""Parameter and sampling-time diagnostics for the shared reporting pipeline."""
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D

import bdr_settings as settings
from BDR_diagnostic_tables import retained_series, build_parameter_timing_diagnostics, TABLE_COLUMNS
from performance_reporting import COLORS, table_pdf, table_tex
from release_io import save_pickle, save_csv, save_json
from run_artifacts import PlotNames, parameter_plot_directory

ALGORITHM_LABELS={'Time_W':'HMC sample/sec','Time_lambda':'Slice sample/sec',
                  'Time_Q':'ESS/sec','Time_R':'ESS/sec','Overall time':'Overall sampling time (sec)'}


def autocorrelation(values, max_lag):
    values=np.asarray(values,float)
    if len(values)<2 or not np.isfinite(values).all() or np.ptp(values)==0:
        return None
    scaled=values/np.max(np.abs(values));centered=scaled-scaled.mean()
    denominator=centered@centered
    return np.array([1.]+[centered[:-lag]@centered[lag:]/denominator
                          for lag in range(1,min(max_lag,len(values)-1)+1)])


def report_inputs(results, config):
    excluded={'Q','R'}
    options=config.get('sampler_options',{})
    for suffix in ('q','r'):
        for name in ('g','tau2'):
            if config.get('variant','full') not in (None,'full') or not options.get(f'sample_{name}_{suffix}',True):
                excluded.add(f'{name}_{suffix}')
    chains=[{key:value for key,value in chain.items() if key not in excluded}
            for chain in results['chains_samples']]
    # Keep raw iteration/cumulative timers in time/timing_chainN.pkl, not as
    # extra plotted versions of the sum of the individual parameter updates.
    timing=[{**record,'retained':{key:value for key,value in record['retained'].items()
                                if key not in ('iteration_seconds','elapsed_seconds')}}
            for record in results.get('chains_timing',[])]
    return {'chains_samples':chains,'chains_timing':timing}


def plot_series(folder, entry, kinds, *, names):
    font=getattr(settings,'DIAGNOSTIC_FONT_SIZE',26)
    label=ALGORITHM_LABELS.get(entry['parameter'],entry['label'])
    ids=list(entry['chains'])
    arrays=[np.asarray(entry['chains'][number],float) for number in ids]
    if not arrays or any(not np.isfinite(x).all() for x in arrays):
        return {'skipped':'missing update measurements'}
    parent=parameter_plot_directory(entry['parameter'],entry['kind'])
    folder=Path(folder)/parent;folder.mkdir(parents=True,exist_ok=True)
    cache={'label':label,'chains':dict(zip(ids,arrays)),'directory':parent,'files':[]}
    for kind in kinds:
        fig=Figure(figsize=(12,7.5));FigureCanvasAgg(fig);ax=fig.subplots()
        bounds=[0.]
        bins=np.histogram_bin_edges(np.concatenate(arrays),bins=30) if kind=='histogram' else None
        saved={}
        for number,values in zip(ids,arrays):
            color=COLORS[(number-1)%len(COLORS)]
            if kind=='traceplot':
                ax.plot(np.arange(1,len(values)+1),values,color=color,linewidth=.8)
            elif kind=='acf':
                acf=autocorrelation(values,getattr(settings,'DIAGNOSTIC_MAX_LAG',50))
                saved[number]=acf
                if acf is not None:
                    lags=np.arange(len(acf))+(ids.index(number)-(len(ids)-1)/2)*.16
                    ax.vlines(lags,0,acf,color=color,linewidth=1)
                    ax.plot(lags,acf,'o',color=color,markersize=3)
                    bounds.extend([float(acf.min()),float(acf.max())])
                else:
                    ax.text(.5,.65-.12*ids.index(number),f'ACF undefined: Chain {number}',
                            transform=ax.transAxes,ha='center',fontsize=font,color=color)
            elif kind=='histogram':
                counts,_,_=ax.hist(values,bins=bins,color=color,edgecolor=color,alpha=.4)
                saved[number]={'counts':counts,'bins':bins}
            elif kind=='density':
                if len(values)>1 and np.ptp(values)>0:
                    grid=np.linspace(values.min(),values.max(),300)
                    density=gaussian_kde(values)(grid)
                    ax.plot(grid,density,color=color,linewidth=1.5)
                    saved[number]={'grid':grid,'density':density}
                else:
                    ax.axvline(values[0],color=color)
                    saved[number]={'constant':float(values[0])}
            else:
                raise ValueError(f'Unknown diagnostic plot kind: {kind}')
        if kind=='traceplot':
            ax.set_xlabel('Iteration',fontsize=font);ax.set_ylabel(label,fontsize=font)
        elif kind=='acf':
            lo,hi=min(bounds),max(bounds);pad=.05*(hi-lo if hi>lo else 1)
            ax.set_ylim(lo-pad,hi+pad);ax.axhline(0,color='.5',linewidth=.8)
            ax.set_xlabel('Lag',fontsize=font);ax.set_ylabel('ACF of '+label,fontsize=font)
        else:
            ax.set_xlabel(label,fontsize=font)
            ax.set_ylabel('Frequency' if kind=='histogram' else 'Density',fontsize=font)
        ax.tick_params(labelsize=font)
        for axis in (ax.xaxis,ax.yaxis):axis.get_offset_text().set_fontsize(font)
        handles=[Line2D([0],[0],color=COLORS[(number-1)%len(COLORS)],lw=2,label=f'Chain {number}') for number in ids]
        ax.legend(handles=handles,ncol=len(ids),loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,fontsize=font)
        ax.grid(alpha=.25,linestyle='--')
        fig.subplots_adjust(left=.23,right=.97,top=.95,bottom=.3)
        destination=folder/names.diagnostic(entry['parameter'],kind)
        fig.savefig(destination,bbox_inches='tight');fig.clear()
        cache['files'].append(str(destination.name));cache[kind]=saved
    return cache


def write_parameter_reports(results, config, folder, *, plots=True, tables=True, names=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    inputs=report_inputs(results,config)
    if plots:
        if names is None:
            # Direct report regeneration can read the model's exact saved data.
            import pickle
            with (folder.parent/'data.pkl').open('rb') as stream:
                data=pickle.load(stream)
            names=PlotNames.from_config(config,len(data['y_train']),
                dimension=data['X_train'].shape[1] if config.get('variant')=='No_W' else None)
        entries,_=retained_series(inputs)
        cache={}
        kinds=getattr(settings,'DIAGNOSTIC_PLOT_KINDS',('traceplot','acf','histogram','density'))
        for entry in entries:
            if entry['kind']=='time_seconds' and not getattr(settings,'SAVE_TIMING_PLOTS',True):
                continue
            cache[entry['parameter']]=plot_series(folder/'plots',entry,kinds,names=names)
        save_pickle(folder/'plot_values.pkl',cache)
    if tables:
        _,chain_rows,details,methods,labels=build_parameter_timing_diagnostics(inputs,
            ci=settings.DIAGNOSTIC_TABLE_CI,alpha=settings.DIAGNOSTIC_STATIONARITY_ALPHA,
            rscript=settings.DIAGNOSTIC_RSCRIPT)
        methods['projection_shape']='selected unique entries of the p-by-p W W^T projection; full W samples are saved'
        methods['projection_rows']=getattr(settings,'DIAGNOSTIC_PROJECTION_ROWS',None)
        methods['projection_columns']=getattr(settings,'DIAGNOSTIC_PROJECTION_COLUMNS',None)
        methods['pdf_font_size']=11
        methods['plot_font_size']=getattr(settings,'DIAGNOSTIC_FONT_SIZE',26)
        save_pickle(folder/'table'/'table_values.pkl',{'chains':chain_rows,'details':details,'methods':methods})
        headers={'Parameter':r'$\hat{\Xi}$','R_hat':r'$\hat{R}$','n_eff':r'$n_{\mathrm{eff}}$'}
        for chain,rows in chain_rows.items():
            formatted=[{**row,'Parameter':ALGORITHM_LABELS.get(row['Parameter'],labels.get(row['Parameter'],row['Parameter']))} for row in rows]
            save_csv(folder/'table'/f'summary_chain{chain}.csv',formatted,TABLE_COLUMNS)
            table_pdf(folder/'table'/f'summary_chain{chain}.pdf',formatted,TABLE_COLUMNS,labels=headers)
            table_tex(folder/'table'/f'summary_chain{chain}.tex',formatted,TABLE_COLUMNS,labels=headers)
        save_json(folder/'table'/'diagnostic_methods.json',methods)
