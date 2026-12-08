"""Save each completed chain before any predictive reporting starts."""
from pathlib import Path
import time

from release_io import save_pickle


def complete_chain(sampler, samples, chain_id, started):
    samples={key:value for key,value in samples.items() if key not in ('Z','X_selected')}
    if getattr(sampler,'variant',None)=='No_W' and 'column_indices' not in samples:
        import numpy as np
        samples['column_indices']=np.arange(sampler.input_dimension)
    sampler.chains_samples.append(samples)
    sampler.computation_times.append(time.perf_counter()-started)
    directory = getattr(sampler, 'checkpoint_dir', None)
    if directory is not None:
        directory = Path(directory)
        save_pickle(directory/'samples'/f'parameters_chain{chain_id}.pkl', samples)
        save_pickle(directory/'time'/f'timing_chain{chain_id}.pkl', sampler.chains_timing[-1])
    count=len(sampler.chains_timing[-1]['retained']['iteration'])
    print(f'  Chain {chain_id} sampled; {count} retained draws.', flush=True)


def sampling_result(sampler):
    return {'chains_samples':sampler.chains_samples, 'chains_timing':sampler.chains_timing,
            'computation_times':sampler.computation_times, 'chains_metrics':[],
            'metrics_summary':{}, 'convergence':{}, 'variant':getattr(sampler,'variant','full')}
