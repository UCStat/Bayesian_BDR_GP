"""Compare completed models using saved Metric_replicate draw values.

Run directly to combine separately completed batches. The simulation and
application runners also call generate_batch_comparisons after a batch ends.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT/'Core'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import bdr_settings as settings
from release_io import save_csv, save_json, save_pickle
from results_formatting import apply_scientific_axis, scientific_power
from run_artifacts import find_artifact, CASE_PREFIXES as PREFIXES, case_study as case_for, metric_plot_stem

METRICS = ('RMSPE', 'MLPPD', 'CRPS')
LAYERS = (1, 2, 3)
# Exact colors and method order used by the earlier Results_plot scripts.
LAYER_COLORS = {1: 'skyblue', 2: 'salmon', 3: 'lightgreen'}
SINGLE_COLORS = {'RMSPE': 'skyblue', 'MLPPD': 'orange', 'CRPS': 'salmon'}
LAYER_NAMES = {1: 'Standard GP', 2: '2-layer DGP', 3: '3-layer DGP'}
VARIANTS = ('full', 'No_W_Selective', 'No_W', 'W_Known')
SUFFIXES = {'full': 'BDR', 'No_W_Selective': 'W/o', 'No_W': 'W/o (all)', 'W_Known': 'Oracle'}
KERNEL_TAGS = {'isotropic_squared_exponential': 'isoSE', 'separable_squared_exponential': 'sepSE',
               'isotropic_matern32': 'isoM32', 'separable_matern32': 'sepM32'}


def canonical_case(value):
    for case in PREFIXES:
        if value.lower() == case.lower():
            return case
    raise ValueError(f'Unknown case {value!r}; choose from {", ".join(PREFIXES)}.')


def variant_name(value):
    value = 'full' if value is None else value
    found = next((name for name in VARIANTS if name.lower() == value.lower()), None)
    if found is None:
        raise ValueError(f'Unsupported variant: {value}.')
    return found


def positive(value):
    result = int(value)
    if isinstance(value, bool) or result < 1 or float(value) != result:
        raise ValueError('Expected a positive integer.')
    return result


def read_pickle(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def data_identity(data):
    """Keep different train/test splits separate, even when their counts match."""
    digest = hashlib.sha256()
    for key in ('X_train', 'X_test', 'y_train', 'y_test'):
        values = np.asarray(data[key], dtype='<f8')
        if key.startswith('y_'):
            values = values.reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError('Saved training/test data contain nonfinite values.')
        digest.update(key.encode());digest.update(str(values.shape).encode())
        digest.update(values.tobytes(order='C'))
    return digest.hexdigest()


@dataclass(frozen=True)
class SavedRun:
    directory: Path
    metrics_file: Path
    case: str
    target: str
    train: int
    total: int
    inputs: int
    dimension: int
    layer: int
    variant: str
    seed: int
    kernel: str
    standardize_x: bool
    standardize_y: bool
    data_hash: str
    timestamp: float

    @property
    def method(self):
        return self.variant, self.dimension

    @property
    def cell(self):
        return (*self.method, self.layer)

    @property
    def cohort(self):
        return (self.case, self.target, self.train, self.total, self.seed, self.kernel,
                self.standardize_x, self.standardize_y, self.data_hash)


def load_run(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('postprocessing_complete') is not True or any(directory.glob('error*.json')):
        raise ValueError('Model postprocessing is incomplete or failed.')
    metadata = json.loads(find_artifact(directory/'config_used.json').read_text())
    case, target = case_for(metadata)
    data = read_pickle(directory/'data.pkl')
    train, test = len(data['y_train']), len(data['y_test'])
    p = int(np.asarray(data['X_train']).shape[1])
    if train < 1 or test < 1:
        raise ValueError('Empty training/test data.')
    variant = variant_name(metadata.get('variant'))
    dimension = p if variant == 'No_W' else positive(metadata.get('posterior_D', metadata.get('D')))
    layer = positive(metadata['layer'])
    if layer not in LAYERS:
        raise ValueError('Only layers 1, 2, 3 are supported.')
    source = directory/'Metric_replicate'/'metrics_values.pkl'
    if not source.is_file():
        raise ValueError('Metric_replicate/metrics_values.pkl is missing.')
    timestamp = source.stat().st_mtime
    for parent in directory.parents:
        match = re.fullmatch(r'(\d{8}T\d{6}Z)(?:_run\d+)?', parent.name)
        if match:
            timestamp = datetime.strptime(match[1], '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc).timestamp()
            break
    return SavedRun(directory, source, case, target, train, train+test, p, dimension, layer, variant,
                    int(metadata.get('seed', 0)), metadata['kernel_type'],
                    bool(metadata.get('standardize_x', False)), bool(metadata.get('standardize_y', False)),
                    data_identity(data), timestamp)


def discover_runs(roots):
    """Stop at model folders; do not descend into parameter/prediction figures."""
    runs, excluded, seen = [], [], set()
    stack = [Path(root).resolve() for root in roots]
    while stack:
        directory = stack.pop()
        if directory in seen or not directory.is_dir():
            continue
        seen.add(directory)
        if (directory/'Metric_replicate'/'metrics_values.pkl').is_file():
            try:
                runs.append(load_run(directory))
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                excluded.append({'directory': str(directory), 'reason': str(exc)})
            continue
        stack.extend(path for path in directory.iterdir() if path.is_dir() and not path.is_symlink()
                     and not path.name.startswith('.') and path.name not in
                     ('plots', 'plot', 'samples', 'predictive', 'time', 'table', 'retained_traceplots'))
    return runs, excluded


def parse_variant_dimensions(entries):
    result = {}
    for entry in entries or ():
        name, text = entry.split('=', 1)
        name = variant_name(name)
        if name in result:
            raise ValueError(f'Repeated variant dimension entry: {name}.')
        result[name] = tuple(dict.fromkeys(positive(part) for part in text.split(',')))
    return result


def selected_methods(runs, *, dimensions=None, variants=None, variant_dimensions=None):
    """Manual mode combines available methods, independent of the last batch selection."""
    run = runs[0]
    application = run.case in ('caseOnera', 'casepde')
    mapping = parse_variant_dimensions(variant_dimensions)
    available = defaultdict(set)
    for candidate in runs:
        available[candidate.variant].add(candidate.dimension)
    names = variants if variants is not None else set(available)|set(mapping)
    methods = set()
    for name in names:
        name = variant_name(name)
        dims = dimensions if dimensions is not None else sorted(available.get(name, ())) or settings.POSTERIOR_DIMENSIONS
        for dimension in mapping.get(name, dims):
            dimension = run.inputs if name == 'No_W' else positive(dimension)
            if name == 'W_Known' and (application or dimension != (1 if run.case.endswith('a') else 2)):
                continue
            methods.add((name, dimension))
    if not methods:
        raise ValueError('No valid methods selected for the comparison.')
    return methods


def method_label(method):
    variant, dimension = method
    return f'{dimension}-{SUFFIXES[variant]}'


def method_order(method):
    return VARIANTS.index(method[0]), method[1]


def comparison_directory(output, run, methods, chain):
    # Keep target, actual training size, dataset, kernel and selection distinct.
    directory = Path(output)/run.case
    if run.target:
        directory /= re.sub(r'[^A-Za-z0-9_-]+', '_', run.target)
    kernel = KERNEL_TAGS.get(run.kernel, run.kernel)
    cohort = f'seed{run.seed}_{kernel}_x{int(run.standardize_x)}y{int(run.standardize_y)}_{run.data_hash[:8]}'
    tags = []
    for variant in VARIANTS:
        dims = sorted(d for v, d in methods if v == variant)
        if dims:
            tags.append({'full': 'BDR', 'No_W_Selective': 'Wo', 'No_W': 'All', 'W_Known': 'Oracle'}[variant]
                        +'-'.join(map(str, dims)))
    return directory/f'n{run.train}'/cohort/'_'.join(tags)/f'chain{chain}'


def draw_comparison(values, methods, path, metric, *, layer=None, dpi=300, scientific_exponent=None):
    layers = (layer,) if layer is not None else LAYERS
    fig = Figure(figsize=(max(12 if layer else 14, 1.8*len(methods)), 7.5));FigureCanvasAgg(fig)
    ax = fig.subplots();arrays, positions, colors = [], [], []
    for index, method in enumerate(methods):
        for offset, depth in enumerate(layers):
            arrays.append(values[metric][method_label(method)][depth])
            positions.append(index*4+(offset-(len(layers)-1)/2)*.6)
            colors.append(SINGLE_COLORS[metric] if layer else LAYER_COLORS[depth])
    boxes = ax.boxplot(arrays, positions=positions, widths=.5, patch_artist=True, medianprops={'color': 'black'})
    for box, color in zip(boxes['boxes'], colors):
        box.set_facecolor(color);box.set_edgecolor('black')
    ax.set_xticks(np.arange(len(methods))*4)
    ax.set_xticklabels([method_label(method) for method in methods], fontsize=26)
    ax.set_xlabel('Method', fontsize=26);ax.set_ylabel(metric, fontsize=26)
    ax.tick_params(labelsize=26);ax.yaxis.get_offset_text().set_fontsize(26)
    if scientific_exponent is not None:
        apply_scientific_axis(ax, scientific_exponent)
    ax.grid(axis='both', linestyle='--', alpha=.7)
    if layer is None:
        handles = [Line2D([0], [0], color=LAYER_COLORS[depth], lw=10, label=LAYER_NAMES[depth]) for depth in LAYERS]
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.28), ncol=3,
                  fontsize=26, frameon=False, columnspacing=1., handlelength=1.4)
    fig.subplots_adjust(left=.15, right=.97, top=.97, bottom=.34)
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(extension), dpi=dpi, bbox_inches='tight', pad_inches=.12, facecolor='white')
    fig.clear()


def generate_comparison(runs, methods, *, chain, output, dpi=300, excluded=()):
    """Write figures only when all selected methods have all three layers."""
    representative = runs[0]
    if any(run.cohort != representative.cohort for run in runs):
        raise ValueError('A comparison cannot mix cases, targets, datasets, kernels or preprocessing.')
    methods = sorted(methods, key=method_order)
    folder = comparison_directory(output, representative, methods, chain)
    chosen = {}
    for run in sorted(runs, key=lambda item: (item.timestamp, str(item.directory))):
        if run.method in methods:
            chosen[run.cell] = run
    expected = {(variant, dimension, depth) for variant, dimension in methods for depth in LAYERS}
    missing = sorted(expected-set(chosen), key=str)
    report = {'output_dir': str(folder), 'case': representative.case, 'target': representative.target, 'n_train': representative.train,
              'n_total': representative.total, 'seed': representative.seed, 'kernel': representative.kernel,
              'data_hash': representative.data_hash, 'chain': chain, 'source': 'Metric_replicate/metrics_values.pkl',
              'methods': [method_label(method) for method in methods], 'required_layers': list(LAYERS),
              'missing_models': [dict(variant=v, dimension=d, layer=l) for v, d, l in missing],
              'excluded_sources': list(excluded), 'status': 'pending', 'files': [],
              'source_selection': 'latest completed run per selected method/layer within this dataset and kernel'}
    values = {metric: {method_label(method): {} for method in methods} for metric in METRICS}
    sources = []
    if not missing:
        for cell in sorted(expected, key=str):
            run = chosen[cell]
            try:
                records = read_pickle(run.metrics_file)
                matching = [record for record in records if record['chain'] == chain]
                if len(matching) != 1:
                    raise ValueError(f'Expected exactly one saved record for chain {chain}.')
                selected = matching[0]['samples']
                lengths = set()
                for metric in METRICS:
                    array = np.asarray(selected[metric], dtype=float)
                    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
                        raise ValueError(f'{metric} must contain finite retained draw values.')
                    values[metric][method_label(run.method)][run.layer] = array.copy();lengths.add(len(array))
                if len(lengths) != 1:
                    raise ValueError('Metric arrays have different retained draw counts.')
                sources.append({'method': method_label(run.method), 'variant': run.variant, 'dimension': run.dimension,
                                'layer': run.layer, 'chain': chain, 'n_train': run.train,
                                'retained_draws': lengths.pop(), 'metrics_file': str(run.metrics_file)})
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                report.setdefault('source_errors', []).append({'directory': str(run.directory), 'reason': str(exc)})
    if missing or report.get('source_errors'):
        save_json(folder/'status.json', report)
        print(f'Results_Plot pending: {representative.case} {representative.target} n_train={representative.train}; '
              f'{len(missing)} missing model/layer cells, {len(report.get("source_errors", []))} source errors.', flush=True)
        return report
    for metric in METRICS:
        for depth in (*LAYERS, None):
            path = folder/'plot'/metric_plot_stem(representative.case,representative.target,
                                                  metric,representative.train,layer=depth)
            draw_comparison(values, methods, path, metric, layer=depth, dpi=dpi,
                            scientific_exponent=scientific_power(representative.case, metric, representative.target))
            report['files'].extend(str(path.with_suffix(ext).relative_to(folder)) for ext in ('.pdf', '.png'))
    save_pickle(folder/'plot_values.pkl', {'values': values, 'sources': sources, 'chain': chain})
    save_csv(folder/'sources.csv', sources,
             ['method', 'variant', 'dimension', 'layer', 'chain', 'n_train', 'retained_draws', 'metrics_file'])
    report.update(status='complete', sources=sources,
                  layer_colors=LAYER_COLORS, single_layer_colors=SINGLE_COLORS, layer_names=LAYER_NAMES)
    save_json(folder/'status.json', report)
    print(f'Results_Plot saved: {folder}', flush=True)
    return report


def generate_batch_comparisons(jobs, rows):
    """Automatic mode uses this batch only; partial batches wait for manual mode."""
    if not getattr(settings, 'RESULTS_PLOT_AUTO', True):
        return []
    chain = positive(getattr(settings, 'RESULTS_PLOT_CHAIN', 1))
    output = getattr(settings, 'RESULTS_PLOT_OUTPUT_DIR', ROOT/'Results_Plot')
    expectations = defaultdict(set);candidates = defaultdict(list);errors = []
    successful = {str(Path(row['output_dir']).resolve()) for row in rows if row.get('status') == 'ok'}
    for job in jobs:
        if job.get('skip_reason'):
            continue
        case, target = case_for(job['selection'])
        variant = variant_name(job['selection'].get('variant'))
        dimension = positive(job['selection']['posterior_D'])
        expectations[(case, target)].add((variant, dimension))
        path = str(Path(job['output_dir']).resolve())
        if path in successful:
            try:
                run = load_run(path);candidates[run.cohort].append(run)
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                errors.append({'directory': path, 'reason': str(exc)})
    reports = []
    for runs in candidates.values():
        run = runs[0];methods = expectations[(run.case, run.target)]
        if any(variant == 'No_W' for variant, _ in methods):
            methods = {(variant, run.inputs if variant == 'No_W' else d) for variant, d in methods}
        reports.append(generate_comparison(runs, methods, chain=chain, output=output, excluded=errors))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs='+', default=['all'], help='case1a, case1b, case2a, case2b, caseOnera, casepde, or all.')
    parser.add_argument('--training-size', nargs='+', type=positive, help='Actual saved training counts, e.g. 280 480.')
    parser.add_argument('--target', nargs='+', help='Application targets, e.g. lift drag or Y_1 Y_2.')
    parser.add_argument('--chain', type=positive, default=getattr(settings, 'RESULTS_PLOT_CHAIN', 1))
    parser.add_argument('--dimensions', nargs='+', type=positive, help='Requested fitted dimensions; defaults to the available saved dimensions.')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, help='Defaults to all available saved model variants.')
    parser.add_argument('--variant-dimensions', nargs='+', help='Overrides, e.g. full=1,2,3 No_W_Selective=1,10 W_Known=1.')
    parser.add_argument('--roots', nargs='+', type=Path, default=[settings.SIMULATION_OUTPUT_DIR, settings.APPLICATION_OUTPUT_DIR])
    parser.add_argument('--output-dir', type=Path, default=getattr(settings, 'RESULTS_PLOT_OUTPUT_DIR', ROOT/'Results_Plot'))
    parser.add_argument('--seed', type=int, help='Optional saved-run seed filter.')
    parser.add_argument('--kernel', help='Optional exact saved kernel name filter.')
    parser.add_argument('--dpi', type=positive, default=300)
    args = parser.parse_args(argv)
    try:
        cases = set(PREFIXES) if 'all' in args.case else {canonical_case(value) for value in args.case}
        runs, excluded = discover_runs(args.roots)
        groups = defaultdict(list)
        for run in runs:
            if (run.case not in cases or args.training_size and run.train not in args.training_size
                    or args.target and run.target not in args.target or args.seed is not None and run.seed != args.seed
                    or args.kernel and run.kernel != args.kernel):
                continue
            groups[run.cohort].append(run)
        if not groups:
            print('No matching completed Metric_replicate results found. Check --case, --training-size, --target and --roots.')
            for record in excluded:
                print(f"Excluded {record['directory']}: {record['reason']}")
            return 1
        for group in groups.values():
            methods = selected_methods(group, dimensions=args.dimensions, variants=args.variants,
                                       variant_dimensions=args.variant_dimensions)
            generate_comparison(group, methods, chain=args.chain, output=args.output_dir, dpi=args.dpi, excluded=excluded)
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
