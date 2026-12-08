"""One run identifier shared by model folders, saved files and plot readers."""

from pathlib import Path
from dataclasses import dataclass
import re


RUN_NAME = re.compile(r'^(simulation|application)_(?!batch_).+_postD\d+_L\d+(?:_.*)?$')
CASE_PREFIXES = {'case1a': 'c1a', 'case1b': 'c1b', 'case2a': 'c2a', 'case2b': 'c2b',
                 'caseOnera': 'conera', 'casepde': 'cpde'}


def case_study(metadata):
    """Identify the data-generating case separately from the fitted dimension."""
    if metadata.get('run_mode') == 'simulation' or metadata.get('data_case'):
        name, dimension = metadata.get('data_case'), int(metadata.get('data_dim', 0))
        if name not in ('case1', 'case2') or dimension not in (1, 2):
            raise ValueError('Plot names require a supported simulation case and data dimension.')
        return name+('a' if dimension == 1 else 'b'), ''
    application = metadata.get('application')
    if application not in ('onera', 'elliptical_pde') or not metadata.get('target'):
        raise ValueError('Plot names require an application and target.')
    return ('caseOnera' if application == 'onera' else 'casepde'), str(metadata['target'])


def case_plot_prefix(case, target=''):
    prefix = CASE_PREFIXES[case]
    if case in ('caseOnera', 'casepde'):
        target = re.sub(r'[^A-Za-z0-9_-]+', '_', str(target)).strip('_')
        if not target:
            raise ValueError('Application plot names require a target.')
        prefix += '_'+target
    return prefix


def metric_plot_stem(case, target, metric, n_train, *, layer=None):
    name = 'rmse' if metric.lower() in ('rmspe', 'rmse') else metric.lower()
    stem = f'{case_plot_prefix(case, target)}_{name}_{n_train}'
    return stem+(f'_l{layer}' if layer is not None else '')


def parameter_plot_token(parameter):
    """Convert stored parameter/update names to readable, unique filename tokens."""
    if parameter in ('Overall time', 'parameter_total'):
        return 'overall_sampling_time'
    if parameter == 'Iteration wall time':
        return 'iteration_wall_time'
    if parameter.startswith('Time_'):
        base = parameter[5:]
        return 'lambda_time' if base.lower() == 'lambda' else parameter_plot_token(base)+'_sampling_time'
    base, separator, indices = parameter.partition('[')
    aliases = {'g_y': 'g', 'tau2_y': 'tau2', 'theta_D_y': 'theta_y',
               'theta_D_q': 'theta_q', 'theta_D_r': 'theta_r',
               'WW^T': 'WWT', 'WW_T': 'WWT', 'Lambda': 'lambda'}
    base = aliases.get(base, base)
    suffix = '_'+indices.rstrip(']') if separator else ''
    return re.sub(r'[^A-Za-z0-9]+', '_', base+suffix).strip('_')


def parameter_plot_directory(parameter, kind):
    return 'sampling_time' if kind == 'time_seconds' else parameter_plot_token(parameter.split('[', 1)[0])


@dataclass(frozen=True)
class PlotNames:
    """Plot filenames use actual saved training rows, never total/retained counts."""
    case: str
    target: str
    n_train: int
    layer: int
    dimension: int
    variant: str = 'full'

    def __post_init__(self):
        if self.case not in CASE_PREFIXES or self.layer not in (1, 2, 3):
            raise ValueError('Invalid case/layer for plot naming.')
        for value in (self.n_train, self.dimension):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError('Plot training size and fitted dimension must be positive integers.')
        if self.variant not in ('full', 'W_Known', 'No_W_Selective', 'No_W'):
            raise ValueError(f'Unsupported plot variant: {self.variant}.')
        case_plot_prefix(self.case, self.target)

    @classmethod
    def from_config(cls, config, n_train, *, dimension=None):
        case, target = case_study(config)
        return cls(case, target, int(n_train), int(config['layer']),
                   int(config.get('posterior_D', config.get('D')) if dimension is None else dimension),
                   config.get('variant') or 'full')

    @property
    def model(self):
        if self.variant == 'full':
            return (f'GP_BDR_{self.dimension}' if self.layer == 1 else
                    f'DGP_{self.layer}_layer_{self.dimension}')
        variant = {'W_Known': 'Oracle', 'No_W_Selective': 'Wo', 'No_W': 'Wo_All'}[self.variant]
        return (f'GP_{variant}_{self.dimension}' if self.layer == 1 else
                f'DGP_{self.layer}_layer_{variant}_{self.dimension}')

    @property
    def prefix(self):
        return f'{case_plot_prefix(self.case, self.target)}_{self.model}'

    def diagnostic(self, parameter, kind):
        if kind not in ('traceplot', 'acf', 'density', 'histogram'):
            raise ValueError(f'Unsupported diagnostic plot kind: {kind}.')
        return f'{self.prefix}_{parameter_plot_token(parameter)}_{kind}_{self.n_train}.pdf'

    def metric(self, metric):
        name = 'rmse' if metric.lower() in ('rmspe', 'rmse') else metric.lower()
        return f'{self.prefix}_{name}_{self.n_train}.pdf'


def _batch_selection(configurations, mode):
    """Return the same stable selection tokens for either experiment mode."""
    records = list(configurations)
    if not records:
        article = 'An' if mode == 'application' else 'A'
        raise ValueError(f'{article} {mode} batch needs at least one model configuration.')

    def token(value):
        text = format(value, '.12g') if isinstance(value, float) else str(value)
        return re.sub(r'[^A-Za-z0-9_.+-]+', '-', text).strip('-')

    def selected(key, default='unknown', transform=lambda value:value):
        values = {token(transform(record.get(key) if record.get(key) is not None else default))
                  for record in records}
        return '-'.join(sorted(values, key=lambda value:(len(value), value)))

    return selected


def simulation_batch_name(configurations):
    """Short case/dimension/layer/variant/data-size name for a simulation group."""
    selected = _batch_selection(configurations, 'simulation')
    variants = selected('variant','full')
    variant_part = '' if variants == 'full' else '_'+variants
    return (f'simulation_{selected("data_case")}_dataD{selected("data_dim")}'
            f'_postD{selected("posterior_D")}_L{selected("layer")}{variant_part}'
            f'_n{selected("sample_size")}')


def application_batch_name(configurations):
    """Short application/target/dimension/layer/variant/actual-size group name."""
    selected = _batch_selection(configurations, 'application')
    variants = selected('variant', 'full')
    variant_part = '' if variants == 'full' else '_'+variants
    return (f'application_{selected("application")}_{selected("target")}'
            f'_postD{selected("posterior_D")}_L{selected("layer")}{variant_part}'
            f'_n{selected("sample_size")}')


def simulation_run_name(data_case, data_dim, posterior_D, layer, sample_size, variant=None):
    variant_part = f'_{variant}' if variant and variant != 'full' else ''
    return (f'simulation_{data_case}_dataD{data_dim}_postD{posterior_D}'
            f'_L{layer}{variant_part}_n{sample_size}')


def application_run_name(application, target, posterior_D, layer, variant='full', sample_size=None):
    target = re.sub(r'[^A-Za-z0-9_-]+', '_', target)
    variant_part = f'_{variant}' if variant and variant != 'full' else ''
    size_part = f'_n{sample_size}' if sample_size is not None else ''
    return f'application_{application}_{target}_postD{posterior_D}_L{layer}{variant_part}{size_part}'


def run_id_for(path):
    """Find the enclosing model run, including plots in nested parameter folders."""
    path = Path(path)
    for parent in (path, *path.parents):
        # The short outer group can share a model's name. Batch reports inside
        # runs/<timestamp>/ must not inherit that outer name as a model ID.
        if parent.name == 'runs':
            return None
        if RUN_NAME.fullmatch(parent.name):
            return parent.name
    return None


def artifact_path(path):
    """Append the model folder's identifier before a file's actual extension.

    Paths outside identified model runs retain their existing names. This also
    keeps aggregate batch reports and older saved runs usable. Applying this
    function twice does not add the identifier twice.
    """
    path = Path(path)
    run_id = run_id_for(path.parent)
    if not run_id or path.stem == run_id or path.stem.endswith('_'+run_id):
        return path
    return path.with_name(f'{path.stem}_{run_id}{path.suffix}')


def find_artifact(path):
    """Read the new name first, with a fallback for older unsuffixed outputs."""
    path = Path(path)
    named = artifact_path(path)
    return named if named.exists() else path
