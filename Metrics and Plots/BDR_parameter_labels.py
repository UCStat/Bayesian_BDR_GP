"""Shared mathematical labels for parameters and their sampling durations."""

ALIASES = {'tau2':'tau2_y', 'g':'g_y', 'theta_D':'theta_y',
           'theta_D_y':'theta_y', 'theta_D_q':'theta_q', 'theta_D_r':'theta_r',
           'lambda':'Lambda', 'WWT':'WW^T'}


def parameter_symbol(parameter, component=None):
    """MathText without dollar delimiters; component indices are one-based.

    Output-layer g/tau2 have no y subscript. Latent q/r subscripts and all
    theta layer subscripts remain so deeper models are distinguishable.
    """
    parameter = ALIASES.get(parameter,parameter)
    indices = [] if component is None else ([component] if isinstance(component,int) else list(component))
    if parameter in ('W','M','V','Q','R','WW^T'):
        symbol = (r'(\hat{W}\hat{W}^{\mathsf{T}})' if parameter=='WW^T'
                  else r'\hat{'+parameter+'}')
        return symbol+('['+','.join(map(str,indices))+']' if indices else '')
    if parameter=='Lambda':
        symbol,subscripts = r'\hat{\lambda}',[]
    elif parameter in ('g_y','g_q','g_r','tau2_y','tau2_q','tau2_r','theta_y','theta_q','theta_r'):
        base,layer = parameter.rsplit('_',1)
        symbol = {'g':r'\hat{g}', 'tau2':r'\hat{\tau}^{2}', 'theta':r'\hat{\theta}'}[base]
        subscripts = [layer] if layer!='y' or base=='theta' else []
    else:
        return None
    subscripts += list(map(str,indices))
    return symbol+('_{'+','.join(subscripts)+'}' if subscripts else '')


def parameter_axis_label(parameter, component=None):
    symbol = parameter_symbol(parameter,component)
    if symbol is not None:
        return '$'+symbol+'$'
    indices = [] if component is None else list(component)
    return parameter+('['+','.join(map(str,indices))+']' if indices else '')


def parameter_timing_label(parameter, *, units=True, axis=False):
    """Plot wording when axis=True; compact mathematical labels for tables."""
    if parameter=='parameter_total':
        text = 'Overall sampling time'
    elif parameter=='iteration_wall':
        text = 'Iteration wall time'
    else:
        symbol = (r'(\hat{\tau}^{2},\hat{g},\hat{\theta}_{y})' if parameter=='joint_y'
                  else parameter_symbol(parameter))
        if symbol is None:
            raise ValueError(f'Unknown timed parameter: {parameter}')
        text = ('$'+symbol+'$ sampling time' if axis
                else r'$\mathrm{Time}_{'+symbol+'}$')
    return text+((' (sec)' if axis else ' (s)') if units else '')


def clean_parameter_axis_label(label):
    """Also normalize known legacy labels passed directly to plot functions."""
    if label in ('g_y','tau2_y','g','tau2'):
        return parameter_axis_label(label)
    for old,new in ((r'\hat{g}_{y}',r'\hat{g}'),(r'\hat{g}_y',r'\hat{g}'),
                    (r'\hat{\tau}^{2}_{y}',r'\hat{\tau}^{2}'),
                    (r'\hat{\tau}^{2}_y',r'\hat{\tau}^{2}'),
                    (r'\hat{\tau}^2_{y}',r'\hat{\tau}^{2}'),
                    (r'\hat{\tau}^2_y',r'\hat{\tau}^{2}')):
        label = label.replace(old,new)
    return label
