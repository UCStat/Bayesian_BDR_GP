"""Scientific notation for the small prediction errors in application results."""
import math

from matplotlib.ticker import ScalarFormatter


SCIENTIFIC_POWERS = {
    ('casepde', metric): -4 for metric in ('rmspe', 'crps', 'alci')
}
TARGET_SCIENTIFIC_POWERS = {
    ('caseOnera', 'drag', metric): -3 for metric in ('rmspe', 'crps', 'alci')
}


def scientific_power(case, metric, target=''):
    return TARGET_SCIENTIFIC_POWERS.get(
        (case, target, metric.lower()), SCIENTIFIC_POWERS.get((case, metric.lower())))


def format_scientific(value, decimal_places=2):
    """Render a numeric value as math text; CSV values remain numeric."""
    number = float(value)
    if not math.isfinite(number):
        return '\N{EM DASH}'
    if number == 0:
        return '$0$'
    coefficient, exponent = format(number, f'.{decimal_places}e').split('e')
    return rf'${coefficient} \times 10^{{{int(exponent)}}}$'


def apply_scientific_axis(axis, power, font_size=26):
    """Show the multiplier above the y-axis without changing the data."""
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((power, power))
    axis.yaxis.set_major_formatter(formatter)
    axis.yaxis.set_offset_position('left')
    axis.yaxis.get_offset_text().set_fontsize(font_size)
