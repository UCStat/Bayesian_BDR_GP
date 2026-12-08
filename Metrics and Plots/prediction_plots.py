"""Actual versus Predicted plots from the shared saved pointwise values."""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def write_prediction_plots(folder, values, *, enabled=True):
    if not enabled:
        return
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for method,chains in values.items():
        for record in chains:
            points=record['points']
            actual=np.asarray(points['actual'])
            median=np.asarray(points.get('median',points.get('pooled_median')))
            lower,upper=np.asarray(points['lower']),np.asarray(points['upper'])
            fig=Figure(figsize=(9,9));FigureCanvasAgg(fig);ax=fig.subplots()
            ax.errorbar(actual,median,yerr=np.vstack((median-lower,upper-median)),
                        fmt='o',color='blue',ecolor='blue',capsize=2,alpha=.8)
            lo=float(min(actual.min(),lower.min()));hi=float(max(actual.max(),upper.max()))
            padding=.03*(hi-lo if hi>lo else 1)
            ax.plot([lo-padding,hi+padding],[lo-padding,hi+padding],':',color='orange',linewidth=2)
            ax.set_xlabel('Actual',fontsize=26);ax.set_ylabel('Predicted',fontsize=26)
            ax.tick_params(labelsize=26)
            for axis in (ax.xaxis,ax.yaxis):axis.get_offset_text().set_fontsize(26)
            fig.tight_layout()
            fig.savefig(folder/f"{method}_chain{record['chain']}.pdf",bbox_inches='tight');fig.clear()
