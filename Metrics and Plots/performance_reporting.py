"""Plain tables and figures from the saved metric values."""
from pathlib import Path
import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from release_io import save_csv, save_pickle

COLORS = ('black','blue','red','purple','orange','green')
FONT_SIZE = 26
METRICS = ['TC(mins)','RMSPE','NSME','CRPS','MLPPD','CP','ALCI','Score','JointLPD','BIC']
PLOT_METRICS = ['RMSPE','MLPPD','CRPS']


def table_pdf(path, rows, columns, *, labels=None):
    """A table only: no case/training headings, captions, or method inscriptions."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    labels = labels or {}
    cells = []
    for row in rows:
        values = []
        for key in columns:
            value = row.get(key,'')
            if isinstance(value,(int,np.integer)):
                value = str(value)
            elif isinstance(value,(float,np.floating)):
                value = ('N/A' if not math.isfinite(value) else
                         f'{value:.3e}' if value != 0 and abs(value)<.001 else f'{value:.5f}')
            values.append(str(value))
        cells.append(values)
    chunks=[cells[start:start+30] for start in range(0,len(cells),30)] or [[]]
    def figure(chunk):
        fig=Figure(figsize=(max(12,1.75*len(columns)),max(3,1+.45*len(chunk))))
        FigureCanvasAgg(fig)
        ax=fig.subplots();ax.axis('off')
        widths=([.24,.05]+[.71/(len(columns)-2)]*(len(columns)-2)
                if columns[:2]==['Model','Chain'] else None)
        table=ax.table(cellText=chunk,colLabels=[labels.get(key,key) for key in columns],
                       cellLoc='center',loc='center',colWidths=widths)
        table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.7)
        for (r,c),cell in table.get_celld().items():
            if r==0:
                cell.set_facecolor('#e4eef7');cell.get_text().set_weight('bold')
        return fig
    if len(chunks)==1:
        fig=figure(chunks[0]);fig.savefig(path,bbox_inches='tight',format='pdf');fig.clear()
    else:
        with PdfPages(path) as pages:
            for chunk in chunks:
                fig=figure(chunk);pages.savefig(fig,bbox_inches='tight');fig.clear()
    return path


def table_tex(path, rows, columns, *, labels=None):
    labels=labels or {}
    def escape(value):
        value=str(value)
        if value.startswith('$') and value.endswith('$'):return value
        for old,new in (('\\',r'\textbackslash{}'),('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')):
            value=value.replace(old,new)
        return value
    spec='|'.join(['l']+['c']*(len(columns)-1))
    header=[r'\hline',' & '.join(escape(labels.get(key,key)) for key in columns)+r' \\',r'\hline']
    if len(rows)>30:
        lines=[r'% Requires \usepackage{longtable}',r'\begin{longtable}{'+spec+'}',*header,
               r'\endfirsthead',*header,r'\endhead']
    else:
        lines=[r'\begin{table}',r'\centering',r'\begin{tabular}{'+spec+'}',*header]
    lines += [' & '.join(escape(row.get(key,'')) for key in columns)+r' \\' for row in rows]
    lines += ([r'\hline',r'\end{longtable}'] if len(rows)>30 else
              [r'\hline',r'\end{tabular}',r'\end{table}'])
    Path(path).write_text('\n'.join(lines)+'\n')


def metric_rows(model, records):
    return [{'Model':model,'Chain':record['chain'],**record['metrics']} for record in records]


def save_table(folder, rows, *, write_pdf=True, stem='metrics'):
    folder=Path(folder)
    columns=['Model','Chain',*METRICS]
    save_pickle(folder/f'{stem}_values.pkl',rows)
    save_csv(folder/f'{stem}.csv',rows,columns)
    if write_pdf:
        import bdr_settings as settings
        level=100*getattr(settings,'PERFORMANCE_INTERVAL',.95)
        table_pdf(folder/f'{stem}.pdf',rows,columns,labels={'ALCI':f'ALCI ({level:g}%)'})


def metric_plots(folder, records, *, draw_level=False, names):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for metric in PLOT_METRICS:
        fig=Figure(figsize=(12,7.5));FigureCanvasAgg(fig);ax=fig.subplots()
        ids=[record['chain'] for record in records]
        colors=[COLORS[(number-1)%len(COLORS)] for number in ids]
        if draw_level:
            arrays=[record['samples'][metric] for record in records]
            box=ax.boxplot(arrays,patch_artist=True,medianprops={'color':'black'})
            for index,(patch,color) in enumerate(zip(box['boxes'],colors)):
                patch.set_facecolor(color);patch.set_edgecolor(color);patch.set_alpha(.4)
                for line in box['whiskers'][2*index:2*index+2]+box['caps'][2*index:2*index+2]:
                    line.set_color(color)
                box['fliers'][index].set_markeredgecolor(color)
            ax.set_xticks(np.arange(1,len(ids)+1))
        else:
            # Marginal/Gaussian methods give one value per chain, not a draw distribution.
            for i,(record,color) in enumerate(zip(records,colors),1):
                ax.scatter([i],[record['metrics'][metric]],color=color,s=90)
            ax.set_xticks(np.arange(1,len(ids)+1))
        ax.set_xticklabels([f'Chain {number}' for number in ids],fontsize=FONT_SIZE)
        ax.set_ylabel(metric,fontsize=FONT_SIZE);ax.tick_params(labelsize=FONT_SIZE)
        ax.yaxis.get_offset_text().set_fontsize(FONT_SIZE)
        ax.grid(axis='y',alpha=.25,linestyle='--')
        fig.tight_layout();fig.savefig(folder/names.metric(metric),bbox_inches='tight');fig.clear()
