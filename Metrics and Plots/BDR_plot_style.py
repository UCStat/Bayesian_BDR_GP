"""Shared presentation for saved diagnostics, predictions and metric plots."""

from pathlib import Path
from run_artifacts import artifact_path
from BDR_parameter_labels import clean_parameter_axis_label

FONT_SIZE = 26
CHAIN_COLORS = ('red', 'blue', 'black', 'green', 'purple', 'orange', 'cyan', 'magenta')


def apply_figure_style(fig):
    """Style axes locally, preserving values, scales and custom legend handles."""
    axes = [ax for ax in fig.axes if ax.axison and not ax.tables]
    if not axes:
        return fig  # Tabular reports have their own typography.
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    fig.set_layout_engine(None)
    # Reserve room for 26-point labels and legends in every subplot cell.
    nrows = max((ax.get_subplotspec().get_gridspec().nrows
                 for ax in axes if ax.get_subplotspec() is not None), default=1)
    ncols = max((ax.get_subplotspec().get_gridspec().ncols
                 for ax in axes if ax.get_subplotspec() is not None), default=1)
    width, height = fig.get_size_inches()
    fig.set_size_inches(max(width, 10*ncols), max(height, 7.5*nrows))
    for ax in axes:
        ax.set_xlabel(clean_parameter_axis_label(ax.get_xlabel()))
        ax.set_ylabel(clean_parameter_axis_label(ax.get_ylabel()))
        ax.set_title('')
        ax.set_title('', loc='left')
        ax.set_title('', loc='right')
        ax.xaxis.label.set_fontsize(FONT_SIZE)
        ax.yaxis.label.set_fontsize(FONT_SIZE)
        ax.xaxis.labelpad = 10
        ax.yaxis.labelpad = 12
        ax.tick_params(axis='both', which='both', labelsize=FONT_SIZE)
        ax.xaxis.get_offset_text().set_fontsize(FONT_SIZE)
        ax.yaxis.get_offset_text().set_fontsize(FONT_SIZE)
        legend = ax.get_legend()
        if legend is not None:
            handles = getattr(legend, 'legend_handles', None)
            if handles is None:
                handles = legend.legendHandles
            labels = [text.get_text() for text in legend.get_texts()]
            label_colors = [text.get_color() for text in legend.get_texts()]
            styled_legend = ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, -.28),
                                     ncol=max(1, len(labels)), fontsize=FONT_SIZE, frameon=False,
                                     borderaxespad=0, columnspacing=1., handlelength=1.4)
            for text, color in zip(styled_legend.get_texts(), label_colors):
                text.set_color(color)
    fig.subplots_adjust(left=.15/ncols, right=.97, top=.97,
                        bottom=.34/nrows, hspace=.9, wspace=.45)
    return fig


def save_figure(fig, save_path=None, *, dpi=300):
    """Apply the same style and save both a high-resolution PNG and vector PDF."""
    apply_figure_style(fig)
    if save_path is not None:
        path = artifact_path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ('.png', '.pdf'):
            fig.savefig(path.with_suffix(suffix), dpi=dpi, bbox_inches='tight',
                        pad_inches=.12, facecolor='white')
    return fig
