from pathlib import Path
from matplotlib.figure import Figure

def export_figure(
        fig: Figure,
        filename: str,
        directory: str = 'reports/figures',
        dpi: int = 150
) -> Path:
    '''
    Export a Matplotlib figure to the project's
    analytical reports diretory.
    '''

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    filepath = directory / f'{filename}.png'

    fig.savefig(
        filepath,
        dpi=dpi,
        bbox_inches='tight',
        facecolor='white'
    )

    return filepath