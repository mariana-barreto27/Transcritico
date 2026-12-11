"""Paleta Hp-DAC compartilhada pelos graficos do projeto.

Importar este modulo aplica o ciclo de cores. As cores explicitas devem usar
COLORS para manter a mesma identidade entre curvas, pontos e anotacoes.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


COLORS = [
    "#14304A",  # deep navy
    "#6C8FA8",  # steel blue
    "#8C3A26",  # rust: destaque
    "#B4C0C8",  # pale steel
    "#2C3E4C",  # slate
    "#A39A6B",  # olive
    "#767676",  # mid grey
    "#000000",  # black
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINESTYLES = [
    "-", "--", "-.", ":", (0, (5, 1, 1, 1)),
    (0, (3, 1, 3, 1)), (0, (1, 1)), (0, (7, 2)),
]
MM = 1 / 25.4

mpl.rcParams.update({
    "axes.prop_cycle": mpl.cycler(color=COLORS),
    "image.cmap": "cividis",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_figure(fig: Figure, path: Path) -> None:
    """Exporta a mesma figura como PNG de 600 dpi e PDF vetorial."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
