from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILY_COLORS = {"qwen3.5": "#2a78d6", "gemma4": "#eb6834", "llama3": "#1baf7a", "gpt-oss": "#4a3aa7"}
FAMILY_MARKERS = {"qwen3.5": "o", "gemma4": "s", "llama3": "^", "gpt-oss": "D"}
FAMILY_NAMES = {"qwen3.5": "Qwen3.5", "gemma4": "Gemma 4", "llama3": "Llama 3.x", "gpt-oss": "gpt-oss"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#8c8b87"


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 5.5,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def save(fig, path) -> None:
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=200)
    plt.close(fig)


def plain_log_axis(ax, axis: str = "x", ticks=(0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    use = [t for t in ticks if lo <= t <= hi] or list(ticks)
    a.set_major_locator(FixedLocator(use))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())
