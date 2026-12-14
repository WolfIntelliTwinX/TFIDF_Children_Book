"""Shared colours, fonts and small plotting helpers.

A slightly playful palette (it fits the children's stories) that stays readable:
teal and coral are the two main colours; they differ in hue and lightness, so they
also stay apart for the common forms of colour blindness.
"""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

TEAL = "#2bb3a3"     # main series
CORAL = "#ff7a5c"    # highlight (e.g. the winning story)
SUN = "#ffc23d"
GRAPE = "#8b6fd6"
SKY = "#4a9fe0"
PINK = "#ef6f9a"
GREY = "#9aa1ab"
DARK = "#2d3142"
CREAM = "#fffaf0"    # figure background
LIGHT = "#f1ece2"
PALETTE = [TEAL, CORAL, GRAPE, SUN, SKY, PINK, "#6c8a3c", "#b0703c"]

# sequential colour map from cream over mint to grape (lightness falls monotonically)
CMAP = LinearSegmentedColormap.from_list("story", ["#fff6e0", "#a8e3d3", TEAL, "#4f63a8", "#3b2f6e"])

plt.rcParams.update({
    "font.family": ["Poppins", "DejaVu Sans"],   # rounded, friendly font if installed
    "figure.dpi": 100, "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": DARK, "axes.labelcolor": DARK, "text.color": DARK,
    "xtick.color": DARK, "ytick.color": DARK, "font.size": 10, "axes.titleweight": "semibold",
})


def fig_to_image(fig) -> Image.Image:
    """Render a matplotlib figure to a PIL image (used to build GIFs)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE)


def save_gif(frames, path, ms=900, hold_last=4):
    """Save frames as an endless GIF; the last frame is held for a few extra frames."""
    frames = list(frames) + [frames[-1]] * hold_last
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
