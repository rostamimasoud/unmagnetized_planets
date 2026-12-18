"""Figure conventions: sans-serif 7 pt text, boxed axes with inward ticks on all sides, lowercase bold panel
labels, no in-figure titles, grey-scale-safe colours with redundant line styles and hatching, vector PDF plus
high-resolution PNG."""
import os
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LightSource  # noqa: E402

OUT = os.environ.get("DIMAG_FIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito colours; paired with distinct dash patterns so that every curve stays identifiable in grey scale
C = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
         blue="#0072B2", red="#D55E00", purple="#CC79A7", grey="#7F7F7F")
# fills ordered by grey value (light to dark) for regime shading
FILL = dict(nominal="#FFFFFF", degenerate="#D9D9D9", nearpar="#BDBDBD", permanent="#8C8C8C", band="#EFEFEF")
# sequential map for column densities: white to dark green, monotonic in lightness (prints in grey scale)
GREENS = LinearSegmentedColormap.from_list("dimag_greens", ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"])

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "legend.fontsize": 6.3,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "patch.linewidth": 0.5,
    "hatch.linewidth": 0.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "legend.frameon": False,
    "legend.handlelength": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.transparent": False,
})

MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 89 * MM, 120 * MM, 183 * MM   # Nature column widths (inches)


def label(ax, s, x=-0.16, y=1.04):
    """Lowercase bold panel label placed outside the axes corner."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def planet(ax, x0=0.0, y0=0.0, r=1.0, sun=(1.0, 0.0), zorder=6, base=(0.76, 0.33, 0.14), night=0.28, n=300,
           ring=None):
    """Draw a shaded planet disk (Lambertian day side, dimmed night side) lit from the in-plane direction `sun`,
    or from the viewer (sun="front") or from behind the planet (sun="back").

    `ring` (in units of r) adds a faint ionosphere ring."""
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, u)
    inside = X ** 2 + Y ** 2 <= 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, None))
    if sun == "front":                                                  # Sun behind the viewer: full day side
        shade = 0.35 + 0.65 * Z
    elif sun == "back":                                                 # Sun behind the planet: night side
        shade = night * (0.6 + 0.4 * Z)
    else:
        sx, sy = np.asarray(sun, float) / np.hypot(*sun)
        lam = np.clip(X * sx + Y * sy, 0, None) * 0.85 + 0.15 * Z       # sun in the image plane, slight limb darkening
        shade = np.where(X * sx + Y * sy > 0, 0.35 + 0.65 * lam, night * (0.6 + 0.4 * Z))
    rgb = np.dstack([np.clip(base[k] * shade + 0.04 * Z, 0, 1) for k in range(3)])
    rgba = np.dstack([rgb, inside.astype(float)])
    if ring:
        ax.add_patch(plt.Circle((x0, y0), r * ring, color=C["sky"], alpha=0.30, lw=0, zorder=zorder - 1))
    ax.imshow(rgba, extent=(x0 - r, x0 + r, y0 - r, y0 + r), origin="lower", zorder=zorder, interpolation="bilinear")
    ax.add_patch(plt.Circle((x0, y0), r, fill=False, ec="#3a1a08", lw=0.4, zorder=zorder + 1))


def direction_key(ax, items, x=0.02, y=1.02, dx=0.17, fs=6.3):
    """Row of direction symbols above an axes, e.g. [("Sun", "left"), ("B", "right"), ("E", "out")].

    Directions: left, right, up, down (arrows), out (dot in circle), in (cross in circle)."""
    arrows = {"left": "←", "right": "→", "up": "↑", "down": "↓", "out": r"$\odot$", "in": r"$\otimes$"}
    for k, (name, d) in enumerate(items):
        ax.text(x + k * dx, y, arrows[d] + " " + name, transform=ax.transAxes, fontsize=fs, va="bottom", ha="left",
                fontweight="bold" if name in ("B", "E", "V") else "normal")


def save(fig, name, dpi=1200):
    """Write <name>.pdf (vector) and <name>.png (dpi: 1200 line art, 600 combination art)."""
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)
