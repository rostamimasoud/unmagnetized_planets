"""Fig. 1: schematic of the nominal and degenerate induced magnetosphere in the X-Y (MSE) plane.
Plot coordinates: x_p = -X_MSE (solar wind flows to the right), y_p = Y_MSE, in Mars radii."""
import numpy as np
from matplotlib.patches import Circle, Polygon, Ellipse, FancyArrowPatch
import _setup  # noqa: F401
from dimag.plotting import plt, C, DOUBLE, MM, label, save
from dimag.plotting import planet as shaded_planet

XL, XR, YB, YT = -4.2, 6.2, -4.6, 4.6
BOX = dict(fc="w", ec="none", pad=0.8, alpha=0.9)


def conic(X0, eps, L, phi):
    r = L / (1 + eps * np.cos(phi))
    return X0 + r * np.cos(phi), r * np.sin(phi)


def bow_shock():
    X, Y = conic(0.64, 1.03, 2.04, np.radians(np.linspace(-140, 140, 600)))   # Trotignon et al. (2006)
    return -X, Y


def mpb_upper():
    """Upper branch of the MPB (Trotignon et al., 2006), ordered from the nose to the tail."""
    X1, Y1 = conic(0.64, 0.77, 1.08, np.radians(np.linspace(0, 95, 400)))
    X2, Y2 = conic(1.60, 1.009, 0.528, np.radians(np.linspace(0, 163, 900)))
    X = np.concatenate([X1[X1 >= 0], X2[X2 < 0]])
    Y = np.concatenate([Y1[X1 >= 0], Y2[X2 < 0]])
    o = np.argsort(-X)
    return X[o], Y[o]


def arrow(ax, x0, y0, dx, dy, color="k", lw=1.0, ms=8, zorder=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x0 + dx, y0 + dy), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=zorder))


def planet(ax):
    shaded_planet(ax, sun=(-1, 0), ring=1.10, zorder=5)


def triad(ax, x0=-3.75, y0=-3.85):
    arrow(ax, x0 + 0.95, y0, -0.85, 0, ms=7, lw=0.8)
    arrow(ax, x0 + 0.95, y0, 0, 0.85, ms=7, lw=0.8)
    ax.text(x0 - 0.05, y0 + 0.02, r"$X_{\rm MSE}$", fontsize=7, ha="right", va="center")
    ax.text(x0 + 0.95, y0 + 0.95, r"$Y_{\rm MSE}$", fontsize=7, ha="center", va="bottom")
    ax.plot(x0 + 0.95, y0, "o", ms=5.5, mfc="w", mec="k", mew=0.8, zorder=9)
    ax.plot(x0 + 0.95, y0, "x", ms=3.6, color="k", mew=0.8, zorder=10)
    ax.text(x0 + 1.12, y0 - 0.12, r"$Z_{\rm MSE}\parallel\mathbf{E}_{\rm conv}$", fontsize=7, ha="left", va="top")


def field_lines(ax, theta_deg, offsets, clip_fn=None, **kw):
    s = -np.tan(np.radians(theta_deg))
    x = np.linspace(XL, XR, 800)
    for c in offsets:
        y = c + s * x
        m = (y > YB) & (y < YT)
        if clip_fn is not None:
            m &= clip_fn(x, y)
        ax.plot(x, np.where(m, y, np.nan), **kw)


def setup(ax, panel, yarr, ylab):
    ax.set_xlim(XL, XR); ax.set_ylim(YB, YT); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.text(0.0, 1.015, panel, transform=ax.transAxes, fontsize=7, fontweight="bold", va="bottom")
    for yy in yarr:
        arrow(ax, XL + 0.25, yy, 0.75, 0, color=C["grey"], lw=1.4, ms=9, zorder=8)
    ax.text(XL + 0.62, ylab + 0.27, r"$\mathbf{V}_0$", color=C["grey"], fontsize=7, ha="center", zorder=8, bbox=BOX)
    ax.text(XL + 0.15, YT - 0.25, "Sun", fontsize=6.8, va="top", color=C["grey"], bbox=BOX, zorder=8)


fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 92 * MM))
fig.subplots_adjust(wspace=0.04)

# ---------------- (a) nominal ----------------
ax = axs[0]
setup(ax, "a", (2.95, 0.35, -2.25), 0.35)
bx, by = bow_shock()
up_x, up_y = bx[by >= 0], by[by >= 0]
f_bs = lambda yq: np.interp(np.abs(yq), up_y[np.argsort(up_y)], up_x[np.argsort(up_y)])
field_lines(ax, 55, np.arange(-12, 12, 1.15), lambda x, y: x < f_bs(y), color=C["blue"], lw=0.7, alpha=0.8)
ax.plot(bx, by, color="k", lw=1.6)
MX, MY = mpb_upper()
m = MX > -3.6
ax.plot(-MX[m], MY[m], color=C["purple"], lw=1.3)
ax.plot(-MX[m], -MY[m], color=C["purple"], lw=1.3)
yq = np.linspace(-3.9, 3.9, 400)
x_mpb = np.interp(np.abs(yq), MY, -MX)
for w in (0.3, 0.62):
    xd = w * x_mpb + (1 - w) * f_bs(yq)
    ax.plot(np.where(xd < XR, xd, np.nan), yq, color=C["blue"], lw=0.8, alpha=0.9)
d = MX > -0.15
upper = np.stack([-MX[d], MY[d]], 1)
tt = np.linspace(-np.pi / 2, np.pi / 2, 80)
ring = np.stack([-1.10 * np.cos(tt), 1.10 * np.sin(tt)], 1)
crescent = np.concatenate([(upper * [1, -1])[::-1], upper, ring[::-1]])
ax.add_patch(Polygon(crescent, closed=True, facecolor=(0.8, 0.47, 0.655, 0.25), edgecolor=(0.6, 0.3, 0.45, 0.9),
                     hatch="....", lw=0.0, zorder=2))
for yv in (1.9, -1.9):
    arrow(ax, 0.6, yv * 1.12, 1.0, 0.42 * np.sign(yv), color=C["grey"], lw=1.0, ms=7)
ax.annotate("bow shock", xy=(float(f_bs(2.6)), 2.6), xytext=(-2.75, 3.55), fontsize=6.8, ha="center", va="center", bbox=BOX, zorder=8, arrowprops=dict(arrowstyle="-|>", mutation_scale=6, color="k", lw=0.6))
ax.annotate("magnetic pileup\nboundary", xy=(0.9, -1.85), xytext=(2.0, -3.35), fontsize=7, color=C["purple"],
            ha="left", va="center", bbox=BOX, arrowprops=dict(arrowstyle="-|>", mutation_scale=6, color=C["purple"], lw=0.6))
ax.annotate("magnetic\nbarrier", xy=(-1.15, 0.45), xytext=(-0.3, 1.75), fontsize=7, color=C["purple"],
            ha="center", va="bottom", bbox=BOX, arrowprops=dict(arrowstyle="-|>", mutation_scale=6, color=C["purple"], lw=0.6))
ax.text(3.2, 0.45, "induced\nmagnetotail", fontsize=6.8, ha="center", va="center")
ax.text(3.2, -0.6, "polar plume along\n" + r"$+Z_{\rm MSE}$ (into page)", fontsize=6.6, ha="center",
        va="center", color=C["red"])
ax.text(3.7, 3.0, "magnetosheath", fontsize=6.8, ha="center")
ax.text(XR - 0.15, YT - 0.25, "draped IMF", fontsize=7, color=C["blue"], ha="right", va="top", bbox=BOX)
planet(ax); triad(ax)

# ---------------- (b) degenerate ----------------
ax = axs[1]
setup(ax, "b", (2.6, -2.45), 2.6)
field_lines(ax, 4, np.arange(-4.4, 4.6, 0.62), None, color=C["blue"], lw=0.7, alpha=0.75)
s = -np.tan(np.radians(4))
void = [[0.0, 0.98], [XR, 0.98 + s * XR], [XR, -0.98 + s * XR], [0.0, -0.98]]
ax.add_patch(Polygon(void, closed=True, color="k", alpha=0.18, lw=0, zorder=1))
ax.text(3.7, s * 3.7, "nightside\nproton void", fontsize=6.8, ha="center", va="center",
        bbox=dict(fc="#d4d4d4", ec="none", pad=0.6))
yv = np.linspace(0.8, YT, 50)
left = -0.55 + 0.05 * (yv - 0.8) - 0.10 * np.sin(2.2 * yv)
right = 0.75 + 0.33 * (yv - 0.8) + 0.12 * np.sin(2.2 * yv)
ax.add_patch(Polygon(np.concatenate([np.stack([left, yv], 1), np.stack([right, yv], 1)[::-1]]), closed=True,
                     facecolor=(0.835, 0.369, 0.0, 0.30), edgecolor=(0.6, 0.25, 0.0, 0.8), hatch="////", lw=0.0, zorder=3))
ax.text(-0.95, 3.35, "cross-flow\nplume", fontsize=6.8, color=C["red"], ha="right", bbox=BOX)
arrow(ax, 1.3, 1.6, 0.0, 1.3, color=C["red"], lw=1.3, ms=9)
ax.text(1.42, 2.05, r"$\mathbf{V}_{E\times B}$", fontsize=6.8, color=C["red"])
ax.add_patch(Ellipse((-2.25, 0.18), 2.7, 1.25, angle=-4, facecolor=(0.9, 0.62, 0.0, 0.35), edgecolor="#9a6200",
                     ls="--", lw=0.8, zorder=3))
ax.text(-2.25, 1.0, "upstream cloud", fontsize=6.8, ha="center", color="#9a6200", bbox=BOX)
arrow(ax, -1.45, -0.42, -1.1, 0.08, color="#9a6200", lw=1.2, ms=8)
ax.text(-2.05, -0.85, r"$v_\parallel$ ($\mathbf{E}_{\rm amb}$)", fontsize=7, color="#9a6200", ha="center", bbox=BOX)
for sgn, x0 in ((1, 2.4), (-1, 1.4)):
    ys = sgn * np.linspace(2.0, 3.75 if sgn > 0 else 4.4, 40)
    ax.plot(x0 + 0.65 * (np.abs(ys) - 2.0) ** 1.4, ys, ls="--", color="k", lw=1.1)
ax.text(4.25, -3.75, "weak flank\nshock", fontsize=7, ha="center", bbox=BOX)
ax.text(-2.5, -1.7, "no dayside\nbow shock", fontsize=6.8, ha="center", style="italic", bbox=BOX)
ax.text(XR - 0.15, YT - 0.25, "IMF penetrates", fontsize=7, color=C["blue"], ha="right", va="top", bbox=BOX)
planet(ax); triad(ax)
save(fig, "fig1_schematic", dpi=600)
