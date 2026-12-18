"""Extended Data Fig. 4: a, pickup cycloids of O+ and O2+ in the Y-Z plane for the 2 July 2018 upstream field;
b, plume extent versus cone angle."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import EVENT, M_ION, PLANETS, THETA_C_FID
from dimag.testparticle import run
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save, planet, direction_key

P = PLANETS["Mars"]
V0, B0, TH = EVENT["V0"], EVENT["B0"], 4.0
fig = plt.figure(figsize=(DOUBLE, 58 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28, left=0.07, right=0.99, top=0.86, bottom=0.18)

# ------------------------------------------------------------------ a cycloids in the Y-Z plane
ax = fig.add_subplot(gs[0])
tr = {sp: run(M_ION[sp], TH, V0, B0, 5.0, P["R"], P["M"], t_max=1500.0, dt=0.25, n_launch=120)[0] for sp in ("O+", "O2+")}
for sp, col, ls in (("O2+", C["blue"], (0, (3, 1.5))), ("O+", C["red"], "-")):
    Q = tr[sp]
    for j in range(0, Q.shape[1], 2):
        ax.plot(Q[:, j, 1], Q[:, j, 2], color=col, lw=0.35, ls=ls, alpha=0.8)
    ax.plot([], [], color=col, ls=ls, lw=1.2, label={"O+": r"O$^+$", "O2+": r"O$_2^+$"}[sp])
planet(ax, sun="front", ring=1.06)
ax.set_aspect("equal")
ax.set_xlim(-2, 16); ax.set_ylim(-2.9, 4.6)
ax.set_xlabel(r"$Y_{\rm MSE}$ ($R_{\rm M}$)"); ax.set_ylabel(r"$Z_{\rm MSE}$ ($R_{\rm M}$)")
ax.legend(loc="lower right", fontsize=6.0, ncol=2, columnspacing=1.0, handlelength=2.2, borderaxespad=0.2)
direction_key(ax, [("Sun", "out"), ("B", "out"), ("V", "in"), ("E", "up")], x=0.0, y=1.03, dx=0.12, fs=6.0)
label(ax, "a", x=-0.09, y=1.12)

# ------------------------------------------------------------------ b plume extent
ax = fig.add_subplot(gs[1])
thg = np.linspace(0.01, 10.5, 300)
Lhi = V0 * np.sin(np.radians(thg)) / 5e3 * 3.0
Llo = V0 * np.sin(np.radians(thg)) / 10e3 * 2.0
ax.axvspan(THETA_C_FID, 10.5, color=FILL["band"], lw=0, zorder=0)
ax.fill_between(thg, Llo, Lhi, color=FILL["degenerate"], lw=0)
ax.plot(thg, Lhi, color="k", lw=1.0, label=r"$V_\parallel=5$ km s$^{-1}$, $L_{\rm int}=3R_{\rm M}$")
ax.plot(thg, Llo, color="k", lw=1.0, ls="--", label=r"$V_\parallel=10$ km s$^{-1}$, $L_{\rm int}=2R_{\rm M}$")
ax.plot([4], [15], "D", color=C["blue"], ms=4, zorder=5, label="hybrid simulation")
ax.plot([THETA_C_FID] * 2, [0, 64], color=C["grey"], lw=0.5, ls=":")
ax.text(10.2, 60, r"$\theta>\theta_c$", fontsize=6.0, ha="right", va="top")
ax.set_xlim(0, 10.5); ax.set_ylim(0, 64); ax.set_yticks([0, 20, 40, 60])
ax.set_xlabel(r"cone angle $\theta$ (deg)"); ax.set_ylabel(r"$L_{\rm plume}$ ($R_{\rm M}$)")
ax.legend(loc="upper left", fontsize=5.8, handlelength=2.0)
label(ax, "b", x=-0.17, y=1.12)
save(fig, "extfig4_pickup_plume", dpi=1200)
