"""Fig. 3: escape channels. a, pickup versus field-aligned ambipolar energy; b, ion-ambipolar escape parameter
Gamma at Mars, Venus and Earth; c, channel partition of dayside ions in the test-particle model; d, steady-state O+
column density in the X-Y plane across the crossover angle for thermal and heated electrons."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import EVENT, GEN, M_ION, PLANETS, THETA_C_FID, TE_RANGE, LN_CONTRAST, eV
from dimag.physics import w_pick_eV, escape_energy_eV
from matplotlib.colors import LogNorm
from dimag.testparticle import partition, column_maps
from dimag.plotting import plt, C, FILL, GREENS, DOUBLE, MM, label, save, planet, direction_key

V0 = GEN["V0"]
Wlo, Whi = TE_RANGE[0] * LN_CONTRAST[0], TE_RANGE[1] * LN_CONTRAST[1]
bodies = [(nm, PLANETS[nm], col, ls) for nm, col, ls in (("Mars", C["red"], "-"), ("Venus", C["orange"], "--"),
                                                          ("Earth", C["blue"], ":"))]
FH = 130.0                                                  # figure height (mm); top row as before, maps below
fig = plt.figure(figsize=(DOUBLE, FH * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.9, 1.15], wspace=0.42, left=0.065, right=0.99,
                      top=1 - 6.4 / FH, bottom=(66.0 + 10.9) / FH)

# ------------------------------------------------------------------ a energies
ax = fig.add_subplot(gs[0])
th = np.logspace(-1, np.log10(90), 400)
ax.axvspan(0.1, THETA_C_FID, color=FILL["band"], lw=0, zorder=0)
ax.axhspan(Wlo, Whi, color=FILL["degenerate"], lw=0, zorder=1)
ax.text(60, Wlo * 1.15, r"ambipolar $W_\parallel$", fontsize=6, va="bottom", ha="right", zorder=4)
for sp, ls, lab in (("O+", "-", r"O$^+$ pickup"), ("O2+", "--", r"O$_2^+$ pickup")):
    ax.plot(th, w_pick_eV(M_ION[sp], V0, th), color="k", lw=1.1, ls=ls, label=lab, zorder=3)
for nm, P, col, ls in bodies:
    Ee = escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION["O+"])
    ax.axhline(Ee, color=col, lw=0.9, ls=ls, zorder=2)
    xs, fy, va = {"Earth": (88, 1.12, "bottom"), "Venus": (3.0, 0.80, "top"), "Mars": (88, 0.80, "top")}[nm]
    ax.text(xs, Ee * fy, nm + r" O$^+$ escape", fontsize=5.6, color={"Venus": "#9A6A00"}.get(nm, col), ha="right" if xs > 10 else "left",
            va=va, zorder=4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 90); ax.set_ylim(0.1, 1e5)
ax.set_xticks([0.1, 1, 10, 90]); ax.set_xticklabels(["0.1", "1", "10", "90"])
ax.set_xlabel(r"cone angle $\theta$ (deg)")
ax.set_ylabel("ion energy (eV)")
ax.legend(loc="upper left", fontsize=6)
ax.text(THETA_C_FID * 0.9, 2e-1, r"$\theta<\theta_c$", fontsize=6, ha="right", va="bottom")
label(ax, "a", x=-0.2, y=1.02)

# ------------------------------------------------------------------ b Gamma
ax = fig.add_subplot(gs[1])
rows = []
for nm, P, col, ls in bodies:
    for sp in ("O+", "O2+"):
        Ee = escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION[sp])
        rows.append((nm + (r" O$^+$" if sp == "O+" else r" O$_2^+$"), Wlo / Ee, Whi / Ee, col, Ee))
for i, (lab, g0, g1, col, Ee) in enumerate(rows[::-1]):
    ax.plot([g0, g1], [i, i], color=col, lw=4.5, solid_capstyle="butt")
    ax.plot([g0, g1], [i, i], color="k", lw=0.0, marker="|", ms=6, mew=0.7)
    ax.text(60, i, r"%.1f" % Ee, fontsize=5.6, va="center", ha="right")
ax.axvline(1, color="k", lw=0.7, ls="--")
ax.text(1.12, -0.45, r"$\Gamma=1$", fontsize=6.2, va="center")
ax.text(60, 5.6, r"$E_{\rm esc}$ (eV)", fontsize=5.6, va="center", ha="right")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=6.2)
ax.set_xscale("log"); ax.set_xlim(0.008, 80); ax.set_ylim(-0.6, 6.0)
ax.set_xlabel(r"$\Gamma=W_\parallel/E_{\rm esc}$")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
label(ax, "b", x=-0.42, y=1.02)

# ------------------------------------------------------------------ c partition (test particles, Mars O+)
ax = fig.add_subplot(gs[2])
P = PLANETS["Mars"]
Ee = escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION["O+"])
thg = np.array([0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0])
cases = ((1.0, C["blue"], "o"), (5.0, C["red"], "s"), (25.0, "k", "^"))
res = {}
for G, col, mk in cases:
    up, pl, upx = [], [], []
    for t in thg:
        r = partition(M_ION["O+"], t, EVENT["V0"], EVENT["B0"], G * Ee, P["R"], P["M"])
        rx = partition(M_ION["O+"], t, EVENT["V0"], EVENT["B0"], G * Ee, P["R"], P["M"], model="excluded")
        up.append(r["upstream"]); pl.append(r["plume"]); upx.append(rx["upstream"])
    res[G] = (np.array(up), np.array(pl), np.array(upx))
    ax.plot(thg, up, color=col, ls="-", marker=mk, ms=3, lw=1.0, mfc=col)
    ax.plot(thg, pl, color=col, ls="--", marker=mk, ms=3, lw=1.0, mfc="w")
    ax.plot(thg, upx, color=col, ls="none", marker="x", ms=3.5, mew=0.8)
    tx = np.degrees(np.arcsin(np.sqrt(2 * G * Ee * eV / M_ION["O+"]) / EVENT["V0"]))
    ax.plot([tx, tx], [1.03, 1.10], color=col, lw=1.4)
ax.plot([4.0] * 2, [0, 1], color=C["grey"], lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_xlim(0.28, 9); ax.set_ylim(0, 1.62)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.spines["left"].set_bounds(0, 1.0)
ax.set_xticks([0.3, 1, 3]); ax.set_xticklabels(["0.3", "1", "3"])
ax.set_xlabel(r"cone angle $\theta$ (deg)")
ax.set_ylabel("fraction of launched O$^+$")
from matplotlib.lines import Line2D
hd = [Line2D([], [], color=C["blue"], ls="none", marker="o", ms=3, label=r"$\Gamma=1$"),
      Line2D([], [], color=C["red"], ls="none", marker="s", ms=3, label=r"$\Gamma=5$"),
      Line2D([], [], color="k", ls="none", marker="^", ms=3, label=r"$\Gamma=25$"),
      Line2D([], [], color="grey", ls="-", marker="o", ms=3, label="upstream cloud"),
      Line2D([], [], color="grey", ls="--", marker="o", mfc="w", ms=3, label="cross-flow plume"),
      Line2D([], [], color="grey", ls="none", marker="x", ms=3.5, label="upstream, excluded field")]
ax.legend(handles=hd, loc="upper center", fontsize=5.4, ncol=3, columnspacing=0.7, handlelength=2.0,
          bbox_to_anchor=(0.5, 1.02))
label(ax, "c", x=-0.2, y=1.02)

# ------------------------------------------------------------------ d column density across the crossover angle
W = DOUBLE / MM
ths_d = (0.5, 1.0, 2.0, 3.0, 4.0)
edges_d = dict(x=np.linspace(-3, 13, 161), y=np.linspace(-3, 13, 161), z=np.linspace(-6, 8, 141))
norm = LogNorm(1e9, 3e11)
MW, GAP, L0 = 26.0, 2.6, 15.0
dirs = {}
for row, (G, tag) in enumerate(((1.0, r"$\Gamma=1$"), (25.0, r"$\Gamma=25$"))):
    vpar = np.sqrt(2 * G * Ee * eV / M_ION["O+"])
    sx = np.degrees(np.arcsin(vpar / EVENT["V0"]))
    for k, t in enumerate(ths_d):
        ax = fig.add_axes([(L0 + k * (MW + GAP)) / W, (37.5 - row * 29.0) / FH, MW / W, MW / FH])
        m = column_maps(M_ION["O+"], t, EVENT["V0"], EVENT["B0"], G * Ee, P["R"], P["M"], edges=edges_d,
                        n_launch=3000, t_max=12000.0, dt=2.0, r_kill=25.0)
        N, xe, ye = m["xy"][:3]
        pc = ax.pcolormesh(xe, ye, np.ma.masked_less(N.T / 1e4, norm.vmin), cmap=GREENS, norm=norm, shading="flat",
                           rasterized=True)
        # guiding-centre direction from the sunward axis: field direction theta plus arctan(V_E / V_par)
        psi = t + np.degrees(np.arctan2(np.sin(np.radians(t)), np.sin(np.radians(sx))))
        dirs[(G, t)] = psi
        ax.plot([0, 18 * np.cos(np.radians(psi))], [0, 18 * np.sin(np.radians(psi))], color="k", lw=0.7,
                ls=(0, (3, 2)), zorder=7)
        planet(ax, sun=(1, 0), ring=1.06, zorder=8)
        ax.set_xlim(13, -3); ax.set_ylim(-3, 13); ax.set_aspect("equal")
        ax.set_xticks([12, 8, 4, 0]); ax.set_yticks([0, 4, 8, 12])
        ax.text(0.96, 0.04, r"$\theta=%g°$" % t, transform=ax.transAxes, fontsize=6.0, ha="right", va="bottom")
        if k == 0:
            ax.set_ylabel(tag + "\n" + r"$Y_{\rm MSE}$ ($R_{\rm M}$)", labelpad=1.0)
            ax.text(0.04, 0.04, r"$\theta_\times=%.1f°$" % sx, transform=ax.transAxes, fontsize=5.8, ha="left",
                    va="bottom")
        else:
            ax.set_yticklabels([])
        if row == 1:
            ax.set_xlabel(r"$X_{\rm MSE}$ ($R_{\rm M}$)", labelpad=1.5)
        else:
            ax.set_xticklabels([])
        if row == 0 and k == 0:
            direction_key(ax, [("Sun", "left"), ("B", "left"), ("E", "in")], x=0.0, y=1.03, dx=0.36, fs=5.6)
            label(ax, "d", x=-0.42, y=1.10)
cax = fig.add_axes([(L0 + 5 * MW + 4 * GAP + 2.5) / W, 8.5 / FH, 2.3 / W, (MW + 29.0) / FH])
cb = fig.colorbar(pc, cax=cax, extend="both")
cb.set_label(r"O$^+$ column density (cm$^{-2}$)", fontsize=6.2, labelpad=1.5)
cb.ax.tick_params(labelsize=5.8, direction="in")
save(fig, "fig3_escape_channels")
for (G, t), pp in dirs.items():
    print(f"guiding-centre direction Gamma={G} theta={t}: {pp:.1f} deg from the sunward axis")
for G in res:
    print("Gamma", G, "upstream", np.round(res[G][0], 2), "plume", np.round(res[G][1], 2), "upstream(excl)", np.round(res[G][2], 2))
