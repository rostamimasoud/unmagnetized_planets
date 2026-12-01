"""Extended Data Fig. 5: the two criteria of the theory applied to Mars and Venus.
a, induction angle of the perpendicular-flow scaling versus the upstream Alfven Mach number, with the Mars event of
2 July 2018, the quasi-radial barrier intervals at Mars and the Venus Express interval; b, upstream-plume crossover
angle versus field-aligned energy for O+ and O2+, with the measured ambipolar potentials of Mars and Venus."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import EVENT, M_ION, PLANETS, eV
from dimag.physics import theta_c_closure_deg, alfven_speed, alfven_mach_planet, escape_energy_eV, m_star
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save

fig = plt.figure(figsize=(DOUBLE, 66 * MM))
gs = fig.add_gridspec(1, 2, wspace=0.30, left=0.075, right=0.985, top=0.86, bottom=0.17)
MA_ev = EVENT["V0"] / alfven_speed(EVENT["B0"], EVENT["n0"])
ms_lo, ms_hi = m_star(1.5, "low"), m_star(1.5, "neubauer")
TH_VEX = 11.0                                              # Venus Express interval without a dayside induced magnetosphere

# ------------------------------------------------------------------ a induction angle versus M_A
ax = fig.add_subplot(gs[0])
MA = np.logspace(0, np.log10(40), 400)
lo = theta_c_closure_deg(MA, 1.5, "low")
hi = theta_c_closure_deg(MA, 1.5, "neubauer")
ax.fill_between(MA, lo, hi, color="#9FD8C4", lw=0, zorder=1, label=r"$\theta_c$, $m_*=0.75$–$1.13$")
cal_lo = np.degrees(np.arcsin(np.clip(0.6 / MA, 0, 1)))
cal_hi = np.degrees(np.arcsin(np.clip(1.5 / MA, 0, 1)))
ax.plot(MA, cal_lo, color="k", lw=0.7, ls=":", zorder=2, label=r"$m_*=0.6$ and $1.5$ (Mars bracket)")
ax.plot(MA, cal_hi, color="k", lw=0.7, ls=":", zorder=2)
ax.axhspan(5, 15, color=FILL["band"], lw=0, zorder=0)
ax.text(36, 13.8, "barriers at 5°–15°\n(Tianwen-1, MAVEN)", fontsize=5.6, ha="right", va="top", color="#444444")
ax.plot([MA_ev], [4.0], "*", color=C["blue"], ms=8, zorder=6, label="Mars, 2 Jul 2018 (degenerate)")
ax.annotate("", xy=(MA_ev, 7.0), xytext=(MA_ev, 4.25), arrowprops=dict(arrowstyle="-", lw=0.7, color=C["blue"]))
ax.plot([MA_ev], [7.0], "|", color=C["blue"], ms=5, mew=0.8, zorder=6)
ma_vex = (ms_lo / np.sin(np.radians(TH_VEX)), ms_hi / np.sin(np.radians(TH_VEX)))
ax.plot([1.0, ma_vex[1]], [TH_VEX, TH_VEX], color=C["red"], lw=1.4, zorder=5, solid_capstyle="butt",
        label="Venus Express, ≈11° (degenerate)")
ax.plot([ma_vex[0], ma_vex[1]], [TH_VEX, TH_VEX], color=C["red"], lw=3.5, alpha=0.45, zorder=4, solid_capstyle="butt")
ax.text(1.08, TH_VEX * 1.07, r"Venus Express needs $M_A\lesssim%.0f$–$%.0f$" % ma_vex, fontsize=5.8, color=C["red"],
        va="bottom")
ma_mars = float(alfven_mach_planet(PLANETS["Mars"]["a_AU"], 400e3, 5e6, 3e-9))
ma_ven = float(alfven_mach_planet(PLANETS["Venus"]["a_AU"], 400e3, 5e6, 3e-9))
for nm, m, col, ha, f in (("Mars", ma_mars, C["blue"], "left", 1.04), ("Venus", ma_ven, C["red"], "right", 0.96)):
    ax.plot([m, m], [45, 90], color=col, lw=1.2)
    ax.text(m * f, 60, nm, fontsize=5.8, color=col, ha=ha, va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 40); ax.set_ylim(1, 90)
ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_xlabel(r"upstream Alfvén Mach number $M_A$")
ax.set_ylabel(r"cone angle (deg)")
ax.legend(loc="lower left", fontsize=5.6, handlelength=2.0)
label(ax, "a", x=-0.14, y=1.10)

# ------------------------------------------------------------------ b crossover angle versus field-aligned energy
ax = fig.add_subplot(gs[1])
W = np.logspace(-1, np.log10(300), 400)
for sp, ls, lab in (("O+", "-", r"O$^+$"), ("O2+", "--", r"O$_2^+$")):
    tx = np.degrees(np.arcsin(np.sqrt(2 * W * eV / M_ION[sp]) / 400e3))
    ax.plot(W, tx, color="k", ls=ls, lw=1.1, label=r"$\theta_\times$, " + lab)
ax.axvspan(0.1, 2.0, color=FILL["band"], lw=0, zorder=0)
ax.text(0.12, 1.5, "Mars polar wind\n≤2 V", fontsize=5.6, va="bottom", color="#444444")
ax.axvspan(8, 11, facecolor="none", edgecolor=C["blue"], hatch="////", lw=0, zorder=0)
ax.text(7.4, 36, "Mars, closed\nfield lines, 8–11 V", fontsize=5.6, color=C["blue"], ha="right", va="top")
ax.axvline(10.0, color=C["red"], lw=1.0, ls="-.")
ax.text(12.0, 36, "Venus, 9.9 ± 1.1 V", fontsize=5.6, color=C["red"], va="top")
for th, txt in ((4.0, "Mars event, 4°"), (TH_VEX, "Venus Express, ≈11°")):
    ax.axhline(th, color=C["grey"], lw=0.6, ls=":")
    ax.text(0.12, th * 1.06, txt, fontsize=5.6, va="bottom", color="#444444")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 300); ax.set_ylim(0.1, 40)
ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field-aligned energy $W_\parallel$ (eV)")
ax.set_ylabel(r"crossover angle $\theta_\times$ (deg)")
ax.legend(loc="lower right", fontsize=5.8, handlelength=2.2)
label(ax, "b", x=-0.14, y=1.10)
save(fig, "extfig5_mars_venus")
for sp in ("O+", "O2+"):
    for Wv in (2.0, 10.0, 50.0, 100.0):
        print(f"theta_x({sp}, {Wv:.0f} eV, 400 km/s) = {np.degrees(np.arcsin(np.sqrt(2 * Wv * eV / M_ION[sp]) / 400e3)):.2f} deg")
print(f"Mars event M_A {MA_ev:.1f}; planet-frame M_A Mars {ma_mars:.1f}, Venus {ma_ven:.1f}; "
      f"theta_c(Venus) {theta_c_closure_deg(ma_ven, 1.5, 'low'):.1f}-{theta_c_closure_deg(ma_ven, 1.5, 'neubauer'):.1f} deg; "
      f"Venus Express at {TH_VEX:.0f} deg needs M_A <= {ma_vex[0]:.1f}-{ma_vex[1]:.1f}")
for nm in ("Mars", "Venus"):
    Ee = escape_energy_eV(PLANETS[nm]["M"], PLANETS[nm]["R"], PLANETS[nm]["h_exo"], M_ION["O+"])
    print(f"{nm}: Gamma(O+) for 10 V = {10.0 / Ee:.2f}; for 2 V = {2.0 / Ee:.2f}")
