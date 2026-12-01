"""Fig. 5: close-in planets. a, planet-frame cone angle of the Parker field with orbital aberration, compared with
the induction angle of an Alfven-wing closure in the planet frame; b, the corotation zero versus stellar rotation
rate; c, Alfven Mach number of the wind in the planet frame; d, known planets of Sun-like stars versus orbital
distance (NASA Exoplanet Archive, data/exoplanets_pscomppars.csv)."""
import csv
import os
import numpy as np
import _setup  # noqa: F401
from dimag.constants import OMEGA_SUN, A_PLANET, Rsun, AU
from dimag.physics import (cone_angle_eff_deg, parker_angle_deg, corotation_radius_AU, alfven_mach_planet,
                           theta_c_closure_deg)
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save

a = np.logspace(np.log10(0.01), np.log10(3), 1500)
rA = (10 * Rsun / AU, 20 * Rsun / AU)
N1, BR1, VW = 5e6, 3.0e-9, 400e3                      # Parker wind at 1 AU
MA = alfven_mach_planet(a, VW, N1, BR1)
thc_a = theta_c_closure_deg(MA, 1.5, "low")           # closure hypothesis, R* = 3/2, low-M_perp form
thc_b = theta_c_closure_deg(MA, 1.5, "neubauer")      # same with the full flow factor
th_pl = cone_angle_eff_deg(a, VW)
deg = (th_pl < thc_a) & (MA > 1)                      # super-Alfvenic and mean state degenerate
deg_fix = th_pl < 5.0                                 # same with the fixed Mars angle of 5 deg
FH = 120.0                                            # figure height (mm)
fig = plt.figure(figsize=(DOUBLE, FH * MM))
gs = fig.add_gridspec(1, 3, wspace=0.36, left=0.06, right=0.99, top=1 - 12.6 / FH, bottom=(46.0 + 11.1) / FH)
LY = 1.2                                               # height of the panel labels above the axes

# ------------------------------------------------------------------ a cone angle with aberration
ax = fig.add_subplot(gs[0])
ax.axvspan(0.01, rA[0], color=FILL["nearpar"], lw=0, zorder=0)
ax.axvspan(rA[0], rA[1], color=FILL["band"], lw=0, zorder=0)
out = a >= rA[0]
ax.fill_between(a[out], thc_a[out], thc_b[out], color="#9FD8C4", lw=0, zorder=1, label=r"$\theta_c$, Alfvén closure")
for Vw, ls in ((400e3, "-"), (600e3, "--")):
    ax.plot(a[out], cone_angle_eff_deg(a[out], Vw), color="k", ls=ls, lw=1.1,
            label=r"$\theta_{\rm pl}$, %d km s$^{-1}$" % (Vw / 1e3))
ax.plot(a[out], parker_angle_deg(a[out], VW), color=C["blue"], lw=1.0, ls="-.", label="Parker angle, 400 km s$^{-1}$")
aco = corotation_radius_AU()
ax.plot([aco, aco], [0, 61], color=C["red"], lw=0.7, ls=(0, (4, 2)))
ax.text(aco, 62, r"$a_{\rm co}$", fontsize=6.5, color=C["red"], va="bottom", ha="center")
for nm, ap in A_PLANET.items():
    ax.plot(ap, cone_angle_eff_deg(ap, VW), "o", ms=3.5, mfc="w", mec="k", mew=0.8, zorder=5)
ax.text(0.0115, 68, "inside\nAlfvén\nsurface", fontsize=5.8, va="top")
ax.set_xscale("log"); ax.set_xlim(0.01, 3); ax.set_ylim(0, 70)
ax.set_xlabel("orbital distance $a$ (AU)"); ax.set_ylabel(r"cone angle (deg)")
ax.legend(loc="lower left", fontsize=5.6, ncol=2, columnspacing=0.8, handlelength=2.2, bbox_to_anchor=(-0.02, 1.0))
label(ax, "a", x=-0.2, y=LY)

# ------------------------------------------------------------------ b corotation radius versus rotation rate
ax = fig.add_subplot(gs[1])
Om = np.logspace(np.log10(0.3), np.log10(30), 120)
for tc, fc, hatch, lab in ((5.0, "#A6A6A6", None, r"$\theta_{\rm pl}<5$°"), (10.0, "none", "///", r"$\theta_{\rm pl}<10$°")):
    lo, hi = [], []
    for o in Om:
        sel = a[cone_angle_eff_deg(a, VW, OMEGA_SUN * o) < tc]
        lo.append(sel.min()); hi.append(sel.max())
    ax.fill_between(Om, lo, hi, facecolor=fc, edgecolor="#555555" if hatch else "none", hatch=hatch, lw=0, label=lab)
ax.plot(Om, corotation_radius_AU(OMEGA_SUN * Om), color=C["red"], lw=1.1, label=r"$a_{\rm co}\propto\Omega_*^{-2/3}$")
ax.axhspan(rA[0], rA[1], color=FILL["nearpar"], alpha=0.6, lw=0)
ax.text(0.33, 0.057, "Alfvén surface", fontsize=5.4, va="center", color="#333333")
for nm, ap in A_PLANET.items():
    ax.plot([12, 30], [ap, ap], color=C["grey"], lw=0.4, ls=":")
    ax.text(28, ap * 1.06, nm, fontsize=5.6, ha="right", va="bottom", color="#444444")
ax.axvspan(3, 10, facecolor=(0.34, 0.71, 0.91, 0.25), edgecolor="#00508a", ls="--", lw=0.7)
ax.text(5.5, 0.0115, "young\nSun", fontsize=5.8, ha="center", va="bottom", color="#00508a")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.3, 30); ax.set_ylim(0.01, 3)
ax.set_xlabel(r"stellar rotation rate $\Omega_*/\Omega_\odot$"); ax.set_ylabel("orbital distance $a$ (AU)")
ax.legend(loc="upper left", fontsize=5.6)
label(ax, "b", x=-0.22, y=LY)

# ------------------------------------------------------------------ c Alfven Mach number in the planet frame
ax = fig.add_subplot(gs[2])
ax.axhspan(1e-2, 1, color=FILL["nearpar"], lw=0, zorder=0)
ax.text(2.8, 0.045, "sub-Alfvénic: Alfvén wings", fontsize=5.8, va="bottom", ha="right")
for fB, ls, lab in ((1, "-", "present Sun"), (3, "--", r"$B\times3$"), (10, ":", r"$B\times10$")):
    ax.plot(a, alfven_mach_planet(a, VW, N1, BR1 * fB), color="k", ls=ls, lw=1.1, label=lab)
for nm, ap in A_PLANET.items():
    ax.plot(ap, alfven_mach_planet(ap, VW, N1, BR1), "o", ms=3.5, mfc="w", mec="k", mew=0.8, zorder=5)
lo_b, hi_b = a[deg].min(), a[deg].max()
deg_n = (th_pl < thc_b) & (MA > 1)
hi_n = a[deg_n].max()
ax.fill_between([lo_b, hi_b], [1, 1], [300, 300], color=FILL["degenerate"], lw=0, zorder=0)
ax.fill_between([hi_b, hi_n], [1, 1], [300, 300], facecolor="none", edgecolor="#777777", hatch="////", lw=0, zorder=0)
ax.text(np.sqrt(lo_b * hi_b), 40, "mean state\ndegenerate", fontsize=5.6, ha="center", va="top")
ax.axhline(1, color="k", lw=0.5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.01, 3); ax.set_ylim(0.03, 300)
ax.set_xlabel("orbital distance $a$ (AU)"); ax.set_ylabel(r"Alfvén Mach number $M_A$ (planet frame)")
ax.legend(loc="upper right", fontsize=5.8)
label(ax, "c", x=-0.22, y=LY)

# ------------------------------------------------------------------ d known planets of Sun-like stars
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "exoplanets_pscomppars.csv")
with open(DATA, encoding="utf-8") as fh:
    rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))


def num(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


A = np.array([num(r["pl_orbsmax"]) for r in rows]); Rp = np.array([num(r["pl_rade"]) for r in rows])
Ms = np.array([num(r["st_mass"]) for r in rows]); Te = np.array([num(r["st_teff"]) for r in rows])
sun_like = (Ms >= 0.8) & (Ms <= 1.2) & (Te >= 5200) & (Te <= 6300) & np.isfinite(A)
small = sun_like & (Rp < 1.6)
ax = fig.add_axes([0.06, 9.5 / FH, 0.93 * 0.99 - 0.06 * 0 - 0.0, 36.0 / FH])
ax.set_position([0.06, 9.5 / FH, 0.99 - 0.06, 36.0 / FH])
bins = np.logspace(-2, np.log10(3), 61)
ax.axvspan(0.01, rA[0], color=FILL["nearpar"], lw=0, zorder=0)
ax.axvspan(rA[0], rA[1], color=FILL["band"], lw=0, zorder=0)
ax.axvspan(lo_b, hi_b, color=FILL["degenerate"], lw=0, zorder=0)
ax.axvspan(hi_b, hi_n, facecolor="none", edgecolor="#777777", hatch="////", lw=0, zorder=0)
ax.hist(A[sun_like], bins=bins, histtype="stepfilled", facecolor="w", edgecolor="k", lw=0.8, zorder=2,
        label="all planets")
ax.hist(A[small], bins=bins, histtype="stepfilled", facecolor=C["red"], edgecolor=C["red"], lw=0.6, alpha=0.85,
        zorder=3, label=r"$R<1.6\,R_\oplus$")
for nm, ap in A_PLANET.items():
    ax.annotate(nm, (ap, 0), xytext=(ap, 70), fontsize=5.6, ha="center", va="bottom", color="#444444",
                arrowprops=dict(arrowstyle="-", lw=0.4, color="#777777"), zorder=4)
n_deg, n_deg_small = int(((A >= lo_b) & (A <= hi_b) & sun_like).sum()), int(((A >= lo_b) & (A <= hi_b) & small).sum())
n_all, n_small = int(sun_like.sum()), int(small.sum())
ax.text(np.sqrt(lo_b * hi_b), 205, "mean state degenerate\n%d of %d planets\n(%d of %d with $R<1.6\\,R_\\oplus$)"
        % (n_deg, n_all, n_deg_small, n_small), fontsize=5.8, ha="center", va="top", zorder=5,
        bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.85))
ax.text(0.0115, 205, "inside Alfvén\nsurface", fontsize=5.8, va="top")
ax.set_xscale("log"); ax.set_xlim(0.01, 3); ax.set_ylim(0, 215)
ax.set_xlabel("orbital distance $a$ (AU)", labelpad=1.5); ax.set_ylabel("number of planets")
ax.legend(loc="upper right", fontsize=5.8)
label(ax, "d", x=-0.045, y=1.03)
save(fig, "fig5_exoplanets")
print(f"Sun-like hosts: {n_all} planets ({n_small} with R<1.6 RE); in {lo_b:.3f}-{hi_b:.3f} AU: {n_deg} ({n_deg_small}); "
      f"inside {rA[1]:.3f} AU: {int((sun_like & (A < rA[1])).sum())}")
print(f"fixed theta_c=5: {a[deg_fix].min():.3f}-{a[deg_fix].max():.3f} AU; "
      f"degenerate mean state (theta_pl < theta_c,closure R*=1.5, M_A>1): {lo_b:.3f}-{hi_b:.3f} AU; "
      f"theta_c there {thc_a[deg].min():.0f}-{thc_a[deg].max():.0f} deg; M_A {MA[deg].min():.2f}-{MA[deg].max():.2f}")
for nm, ap in A_PLANET.items():
    m = alfven_mach_planet(ap, VW, N1, BR1)
    print(f"{nm}: M_A={m:.1f}, theta_c,closure={theta_c_closure_deg(m, 1.5):.1f}-{theta_c_closure_deg(m, 1.5, "neubauer"):.1f} deg, "
          f"theta_pl={cone_angle_eff_deg(ap, VW):.1f}")
for fB in (1, 3, 10):
    m = alfven_mach_planet(a, VW, N1, BR1 * fB)
    print(f"B x{fB}: M_A=1 at {a[np.argmin(abs(m - 1))]:.3f} AU")
