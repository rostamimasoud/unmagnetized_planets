"""Fig. 2: the induction switch. a, regime diagram; b, dayside field across the switch; c, obstacle ratio and
Poynting-flux fraction; d, Hall scale versus pickup gyroradii and simulation grid spacing."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import EVENT, GEN, THETA_C_FID, THETA_C_UPPER, M_ION, RM, TE_NOM, TE_RANGE, H_NOM, H_RANGE, mu0
from dimag.physics import (theta_c_deg, theta_A_deg, alfven_speed, pileup_ratio, hall_scale, larmor_radius,
                           sigma_over_rstar_calibrated, poynting_fraction, theta_c_closure_deg, alfven_conductance)
from dimag.ionosphere import pedersen_conductance
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save

ev = EVENT
MA = ev["V0"] / alfven_speed(ev["B0"], ev["n0"])
V0, B0 = GEN["V0"], GEN["B0"]
C_cal = 1.0 / np.sin(np.radians(THETA_C_FID))
from dimag.physics import cone_angle_eff_deg
TH_NOM = float(cone_angle_eff_deg(1.524, 400e3))                    # mean aberrated Parker angle                       # calibrated induction capacity
thA = theta_A_deg(TE_NOM, H_NOM, V0, B0)
thA_lo = theta_A_deg(TE_RANGE[0], H_RANGE[1], V0, B0)
thA_hi = theta_A_deg(TE_RANGE[1], H_RANGE[0], V0, B0)
# bare ionospheric column of the Chapman model (degenerate field 2.5 nT), ions only to ions plus electrons
S_bare = (pedersen_conductance(2.5e-9, 60, 70, electrons=False), pedersen_conductance(2.5e-9, 0, 200))
C_bare = (mu0 * S_bare[0] * V0 / 2.0, mu0 * S_bare[1] * V0 / 1.5)

fig = plt.figure(figsize=(DOUBLE, 128 * MM))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.08)

# ------------------------------------------------------------------ a regime diagram
ax = fig.add_subplot(gs[0, 0])
Cmin, Cmax, tmin, tmax = 0.1, 1e5, 2e-3, 90.0
cap = np.logspace(0, np.log10(Cmax), 1200)
thc = theta_c_deg(cap)
capL = np.logspace(np.log10(Cmin), 0, 40)
ax.fill_between(cap, thc, tmax, color=FILL["nominal"], lw=0, zorder=0)
ax.fill_between(cap, np.minimum(thA, thc), thc, color=FILL["degenerate"], lw=0, zorder=0)
ax.fill_between(cap, tmin, np.minimum(thA, thc), color="#A8A8A8", lw=0, zorder=0)
ax.fill_between(capL, tmin, tmax, color=FILL["permanent"], lw=0, zorder=0)
ax.plot(cap, thc, color="k", lw=1.4, zorder=3)
ax.axvline(1.0, color="k", lw=0.8, ls="--", zorder=3)
for t, lw, ls in ((thA, 1.0, "-"), (thA_lo, 0.6, ":"), (thA_hi, 0.6, ":")):
    cm = min(1.0 / np.sin(np.radians(t)), Cmax)
    ax.plot([Cmin, cm], [t, t], color=C["red"], lw=lw, ls=ls, zorder=3)
# bare ionospheric column
ax.axvspan(C_bare[0], C_bare[1], ymin=0.0, ymax=1.0, facecolor="none", edgecolor="k", hatch="////", lw=0.0, zorder=1)
ax.text(np.sqrt(C_bare[0] * C_bare[1]), 30, "ionospheric\ncolumn", fontsize=6, ha="center", va="center", zorder=6,
        bbox=dict(fc="w", ec="none", pad=0.6))
# Alfven-closure hypothesis: sin(theta_c) = m*/M_A, i.e. capacity M_A/m* (R* = 3/2, two closure forms)
from dimag.physics import m_star
Cl = MA / m_star(1.5, "neubauer"); Ch = MA / m_star(1.5, "low")
ax.axvspan(Cl, Ch, facecolor=(0.0, 0.62, 0.45, 0.30), edgecolor=C["green"], hatch="\\\\\\", lw=0.8, zorder=2)
ax.text(Ch * 1.12, 0.004, "Alfvén closure,\n2 Jul 2018", fontsize=5.8, color="#00664a", va="bottom")
# Mars: fiducial transition at THETA_C_FID, bracketed by 4 and 10 deg
C4, C10 = 1 / np.sin(np.radians(4.0)), 1 / np.sin(np.radians(THETA_C_UPPER))
ax.errorbar([C_cal], [TH_NOM], xerr=[[C_cal - C10], [C4 - C_cal]], fmt="o", color=C["blue"], ms=4, capsize=2, lw=0.9,
            zorder=6)
ax.plot([C_cal], [4.0], marker="*", color=C["blue"], ms=6.5, mec="k", mew=0.4, zorder=7)
ax.annotate("", xy=(C_cal, 5.6), xytext=(C_cal, 50), arrowprops=dict(arrowstyle="-|>", color=C["blue"], lw=0.7,
                                                                      mutation_scale=6), zorder=5)
ax.text(C_cal * 2.9, TH_NOM, "Mars, mean Parker", fontsize=6, color=C["blue"], va="center")
ax.text(C_cal / 1.5, 6.0, "2 Jul 2018", fontsize=6, color=C["blue"], va="center", ha="right")
ax.text(60, 20, "nominal", fontsize=6.5, ha="center", fontweight="bold")
ax.text(4.0, 0.5, "degenerate", fontsize=6.5, ha="center", fontweight="bold")
ax.text(60, 0.02, "near-parallel", fontsize=6.5, ha="center", fontweight="bold")
ax.text(0.30, 0.045, "perma-\nnently\ndegen-\nerate", fontsize=5.8, ha="center", va="center", fontweight="bold", color="w")
ax.text(40, thA * 1.25, r"$\theta_A$", fontsize=6.5, color=C["red"], ha="center", va="bottom")
ax.text(260, 0.45, r"$\theta_c$", fontsize=7, ha="left", va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(Cmin, Cmax); ax.set_ylim(tmin, tmax)
ax.set_xlabel(r"induction capacity $\mu_0\Sigma V_0/R_*$")
ax.set_ylabel(r"cone angle $\theta$ (deg)")
ax.set_yticks([0.01, 0.1, 1, 10, 90]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "90"])
sec = ax.secondary_xaxis("top", functions=(lambda c: c / (mu0 * V0), lambda s: s * mu0 * V0))
sec.set_xlabel(r"$\Sigma/R_*$ (S) for $V_0=400$ km s$^{-1}$", labelpad=2)
label(ax, "a", x=-0.15, y=1.10)

# ------------------------------------------------------------------ b dayside field across the switch
ax = fig.add_subplot(gs[0, 1])
th = np.linspace(0.05, 60, 2400)
for kap, ls in ((0.5, "-"), (0.13, "--")):
    ax.plot(th, pileup_ratio(th, C_cal, MA, kap), color="k", ls=ls, lw=1.1,
            label=r"$\theta_c=%g$°, $\kappa=%.2g$" % (THETA_C_FID, kap))
for tc, col, ls in ((THETA_C_UPPER, C["red"], "-."), (2.5, C["blue"], ":")):
    ax.plot(th, pileup_ratio(th, 1 / np.sin(np.radians(tc)), MA, 0.5), color=col, ls=ls, lw=1.1,
            label=r"$\theta_c=%g$°, $\kappa=0.5$" % tc)
ax.errorbar([4.0], [1.0], xerr=[[0.0], [3.0]], fmt="*", color="k", ms=7, capsize=2, lw=0.8, zorder=5)
ax.text(7.6, 0.55, "2 Jul 2018", fontsize=6, va="center")
ax.axhline(1.0, color=C["grey"], lw=0.5, ls=":")
ax.set_xlim(0, 20); ax.set_ylim(0, 9.5)
ax.set_xlabel(r"cone angle $\theta$ (deg)")
ax.set_ylabel(r"dayside field $B/B_0$")
ax.legend(loc="lower right", fontsize=6, bbox_to_anchor=(1.0, 0.06))
ax.text(19.5, 7.9, r"$M_A=%.1f$" % MA, fontsize=6.3, ha="right", va="top")
label(ax, "b", x=-0.13, y=1.02)

# ------------------------------------------------------------------ c obstacle ratio and Poynting fraction
ax = fig.add_subplot(gs[1, 0])
th = np.linspace(0.05, 90, 3000)
O_hi = pileup_ratio(th, C_cal, MA, 0.5) ** 2 / (2 * MA ** 2)
O_lo = pileup_ratio(th, C_cal, MA, 0.13) ** 2 / (2 * MA ** 2)
S = poynting_fraction(th, MA)
ax.fill_between(th, O_lo, O_hi, color=FILL["degenerate"], lw=0)
ax.plot(th, O_hi, color="k", lw=1.1, label=r"obstacle ratio, $\kappa=0.5$")
ax.plot(th, O_lo, color="k", lw=1.0, ls="--", label=r"obstacle ratio, $\kappa=0.13$")
ax.plot(th, S, color=C["blue"], lw=1.1, ls="-.", label=r"Poynting fraction $2\sin^2\theta/M_A^2$")
ax.axhline(1 / (2 * MA ** 2), color=C["grey"], lw=0.6, ls=":")
ax.text(0.6, 1 / (2 * MA ** 2) * 1.25, r"$1/(2M_A^2)$", fontsize=6.2, color="#555555", ha="left", va="bottom")
ax.axvline(THETA_C_FID, color="k", lw=0.5, ls=":")
ax.text(5.5, 2e-6, r"$\theta_c$", fontsize=6.8)
ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlim(0.5, 90); ax.set_ylim(1e-6, 2)
ax.set_xticks([1, 10, 90]); ax.set_xticklabels(["1", "10", "90"])
ax.set_xlabel(r"cone angle $\theta$ (deg)")
ax.set_ylabel("obstacle ratio and Poynting fraction")
ax.legend(loc="lower right", fontsize=6, bbox_to_anchor=(1.0, 0.07))
label(ax, "c", x=-0.15, y=1.02)

# ------------------------------------------------------------------ d Hall scale
ax = fig.add_subplot(gs[1, 1])
th = np.logspace(np.log10(0.3), np.log10(90), 400)
ax.axvspan(0.3, THETA_C_FID, color=FILL["degenerate"], lw=0, zorder=0)
for ne, ls, lab, tx, f in ((ev["n0"], "-", r"$L_H$, $n_e=1.35$ cm$^{-3}$", 22, 1.5),
                          (5e6, "--", r"$L_H$, 5 cm$^{-3}$", 0.9, 0.3),
                          (5e7, ":", r"$L_H$, 50 cm$^{-3}$", 0.33, 0.38)):
    ax.plot(th, hall_scale(ev["B0"], ne, ev["V0"], th) / 1e3, color="k", ls=ls, lw=1.1)
    ax.text(tx, hall_scale(ev["B0"], ne, ev["V0"], tx) / 1e3 * f, lab, fontsize=5.8, ha="left",
            va="bottom" if f > 1 else "top")
for sp, col, ls, lab, tx, f, va in (("O+", C["red"], "-.", r"O$^+$ gyroradius", 14, 0.33, "top"),
                                    ("O2+", C["blue"], (0, (5, 1.5, 1, 1.5, 1, 1.5)), r"O$_2^+$ gyroradius", 5.0, 1.6,
                                     "bottom")):
    ax.plot(th, larmor_radius(M_ION[sp], ev["V0"], th, ev["B0"]) / 1e3, color=col, ls=ls, lw=1.1)
    ax.text(tx, larmor_radius(M_ION[sp], ev["V0"], tx, ev["B0"]) / 1e3 * f, lab, fontsize=5.8, color=col,
            ha="left" if sp == "O+" else "right", va=va)
ax.axhline(350, color=C["green"], lw=0.9, ls=(0, (1, 1)))
ax.text(15, 400, "hybrid grid, 350 km", fontsize=5.8, color="#00664a", va="bottom")
ax.axhline(RM / 1e3, color=C["grey"], lw=0.6)
ax.text(40, RM / 1e3 * 1.15, r"$R_M$", fontsize=6.3, color="#555555", va="bottom")
ax.axvline(4.0, color=C["grey"], lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.3, 90); ax.set_ylim(3, 6e4)
ax.set_xticks([1, 10, 90]); ax.set_xticklabels(["1", "10", "90"])
ax.set_xlabel(r"cone angle $\theta$ (deg)")
ax.set_ylabel("length scale (km)")

label(ax, "d", x=-0.13, y=1.02)
save(fig, "fig2_induction_switch")
print(f"bare column {S_bare[0]:.3g}-{S_bare[1]:.3g} S, capacity {C_bare[0]:.3g}-{C_bare[1]:.3g}, "
      f"theta_c,bare {theta_c_deg(C_bare[1]):.3g}-{theta_c_deg(C_bare[0]):.3g} deg; calibrated Sigma/R* "
      f"{sigma_over_rstar_calibrated():.2f} S")
