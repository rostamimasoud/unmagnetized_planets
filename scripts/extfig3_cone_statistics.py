"""Extended Data Fig. 3: cone-angle statistics at Mars. a, distribution of the axial cone angle for a mixture of
nominal and radial IMF directions calibrated to 2% of cone angles below 10 deg; b, degenerate fraction versus
the induction angle for three shapes of the radial population, compared with isotropic directions."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import THETA_C_FID, THETA_C_UPPER
from dimag.physics import cone_angle_eff_deg
from dimag.statistics import mixture_angles, calibrate_weight, isotropic_fraction, fisher_about
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save

th_nom = cone_angle_eff_deg(1.524, 400e3)
KR = ((5.0, C["blue"], "--"), (20.0, "k", "-"), (60.0, C["red"], "-."))
fig = plt.figure(figsize=(DOUBLE * 0.8, 64 * MM))
gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.09, right=0.98, top=0.9, bottom=0.18)

ax = fig.add_subplot(gs[0])
w20 = calibrate_weight(20.0, theta_nom_deg=th_nom)
ang = mixture_angles(w20, 20.0, th_nom)
bins = np.arange(0, 91, 2)
ax.hist(ang, bins=bins, density=True, color=FILL["degenerate"], edgecolor="k", lw=0.4, label="mixture")
ax.hist(fisher_about(th_nom, 0.5, 1000000, 9), bins=bins, density=True, histtype="step", color=C["blue"], lw=0.9,
        ls="--", label="nominal population only")
ax.axvline(th_nom, color=C["grey"], lw=0.7, ls=":")
ax.text(th_nom + 1, 0.0186, "mean Parker direction", fontsize=5.8, color="#444444", va="top")
ax.set_xlim(0, 90); ax.set_ylim(0, 0.0195)
ax.set_xlabel(r"cone angle $\theta$ (deg)"); ax.set_ylabel(r"probability density (deg$^{-1}$)")
ax.legend(loc="upper left", fontsize=5.8)
label(ax, "a", x=-0.2, y=1.02)

ax = fig.add_subplot(gs[1])
tc = np.linspace(0.5, 20, 60)
res = {}
for kr, col, ls in KR:
    w = calibrate_weight(kr, theta_nom_deg=th_nom)
    a = mixture_angles(w, kr, th_nom)
    f = np.array([np.mean(a < t) for t in tc])
    res[kr] = (w, {t: np.mean(a < t) for t in (2.5, 4.0, 4.9, 5.0, 6.6, 10.0)})
    ax.plot(tc, f * 100, color=col, ls=ls, lw=1.1, label=r"radial population, $k_r=%g$" % kr)
ax.plot(tc, isotropic_fraction(tc) * 100, color=C["grey"], lw=1.0, ls=":", label=r"isotropic, $1-\cos\theta_c$")
ax.axvspan(4, THETA_C_UPPER, color=FILL["band"], lw=0, zorder=0)
ax.axvline(THETA_C_FID, color=C["grey"], lw=0.6, ls=":")
ax.plot([10], [2.0], "o", ms=3.5, mfc="w", mec="k", mew=0.8, zorder=5)
ax.text(10.6, 1.6, "2% of orbits\nbelow 10°", fontsize=5.8, va="top")
ax.set_yscale("log"); ax.set_xlim(0, 20); ax.set_ylim(1e-2, 20)
ax.set_xlabel(r"induction critical angle $\theta_c$ (deg)"); ax.set_ylabel(r"degenerate fraction $f_{\rm deg}$ (%)")
ax.legend(loc="lower right", fontsize=5.6)
label(ax, "b", x=-0.2, y=1.02)
save(fig, "extfig3_cone_statistics")
print(f"theta_nom={th_nom:.1f}")
for kr, (w, d) in res.items():
    print(f"k_r={kr}: w={w:.4f}; " + ", ".join(f"f({t})={v*100:.2f}%" for t, v in d.items()))
print("isotropic:", ", ".join(f"f({t})={isotropic_fraction(t)*100:.2f}%" for t in (2.5, 4, 5, 10)))
