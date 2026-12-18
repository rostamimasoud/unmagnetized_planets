"""Fig. 6: a weakened terrestrial dipole. a, Chapman-Ferraro stand-off distance versus dipole moment;
b, Pedersen conductance of the weak-field Earth and its induction capacity."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import mu0, THETA_C_FID, R_STAR
from dimag.physics import magnetopause_RE, critical_moment, sigma_over_rstar_calibrated
from dimag.plotting import plt, C, FILL, DOUBLE, MM, label, save

M = np.logspace(-4, np.log10(2), 300)
fig = plt.figure(figsize=(DOUBLE * 0.82, 66 * MM))
gs = fig.add_gridspec(1, 2, wspace=0.36, left=0.08, right=0.98, top=0.9, bottom=0.17)

# ------------------------------------------------------------------ a stand-off distance
ax = fig.add_subplot(gs[0])
ax.axhspan(0.9, 1.1, color=FILL["nearpar"], lw=0, zorder=0)
ax.axhspan(1.1, 2.0, color=FILL["band"], lw=0, zorder=0)
ax.text(1.3e-4, 1.0, "induced", fontsize=6, va="center")
ax.text(1.3e-4, 1.45, "transitional", fontsize=6, va="center")
for p, ls, lab in ((1e-9, ":", "1 nPa"), (2e-9, "-", "2 nPa (present)"), (2e-8, "--", "20 nPa"),
                   (2e-7, "-.", "200 nPa")):
    ax.plot(M, magnetopause_RE(M, p), color="k", ls=ls, lw=1.1, label=r"$p_{\rm dyn}=$ " + lab)
    ax.plot([critical_moment(p)], [1.1], "o", ms=3.2, color="k", zorder=5)
ax.axhline(1.1, color=C["red"], lw=0.8)
for (m0, m1), lab, x in (((0.5, 0.7), "Archean", 0.59), ((0.07, 0.13), "Ediacaran", 0.095),
                          ((0.02, 0.06), "excursions", 0.035)):
    ax.axvspan(m0, m1, color=C["sky"], alpha=0.25, lw=0)
    ax.text(x, 0.95, lab, fontsize=5.6, ha="center", va="bottom", rotation=90) if False else None
    ax.text(x, 17.5, lab, fontsize=5.6, ha="center", va="top", rotation=90,
            bbox=dict(fc="w", ec="none", pad=0.4, alpha=0.9))
ax.axvline(1.0, color=C["grey"], lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e-4, 2); ax.set_ylim(0.9, 18)
ax.set_yticks([1, 2, 5, 10]); ax.set_yticklabels(["1", "2", "5", "10"])
ax.set_xlabel(r"dipole moment $M/M_0$")
ax.set_ylabel(r"stand-off distance $R_{\rm mp}/R_E$")
ax.legend(loc="upper left", fontsize=5.8, bbox_to_anchor=(0.0, 0.93))
label(ax, "a", x=-0.18, y=1.02)

# ------------------------------------------------------------------ b conductance of a weak-field Earth
ax = fig.add_subplot(gs[1])
B_now = 3.0e-5                                  # field in the dayside E region today [T]
B = np.logspace(-9, np.log10(B_now), 300)
for beta, ls in ((0.2, "-"), (0.5, "--")):
    for S0, col in ((5.0, "k"), (10.0, C["blue"])):
        S = S0 * (B / B_now) ** (beta - 1)
        ax.plot(B * 1e9, S, color=col, ls=ls, lw=1.0,
                label=r"$\Sigma_0=%d$ S, $\beta=%.1f$" % (S0, beta))
ax.axhline(1 / (mu0 * 4e5), color=C["red"], lw=0.8, ls=":")
ax.text(1.3, 1 / (mu0 * 4e5) * 1.2, r"$1/(\mu_0V_0)$", fontsize=6, color=C["red"], va="bottom")
Scal = sigma_over_rstar_calibrated(THETA_C_FID)
ax.axhspan(Scal * R_STAR[0], Scal * R_STAR[1], color=FILL["degenerate"], lw=0)
ax.text(1.3, Scal * R_STAR[1] * 1.15, "Mars, calibrated effective", fontsize=6, color="#444444", va="bottom")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 3e4); ax.set_ylim(0.5, 1e5)
ax.set_xlabel(r"field in the current layer $B$ (nT)")
ax.set_ylabel(r"Pedersen conductance $\Sigma_P$ (S)")
ax.legend(loc="upper right", fontsize=5.6)
label(ax, "b", x=-0.18, y=1.02)
save(fig, "fig6_weak_dipole")
for p in (2e-9, 2e-7):
    print(f"pdyn={p*1e9:.0f} nPa: Rmp0={magnetopause_RE(1, p):.2f} RE, critical moment {critical_moment(p):.2e}")
for m in (0.03, 0.1):
    print(f"M/M0={m}: Rmp={magnetopause_RE(m, 2e-9):.1f} RE")
for beta in (0.2, 0.5):
    print("beta", beta, "Sigma at 30 nT:", [round(S0 * (30e-9 / B_now) ** (beta - 1)) for S0 in (5, 10)])
