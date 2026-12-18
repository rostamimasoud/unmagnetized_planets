"""Extended Data Fig. 1: Pedersen conductance of the dayside Martian ionosphere from the Chapman-layer model.
a, model profiles; b, Pedersen conductivity for degenerate and nominal fields; c, height-integrated conductance
and d, the corresponding induction critical angle versus solar activity and solar zenith angle."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import mu0, GEN, R_STAR
from dimag.ionosphere import (neutral_density, electron_density, electron_temperature, pedersen_conductivity,
                              pedersen_conductance)
from dimag.physics import theta_c_deg
from dimag.plotting import plt, C, DOUBLE, MM, label, save

z = np.linspace(90e3, 500e3, 2000)
fig = plt.figure(figsize=(DOUBLE, 120 * MM))
gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42, left=0.07, right=0.93, top=0.94, bottom=0.08)

ax = fig.add_subplot(gs[0, 0])
ax.plot(neutral_density(z) / 1e6, z / 1e3, color="k", lw=1.1)
ax.text(3e5, 268, r"CO$_2$", fontsize=6.2, va="bottom")
for sza, ls in ((0, "-"), (60, "--"), (80, ":")):
    ax.plot(electron_density(z, sza, 100) / 1e6, z / 1e3, color=C["blue"], ls=ls, lw=1.1,
            label=r"$n_e$, SZA %d°" % sza)
ax.set_xscale("log"); ax.set_xlim(1e1, 1e13); ax.set_ylim(90, 500)
ax.set_xlabel(r"density (cm$^{-3}$)"); ax.set_ylabel("altitude (km)")
ax2 = ax.twiny()
ax2.plot(electron_temperature(z), z / 1e3, color=C["red"], lw=1.1, ls="-.")
ax2.text(1750, 196, r"$T_e$", fontsize=6.5, color=C["red"], va="top")
ax2.set_xlabel(r"electron temperature $T_e$ (K)", color=C["red"], labelpad=4); ax2.tick_params(axis="x", colors=C["red"])
ax2.spines["top"].set_visible(True); ax2.spines["top"].set_color(C["red"]); ax2.set_xlim(0, 4000)
ax.legend(loc="upper center", fontsize=5.6, bbox_to_anchor=(0.45, 1.0))
label(ax, "a", x=-0.2, y=1.16)

ax = fig.add_subplot(gs[0, 1])
for B, col in ((2.5e-9, "k"), (30e-9, C["blue"])):
    ax.plot(pedersen_conductivity(z, B, electrons=False), z / 1e3, color=col, ls="--", lw=1.0,
            label=r"ions, $B=%g$ nT" % (B * 1e9))
    ax.plot(pedersen_conductivity(z, B), z / 1e3, color=col, ls="-", lw=1.1, label=r"ions + electrons, $B=%g$ nT" % (B * 1e9))
ax.axvspan(0.1, 1.5, color="#E0E0E0", lw=0, zorder=0)
ax.text(0.39, 330, "published\npeak range", fontsize=5.8, ha="center", va="top")
ax.set_xscale("log"); ax.set_xlim(1e-5, 30); ax.set_ylim(90, 500)
ax.set_xlabel(r"Pedersen conductivity $\sigma_P$ (S m$^{-1}$)"); ax.set_ylabel("altitude (km)")
ax.legend(loc="upper left", fontsize=5.6, bbox_to_anchor=(0.0, 1.0))
label(ax, "b", x=-0.2, y=1.02)

F = np.linspace(65, 250, 38)
SZA = np.linspace(0, 85, 35)
S = np.array([[pedersen_conductance(2.5e-9, s, f) for f in F] for s in SZA])
TC = theta_c_deg(mu0 * S * GEN["V0"] / R_STAR[1])
for k, (Z, lab, levels, fmt) in enumerate(((np.log10(S), r"$\log_{10}\Sigma_P$ (S)", [4.9, 5.0, 5.1], "%.1f"),
                                          (TC, r"$\theta_c$ (deg), $R_*=2$", [0.002, 0.003], "%.3f"))):
    ax = fig.add_subplot(gs[1, k])
    pc = ax.pcolormesh(F, SZA, Z, cmap="cividis", shading="gouraud", rasterized=True)
    cs = ax.contour(F, SZA, Z, levels=levels, colors="k", linewidths=0.5)
    ax.clabel(cs, fontsize=5.5, fmt=fmt, inline_spacing=2)
    cb = fig.colorbar(pc, ax=ax, pad=0.03, fraction=0.06)
    cb.set_label(lab, fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.set_xlabel(r"$F_{10.7}$ (sfu)"); ax.set_ylabel("solar zenith angle (deg)")
    label(ax, "c" if k == 0 else "d", x=-0.2, y=1.02)
save(fig, "extfig1_conductance", dpi=600)
print("Sigma range %.3g-%.3g S; theta_c range %.3g-%.3g deg" % (S.min(), S.max(), np.nanmin(TC), np.nanmax(TC)))
print("peak sigma 2.5 nT: %.2f S/m, 30 nT: %.2f S/m" % (pedersen_conductivity(z, 2.5e-9).max(),
                                                       pedersen_conductivity(z, 30e-9).max()))
print("Sigma(30 nT, SZA 0, F100): %.3g S, ions only %.3g S" % (pedersen_conductance(30e-9), pedersen_conductance(30e-9, electrons=False)))
