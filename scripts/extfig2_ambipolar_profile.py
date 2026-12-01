"""Extended Data Fig. 2: altitude dependence of the ambipolar balance. a, ambipolar field from the total electron
pressure gradient; b, ambipolar critical angle; c, Lambda at the 4-deg event cone angle."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import EVENT, kB, e
from dimag.ionosphere import electron_density, electron_temperature
from dimag.plotting import plt, C, DOUBLE, MM, label, save

z = np.linspace(110e3, 600e3, 4000)
V0, B0 = EVENT["V0"], EVENT["B0"]
cases = (("model", 0, 1.0, "k", "-"),
         ("$H_p=25$ km", 0, 1.0, C["blue"], "--"),
         (r"$T_e\times5$", 0, 5.0, C["red"], "-."),
         ("isothermal 0.2 eV", 0, None, C["green"], ":"))
fig = plt.figure(figsize=(DOUBLE, 66 * MM))
gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.07, right=0.99, top=0.9, bottom=0.17)
axs = [fig.add_subplot(gs[i]) for i in range(3)]
for lab, sza, fT, col, ls in cases:
    ne = electron_density(z, sza, 100, H_p=25e3) if "H_p" in lab else electron_density(z, sza, 100)
    Te = np.full_like(z, 0.2 * e / kB) if fT is None else fT * electron_temperature(z)
    pe = ne * kB * Te
    Eamb = np.abs(np.gradient(pe, z)) / (ne * e)
    sinA = np.clip(Eamb / (V0 * B0), 0, 1)
    thA = np.degrees(np.arcsin(sinA))
    Lam = np.sin(np.radians(EVENT["theta_deg"])) / np.maximum(sinA, 1e-12)
    axs[0].plot(Eamb * 1e6, z / 1e3, color=col, ls=ls, lw=1.1, label=lab)
    axs[1].plot(thA, z / 1e3, color=col, ls=ls, lw=1.1)
    axs[2].plot(Lam, z / 1e3, color=col, ls=ls, lw=1.1)
axs[0].set_xscale("log"); axs[0].set_xlim(1e-2, 1e3)
axs[0].set_xlabel(r"$|\nabla p_e|/(n_ee)$ ($\mu$V m$^{-1}$)")
axs[0].axvline(V0 * B0 * np.sin(np.radians(EVENT["theta_deg"])) * 1e6, color=C["grey"], lw=0.7, ls=(0, (1, 1)))
axs[0].text(V0 * B0 * np.sin(np.radians(EVENT["theta_deg"])) * 1e6 * 1.15, 585, r"$E_{\rm conv}$ at 3.6°",
            fontsize=5.8, va="top", color="#444444")
axs[0].legend(loc="upper left", fontsize=5.6, bbox_to_anchor=(0.0, 0.8))
axs[1].set_xscale("log"); axs[1].set_xlim(1e-4, 90)
axs[1].axvline(EVENT["theta_deg"], color=C["grey"], lw=0.7, ls=(0, (1, 1)))
axs[1].set_xlabel(r"ambipolar critical angle $\theta_A$ (deg)")
axs[2].set_xscale("log"); axs[2].set_xlim(1e-2, 1e4)
axs[2].axvline(1, color=C["grey"], lw=0.7, ls=(0, (1, 1)))
axs[2].set_xlabel(r"$\Lambda=E_{\rm conv}/E_{\rm amb}$ at 3.6°")
for k, ax in enumerate(axs):
    ax.set_ylim(110, 600)
    ax.set_ylabel("altitude (km)")
    label(ax, "abc"[k], x=-0.22, y=1.02)
save(fig, "extfig2_ambipolar_profile")
ne = electron_density(z, 0, 100); Te = electron_temperature(z)
Eamb = np.abs(np.gradient(ne * kB * Te, z)) / (ne * e)
for zz in (150e3, 200e3, 250e3, 300e3, 400e3):
    i = np.argmin(abs(z - zz))
    print(f"z={zz/1e3:.0f} km: Te={Te[i]:.0f} K, E_amb={Eamb[i]*1e6:.2f} uV/m, theta_A={np.degrees(np.arcsin(Eamb[i]/(V0*B0))):.3f} deg")
