"""Fig. 4: planetary O+ in the fields of the degenerate state (2 July 2018, theta = 4 deg).
a, b, change of |B| in the excluded-field model with in-plane field lines (X-Y and Y-Z planes); c, largest change
of |B| by the exclusion versus cone angle; d-f, steady-state O+ column density for thermal electrons (Gamma = 1)
in three orthogonal projections, with the mean ion flow direction; g-i, the same for heated electrons (Gamma = 25)."""
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm
import _setup  # noqa: F401
from dimag.constants import EVENT, M_ION, PLANETS, THETA_C_FID
from dimag.physics import escape_energy_eV
from dimag.testparticle import column_maps, field_perturbation
from dimag.plotting import plt, C, FILL, GREENS, DOUBLE, MM, label, save, planet, direction_key

P = PLANETS["Mars"]
R, a_obs = P["R"], P["R"] + P["h_exo"]
V0, B0, TH = EVENT["V0"], EVENT["B0"], 4.0
Ee = escape_energy_eV(P["M"], R, P["h_exo"], M_ION["O+"])
XL, YL, ZL = (12.0, -4.0), (-3.0, 17.0), (-3.0, 4.0)          # plotted ranges (R_M); X increases to the left
edges = dict(x=np.linspace(-4, 12, 161), y=np.linspace(-3, 17, 201), z=np.linspace(-3, 4, 71))
maps = {G: column_maps(M_ION["O+"], TH, V0, B0, G * Ee, R, P["M"], edges=edges, n_launch=6000, t_max=4000.0)
        for G in (1.0, 25.0)}
norm = LogNorm(1e9, 3e11)
W, H = DOUBLE / MM, 139.0                                      # figure size (mm)
fig = plt.figure(figsize=(W * MM, H * MM))
S = 2.7                                                         # map scale (mm per R_M), equal in all projections


def box(l, b, w, h):
    return fig.add_axes([l / W, b / H, w / W, h / H])


def arrows(ax, m, plane, flip=False, thr=3e9):
    """Mean ion flow direction in 1 R_M blocks where the column exceeds thr (cm^-2); unit length."""
    N, e1, e2, U1, U2, b1, b2 = m[plane]
    c1, c2 = 0.5 * (b1[1:] + b1[:-1]), 0.5 * (b2[1:] + b2[:-1])
    k1 = int(round((b1[1] - b1[0]) / (e1[1] - e1[0])))
    k2 = int(round((b2[1] - b2[0]) / (e2[1] - e2[0])))
    Nb = N[:len(c1) * k1, :len(c2) * k2].reshape(len(c1), k1, len(c2), k2).mean(axis=(1, 3)) / 1e4
    A1, A2 = np.meshgrid(c1, c2, indexing="ij")
    sp = np.hypot(U1, U2)
    ok = (Nb > thr) & (sp > 0) & (A1 ** 2 + A2 ** 2 > 1.4 ** 2)
    u, w = U1 / np.where(sp > 0, sp, 1), U2 / np.where(sp > 0, sp, 1)
    if flip:                                                    # axes drawn as (second, first) coordinate
        A1, A2, u, w = A2, A1, w, u
    ax.quiver(A1[ok], A2[ok], u[ok], w[ok], color="w", edgecolor="k", linewidth=0.25, scale=1 / 0.55,
              scale_units="xy", angles="xy", width=0.012, headwidth=4.0, headlength=4.0, headaxislength=3.6,
              pivot="middle", zorder=8)


def colmap(ax, m, plane, flip=False):
    N, e1, e2 = m[plane][:3]
    Z = np.ma.masked_less(N / 1e4, norm.vmin)
    if flip:
        return ax.pcolormesh(e2, e1, Z, cmap=GREENS, norm=norm, shading="flat", rasterized=True)
    return ax.pcolormesh(e1, e2, Z.T, cmap=GREENS, norm=norm, shading="flat", rasterized=True)


# ------------------------------------------------------------------ a, b field of the excluded-field model
dnorm = SymLogNorm(linthresh=0.003, linscale=0.6, vmin=-0.06, vmax=0.06, base=10)
u = np.linspace(-4.5, 4.5, 361)
TOP, SZ = 100.0, 32.0
specs = (("xy", "a", "X", "Y", 12.0, [("Sun", "left"), ("B", "left"), ("E", "in")]),
         ("yz", "b", "Y", "Z", 56.0, [("Sun", "out"), ("B", "out"), ("E", "up")]))
for pl, lab, h1, h2, left, key in specs:
    ax = box(left, TOP, SZ, SZ)
    dB, B1, B2 = field_perturbation(TH, B0, a_obs, pl, u * R, u * R)
    pc_b = ax.pcolormesh(u, u, dB.T, cmap="PuOr_r", norm=dnorm, shading="auto", rasterized=True)
    lev = [-0.03, -0.01, -0.003, 0.003, 0.01, 0.03]
    ax.contour(u, u, dB.T, levels=lev, colors="k", linewidths=0.35, linestyles=["--" if v < 0 else "-" for v in lev])
    bg = (B0 * np.cos(np.radians(TH)), B0 * np.sin(np.radians(TH))) if pl == "xy" else (B0 * np.sin(np.radians(TH)), 0.0)
    sB1, sB2 = np.where(np.isfinite(dB), B1, bg[0]), np.where(np.isfinite(dB), B2, bg[1])
    ax.streamplot(u, u, sB1.T, sB2.T, color="#555555", linewidth=0.35, density=0.55, arrowsize=0.45, zorder=3,
                  broken_streamlines=False)
    planet(ax, sun=(1, 0) if pl == "xy" else "front", ring=a_obs / R, zorder=6)
    ax.set_aspect("equal")
    ax.set_xlim(*((4.5, -4.5) if pl == "xy" else (-4.5, 4.5))); ax.set_ylim(-4.5, 4.5)
    ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(r"$%s_{\rm MSE}$ ($R_{\rm M}$)" % h1, labelpad=1.5)
    ax.set_ylabel(r"$%s_{\rm MSE}$ ($R_{\rm M}$)" % h2, labelpad=1.0)
    direction_key(ax, key, x=0.0, y=1.02, dx=0.33, fs=5.6)
    label(ax, lab, x=-0.30, y=1.10)
cax = box(90.5, TOP, 2.2, SZ)
cb = fig.colorbar(pc_b, cax=cax, ticks=[-0.03, -0.01, -0.003, 0, 0.003, 0.01, 0.03])
cb.ax.set_yticklabels(["−3", "−1", "−0.3", "0", "0.3", "1", "3"])
cb.set_label(r"$|\mathbf{B}|/B_0-1$ (%)", fontsize=6.2, labelpad=1.5)
cb.ax.tick_params(labelsize=5.6, direction="in")

# ------------------------------------------------------------------ c largest change of |B| versus cone angle
ax = box(118.0, TOP, 62.0, SZ)
ths = np.array([0.5, 1, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 55, 70, 90])
uu = np.linspace(-3, 3, 241) * R
dec, inc = [], []
for t in ths:
    d = field_perturbation(t, B0, a_obs, "xy", uu, uu)[0]
    dec.append(-np.nanmin(d)); inc.append(np.nanmax(d))
ax.axvspan(0.5, THETA_C_FID, color=FILL["band"], lw=0, zorder=0)
ax.plot(ths, dec, color="k", lw=1.1, label=r"largest decrease of $|\mathbf{B}|$")
ax.plot(ths, inc, color="k", lw=1.1, ls="--", label=r"largest increase of $|\mathbf{B}|$")
d4 = -np.nanmin(field_perturbation(TH, B0, a_obs, "xy", uu, uu)[0])
ax.plot([TH], [d4], "*", color=C["blue"], ms=6, zorder=5)
ax.text(TH * 1.15, d4 * 0.62, "2 Jul 2018", fontsize=5.8, color=C["blue"], va="top")
ax.text(0.56, 0.45, r"$\theta<\theta_c$", fontsize=5.8, va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.5, 90); ax.set_ylim(3e-3, 1.5)
ax.set_xticks([1, 10, 90]); ax.set_xticklabels(["1", "10", "90"])
ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["1", "10", "100"])
ax.set_xlabel(r"cone angle $\theta$ (deg)", labelpad=1.5)
ax.set_ylabel(r"change of $|\mathbf{B}|$ (%)", labelpad=1.0)
ax.legend(loc="lower right", fontsize=5.6, handlelength=2.0)
label(ax, "c", x=-0.17, y=1.10)

# ------------------------------------------------------------------ d-i three-view column-density maps
wxy, hxy, hz, B0Y = S * 16, S * 20, S * 7, 8.0
groups = ((1.0, r"$\Gamma=1$, thermal electrons", 12.0, "def"), (25.0, r"$\Gamma=25$, heated electrons", 90.0, "ghi"))
for G, tag, l0, labs in groups:
    m = maps[G]
    axz = box(l0, B0Y, wxy, hz)                                   # X-Z, viewed from -Y
    colmap(axz, m, "xz"); arrows(axz, m, "xz")
    planet(axz, sun=(1, 0), ring=a_obs / R, zorder=6)
    axz.set_xlim(*XL); axz.set_ylim(*ZL)
    axz.set_xticks([12, 8, 4, 0, -4]); axz.set_yticks([-2, 0, 2, 4])
    axz.set_xlabel(r"$X_{\rm MSE}$ ($R_{\rm M}$)", labelpad=1.5); axz.set_ylabel(r"$Z_{\rm MSE}$", labelpad=1.0)
    axy = box(l0, B0Y + hz + 2.5, wxy, hxy)                       # X-Y, viewed from +Z
    pc = colmap(axy, m, "xy"); arrows(axy, m, "xy")
    planet(axy, sun=(1, 0), ring=a_obs / R, zorder=6)
    axy.set_xlim(*XL); axy.set_ylim(*YL)
    axy.set_xticks([12, 8, 4, 0, -4]); axy.set_xticklabels([])
    axy.set_yticks([0, 4, 8, 12, 16]); axy.set_ylabel(r"$Y_{\rm MSE}$ ($R_{\rm M}$)", labelpad=1.0)
    axy.text(0.04, 0.03, tag + "\n" + r"$\theta=4°$", transform=axy.transAxes, fontsize=5.9, ha="left",
             va="bottom", linespacing=1.4)
    direction_key(axy, [("Sun", "left"), ("B", "left"), ("E", "in")], x=0.0, y=1.012, dx=0.30, fs=5.6)
    azy = box(l0 + wxy + 2.5, B0Y + hz + 2.5, hz, hxy)            # Z-Y, viewed from -X (night side)
    colmap(azy, m, "yz", flip=True); arrows(azy, m, "yz", flip=True)
    planet(azy, sun="back", ring=a_obs / R, night=0.5, zorder=6)
    azy.set_xlim(*ZL); azy.set_ylim(*YL)
    azy.set_xticks([-2, 0, 2, 4]); azy.set_yticks([0, 4, 8, 12, 16]); azy.set_yticklabels([])
    azy.set_xlabel(r"$Z_{\rm MSE}$", labelpad=1.5)
    direction_key(azy, [("Sun", "in"), ("E", "right")], x=0.0, y=1.012, dx=0.55, fs=5.6)
    label(axy, labs[0], x=-0.22, y=1.07)
    label(azy, labs[1], x=-0.10, y=1.07)
    label(axz, labs[2], x=-0.22, y=1.04)
cax = box(90.0 + wxy + 2.5 + hz + 4.0, B0Y + hz + 2.5, 2.4, hxy)
cb = fig.colorbar(pc, cax=cax, extend="both")
cb.set_label(r"O$^+$ column density (cm$^{-2}$)", fontsize=6.2, labelpad=1.5)
cb.ax.tick_params(labelsize=5.8, direction="in")
save(fig, "fig4_test_particles", dpi=600)
for G in maps:
    N, xe = maps[G]["xy"][0] / 1e4, maps[G]["xy"][1]
    Nz, ze = maps[G]["xz"][0] / 1e4, maps[G]["xz"][2]
    zc = 0.5 * (ze[1:] + ze[:-1])
    print(f"Gamma={G}: max column {N.max():.2e} cm-2; sunward (X>1.5 RM) share {N[xe[:-1] > 1.5].sum() / N.sum():.2f}; "
          f"share at Z>0 {Nz[:, zc > 0].sum() / Nz.sum():.2f}")
print("largest decrease / increase of |B| (%):", dict(zip(ths, np.round(100 * np.array(dec), 2))),
      dict(zip(ths, np.round(100 * np.array(inc), 2))))
print(f"at 4 deg: decrease {100 * d4:.1f}%")
