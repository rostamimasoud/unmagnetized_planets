"""Print every number quoted in the paper (run: python scripts/calc_numbers.py)."""
import numpy as np
import _setup  # noqa: F401
from dimag.constants import (EVENT, GEN, M_ION, PLANETS, RM, THETA_C_FID, THETA_C_UPPER, R_STAR, TE_NOM, TE_RANGE,
                             H_NOM, H_RANGE, LN_CONTRAST, OMEGA_SUN, A_PLANET, Rsun, AU, mu0, e, eV, mp, kB)
from dimag import physics as ph
from dimag.ionosphere import pedersen_conductance, pedersen_conductivity
from dimag.testparticle import partition
from dimag.statistics import mixture_angles, calibrate_weight, isotropic_fraction
from dimag.ionosphere import electron_density, electron_temperature

d = np.radians
ev, V0, B0 = EVENT, GEN["V0"], GEN["B0"]
vA = ph.alfven_speed(ev["B0"], ev["n0"]); MA = ev["V0"] / vA
cs = ph.sound_speed(ev["Tp"], ev["Te"]); Mms = ev["V0"] / np.hypot(vA, cs)
print(f"[event] B0={ev['B0']*1e9:.3f} nT, cone (tabulated vectors)={ev['theta_deg']:.2f} deg, vA={vA/1e3:.1f} km/s, "
      f"MA={MA:.2f}, cs={cs/1e3:.1f} km/s, Mms={Mms:.2f}, MA^2={MA**2:.0f}, "
      f"pdyn={ev['n0']*mp*ev['V0']**2*1e9:.2f} nPa, d_i={ph.ion_inertial_length(ev['n0'])/1e3:.0f} km")

print("--- ambipolar balance")
thA = ph.theta_A_deg(TE_NOM, H_NOM, V0, B0)
thA_lo = ph.theta_A_deg(TE_RANGE[0], H_RANGE[1], V0, B0); thA_hi = ph.theta_A_deg(TE_RANGE[1], H_RANGE[0], V0, B0)
print(f"E_amb nominal={TE_NOM/H_NOM*1e6:.1f} uV/m; V0B0={V0*B0*1e3:.2f} mV/m; theta_A={thA:.3f} deg "
      f"(range {thA_lo:.3f}-{thA_hi:.2f})")
for th in (4.0, ev["theta_deg"]):
    print(f"Lambda at {th:.1f} deg (event V0,B0; Te={TE_NOM} eV, H=100 km) = "
          f"{ph.lambda_ratio(th, TE_NOM, H_NOM, ev['V0'], ev['B0']):.0f}")
for ne in (1e8, 1e9):
    Te_impl = 0.3e-9 / (ne * kB) * kB / e
    Eamb = 0.3e-9 / (e * ne * 1e5)
    print(f"[Zhang24 estimate] ne={ne/1e6:.0f} cm-3: implied kTe={Te_impl:.1f} eV, angle "
          f"{np.degrees(np.arcsin(Eamb/(V0*B0))):.1f} deg")

print("--- induction balance")
for tc in (4.0, THETA_C_FID, THETA_C_UPPER):
    S = ph.sigma_over_rstar_calibrated(tc, V0)
    print(f"theta_c={tc}: Sigma/R*={S:.1f} S -> Sigma={S*R_STAR[0]:.0f}-{S*R_STAR[1]:.0f} S; capacity={1/np.sin(d(tc)):.1f}")
S5 = ph.sigma_over_rstar_calibrated(THETA_C_FID, V0)
print(f"permanently degenerate below Sigma/R*=1/(mu0 V0)={1/(mu0*V0):.2f} S; Mars capacity above it by {S5*mu0*V0:.1f}")
S4, S10 = ph.sigma_over_rstar_calibrated(4.0, V0), ph.sigma_over_rstar_calibrated(10.0, V0)
print(f"transverse exclusion ratio mu0 Sigma_eff V0/2: theta_c=5 -> {mu0*S5*R_STAR[0]*V0/2:.1f}-{mu0*S5*R_STAR[1]*V0/2:.1f}; "
      f"theta_c=4-10 -> {mu0*S10*R_STAR[0]*V0/2:.1f}-{mu0*S4*R_STAR[1]*V0/2:.1f}")
for V in (300e3, 700e3):
    print(f"theta_c at V0={V/1e3:.0f} km/s (fixed Sigma): {np.degrees(np.arcsin(1/(mu0*S5*V))):.1f} deg")
r = mu0 * S5 * TE_NOM / (H_NOM * B0)
rlo = mu0 * S5 * TE_RANGE[0] / (H_RANGE[1] * B0); rhi = mu0 * S5 * TE_RANGE[1] / (H_RANGE[0] * B0)
print(f"sin thA/sin thc = {r:.4f} (range {rlo:.4f}-{rhi:.2f}); factor {1/r:.0f}")
Sb = dict(ions_sza60_F70=pedersen_conductance(2.5e-9, 60, 70, electrons=False),
          full_sza0_F100=pedersen_conductance(2.5e-9, 0, 100), full_sza0_F200=pedersen_conductance(2.5e-9, 0, 200),
          nominal30nT=pedersen_conductance(30e-9, 0, 100), nominal30nT_ions=pedersen_conductance(30e-9, 0, 100, electrons=False))
print("bare columns:", {k: f"{v:.2g}" for k, v in Sb.items()})
for k in ("ions_sza60_F70", "full_sza0_F200"):
    print(f"theta_c,bare ({k}, R*=2/1.5): {ph.theta_c_deg(mu0*Sb[k]*V0/2):.4f} / {ph.theta_c_deg(mu0*Sb[k]*V0/1.5):.4f} deg;"
          f" ratio to calibrated Sigma {Sb[k]/(S5*2):.0f}-{Sb[k]/(S5*1.5):.0f}")
z = np.linspace(90e3, 500e3, 4000)
print(f"peak sigma_P: 2.5 nT {pedersen_conductivity(z, 2.5e-9).max():.2f} S/m, 30 nT {pedersen_conductivity(z, 30e-9).max():.2f} S/m")
for sig, L in ((0.1, 1e4), (1.0, 3e4), (1.0, 1e5), (3.0, 3e4)):
    print(f"diffusion time sigma={sig} S/m, L={L/1e3:.0f} km: {ph.diffusion_time(sig, L):.0f} s")
print(f"external conductance 1/(mu0 vA)={1/(mu0*vA):.1f} S, 1/(mu0 V0)={1/(mu0*ev['V0']):.1f} S")
print(f"Alfven closure: 2/(mu0 vA) = {2*ph.alfven_conductance(vA):.1f} S")
for Rs in (1.0, 1.5, 2.0):
    print(f"  R*={Rs}: m*={ph.m_star(Rs):.3f}/{ph.m_star(Rs, 'neubauer'):.3f}; theta_c(event) low form "
          f"{ph.theta_c_closure_deg(MA, Rs):.1f} deg, Neubauer form {ph.theta_c_closure_deg(MA, Rs, 'neubauer'):.1f} deg")
mstar_obs = (np.sin(d(4.0)) * MA, np.sin(d(10.0)) * MA)
print(f"  observed bracket 4-10 deg at M_A={MA:.2f} corresponds to m* = {mstar_obs[0]:.2f}-{mstar_obs[1]:.2f}")
for t in (4.0, 7.0):
    print(f"  M_A needed for a barrier at {t} deg: low form {ph.m_star(1.5)/np.sin(d(t)):.1f}, Neubauer form "
          f"{ph.m_star(1.5, 'neubauer')/np.sin(d(t)):.1f}")
nf = 2 * MA ** 2 / (MA ** 2 - 1)
print(f"  planet-frame Neubauer, opposite-sign wings: mu0 Sigma_ext V0 = 2M^2/(M^2-1) = {nf:.3f}; theta_c = "
      f"{np.degrees(np.arcsin(1.5/nf)):.1f} deg (R*=3/2), {np.degrees(np.arcsin(min(1, 2/nf))):.1f} deg (R*=2)")
for nm, m in (("Mars, M_A=5", 5.0), ("Mars, M_A=8", 8.0), ("Mars, M_A=10", 10.0), ("Mars, M_A=15", 15.0)):
    print(f"{nm}: theta_c(closure, R*=3/2) = {ph.theta_c_closure_deg(m, 1.5):.1f}-{ph.theta_c_closure_deg(m, 1.5, 'neubauer'):.1f} deg")
z = np.linspace(110e3, 600e3, 4000)
for lab, kw, fT in (("model", {}, 1), ("H_p=25 km", {"H_p": 25e3}, 1), ("Te x5", {}, 5)):
    ne = electron_density(z, 0, 100, **kw); Te = fT * electron_temperature(z)
    sA = np.abs(np.gradient(ne * kB * Te, z)) / (ne * e) / (ev["V0"] * ev["B0"])
    m3 = z > 300e3; m1 = z > 150e3
    print(f"Chapman ambipolar ({lab}): Lambda(3.6 deg, >300 km) {np.sin(d(ev['theta_deg']))/sA[m3].max():.1f}-"
          f"{np.sin(d(ev['theta_deg']))/sA[m3].min():.1f}; theta_A above 150 km {np.degrees(np.arcsin(sA[m1])).min():.3f}-"
          f"{np.degrees(np.arcsin(sA[m1])).max():.2f} deg")

print("--- Hall, energetics, pileup")
for ne in (ev["n0"], 5e6, 5e7):
    print(f"L_H(ne={ne/1e6:.2f}): 57 deg {ph.hall_scale(ev['B0'],ne,ev['V0'],57)/1e3:.0f} km, 10 deg "
          f"{ph.hall_scale(ev['B0'],ne,ev['V0'],10)/1e3:.0f} km, 5 deg {ph.hall_scale(ev['B0'],ne,ev['V0'],5)/1e3:.0f} km, "
          f"4 deg {ph.hall_scale(ev['B0'],ne,ev['V0'],4)/1e3:.0f} km")
sinH = GEN["B0"] / (mu0 * RM * 1e9 * e * GEN["V0"])
print(f"Hall angle (L=RM, ne=1e3 cm-3) = {np.degrees(np.arcsin(sinH)):.1e} deg")
vAi = ev["B0"] / np.sqrt(mu0 * ev["n0"] * M_ION["O+"])
print(f"gyroradius = L_H at theta={np.degrees(np.arcsin(vAi/ev['V0'])):.1f} deg (O+)")
for th in (57, 4):
    print(f"Poynting fraction 2 sin^2/MA^2 at {th}: {ph.poynting_fraction(th, MA)*100:.3f} %")
print(f"fast Mach number along B: V0/max(vA,cs) = {ev['V0']/max(vA, cs):.1f}")
for k in (0.13, 0.5):
    print(f"kappa={k}: Bmp/B0={np.sqrt(2*k)*MA:.1f}")
print(f"O_deg=1/(2MA^2)={1/(2*MA**2):.4f}")
for sp in ("O+", "O2+", "CO2+"):
    rl = [ph.larmor_radius(M_ION[sp], ev["V0"], 4, B) / RM for B in (3e-9, 2e-9)]
    print(f"gyroradius {sp} at 4 deg, B=3-2 nT: {rl[0]:.2f}-{rl[1]:.2f} RM")
print(f"O+ gyroradius at 57 deg: {ph.larmor_radius(M_ION['O+'], ev['V0'], 57, ev['B0'])/RM:.1f} RM")
print(f"O+ pickup: 57 deg {ph.w_pick_eV(M_ION['O+'],V0,57)/1e3:.0f} keV, 4 deg {ph.w_pick_eV(M_ION['O+'],V0,4):.0f} eV; "
      f"V_E(4 deg)={V0*np.sin(d(4))/1e3:.1f} km/s")
print(f"mass loading x={1e6*16/ev['n0']:.0f}-{10e6*32/ev['n0']:.0f}; critical 1/(gamma^2-1)={ph.mass_loading_critical():.2f}")

print("--- field-aligned channel")
Wlo, Whi = TE_RANGE[0] * LN_CONTRAST[0], TE_RANGE[1] * LN_CONTRAST[1]
print(f"W_par={Wlo:.2f}-{Whi:.0f} eV; O+ speed {np.sqrt(2*Wlo*eV/M_ION['O+'])/1e3:.1f}-{np.sqrt(2*Whi*eV/M_ION['O+'])/1e3:.0f} km/s")
for nm, P in PLANETS.items():
    for sp in ("O+", "O2+"):
        Ee = ph.escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION[sp])
        print(f"Gamma {nm} {sp}: E_esc={Ee:.1f} eV, Gamma={Wlo/Ee:.2f}-{Whi/Ee:.1f}")
for W in (Wlo, Whi):
    print(f"theta_W(W={W:.2f} eV, O+)={np.degrees(np.arcsin(np.sqrt(W*eV/(M_ION['O+']*V0**2)))):.2f} deg")
P = PLANETS["Mars"]; Ee = ph.escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION["O+"])
for G in (1, 5, 25):
    v = np.sqrt(2 * G * Ee * eV / M_ION["O+"])
    print(f"crossover v_par=V_E for Gamma={G}: W={G*Ee:.0f} eV, {np.degrees(np.arcsin(v/ev['V0'])):.2f} deg")
vE4 = ev["V0"] * np.sin(d(4))
print(f"W_par for crossover at 4 deg: O+ {0.5*M_ION['O+']*vE4**2/eV:.0f} eV, O2+ {0.5*M_ION['O2+']*vE4**2/eV:.0f} eV")
for model in ("uniform", "excluded"):
    for G in (1, 5, 25, 50):
        p = partition(M_ION["O+"], 4.0, ev["V0"], ev["B0"], G * Ee, P["R"], P["M"], model=model)
        print(f"partition at 4 deg, {model}, Gamma={G}: " + ", ".join(f"{k} {v:.2f}" for k, v in p.items()))
print(f"Gamma>1 for O+ at Mars needs kTe > {Ee/LN_CONTRAST[1]:.2f}-{Ee/LN_CONTRAST[0]:.2f} eV "
      f"({Ee/LN_CONTRAST[1]*e/kB:.0f}-{Ee/LN_CONTRAST[0]*e/kB:.0f} K); nominal 0.2 eV gives Gamma "
      f"{0.2*LN_CONTRAST[0]/Ee:.2f}-{0.2*LN_CONTRAST[1]/Ee:.2f}")
Phi = 1e8 * 5e3 * np.pi * RM ** 2
VE4 = ev["V0"] * np.sin(d(4))
print(f"field-aligned flux {Phi:.1e} s^-1, open fraction 0.3 -> {0.3*Phi:.1e}; plume density at V_E={VE4/1e3:.0f} km/s: "
      f"{0.3*Phi/(VE4*10*RM*RM)/1e6:.1f} cm-3")
for vpar, Lint in ((10e3, 2), (5e3, 3)):
    print(f"plume extent 4 deg vpar={vpar/1e3:.0f} km/s Lint={Lint} RM: {V0*np.sin(d(4))/vpar*Lint:.1f} RM")

print("--- statistics")
th_nom = ph.cone_angle_eff_deg(1.524, 400e3)
for kr in (5.0, 20.0, 60.0):
    w = calibrate_weight(kr, theta_nom_deg=th_nom); an = mixture_angles(w, kr, th_nom)
    print(f"mixture k_r={kr}: w={w:.4f}; f_deg(4,4.9,5,6.6,7.5,10) = " + ", ".join(f"{np.mean(an < t)*100:.2f}%" for t in (4, 4.9, 5, 6.6, 7.5, 10)))
for tc in (4.0, THETA_C_FID, THETA_C_UPPER):
    print(f"f_deg isotropic(theta_c={tc}) = {isotropic_fraction(tc)*100:.2f} %")
print(f"near-parallel fraction isotropic, theta_A=0.14: {isotropic_fraction(0.143)*100:.1e} %")

print("--- stellar geometry")
a = np.linspace(0.02, 3.0, 200000)
for tc in (THETA_C_FID, THETA_C_UPPER):
    for Vw in (300e3, 400e3, 600e3):
        band = a[ph.cone_angle_eff_deg(a, Vw) < tc]
        print(f"band theta<{tc}, Vw={Vw/1e3:.0f}: {band.min():.3f}-{band.max():.3f} AU")
for Vw in (300e3, 400e3):
    print(f"theta_eff(0.05 AU, Vw={Vw/1e3:.0f})={ph.cone_angle_eff_deg(0.05, Vw):.1f} deg")
for f in (1, 3, 10):
    print(f"a_co(Omega x{f})={ph.corotation_radius_AU(OMEGA_SUN*f):.3f} AU")
print(f"Alfven surface 10-20 Rsun = {10*Rsun/AU:.3f}-{20*Rsun/AU:.3f} AU")
for nm, ap in A_PLANET.items():
    print(f"{nm}: Parker {ph.parker_angle_deg(ap,400e3):.1f}, aberrated {ph.cone_angle_eff_deg(ap,400e3):.1f} deg, "
          f"M_A={ph.alfven_mach_planet(ap, 400e3, 5e6, 3e-9):.1f}")
for fB in (1, 3, 10):
    MAa = ph.alfven_mach_planet(a, 400e3, 5e6, 3e-9 * fB)
    band = a[ph.cone_angle_eff_deg(a, 400e3) < THETA_C_FID]
    print(f"B x{fB}: M_A=1 at {a[np.argmin(abs(MAa-1))]:.3f} AU; M_A in band "
          f"{ph.alfven_mach_planet(band.min(),400e3,5e6,3e-9*fB):.2f}-{ph.alfven_mach_planet(band.max(),400e3,5e6,3e-9*fB):.2f}")

print("--- weak dipole")
for p in (2e-9, 2e-7):
    print(f"pdyn={p*1e9:.0f} nPa: Rmp0={ph.magnetopause_RE(1, p):.2f} RE, critical moment {ph.critical_moment(p):.1e}")
for m in (0.03, 0.1):
    print(f"M/M0={m}: Rmp={ph.magnetopause_RE(m, 2e-9):.1f} RE")
for beta in (0.2, 0.5):
    S = [S0 * (30e-9 / 3e-5) ** (beta - 1) for S0 in (5, 10)]
    print(f"Earth Sigma_P at 30 nT, beta={beta}: {S[0]:.0f}-{S[1]:.0f} S, capacity {mu0*S[0]*V0:.0f}-{mu0*S[1]*V0:.0f}")
MO2 = 5.15e18 * 0.231
for Phi in (1e25, 1e26, 1e27):
    print(f"O2 inventory {MO2:.2e} kg, Phi={Phi:.0e}: {MO2/(M_ION['O+']*Phi)/3.156e16:.1f} Gyr")

print("--- closure-scaled degenerate region and column ratios")
aa = np.logspace(-2, np.log10(3), 20000)
MAa = ph.alfven_mach_planet(aa, 400e3, 5e6, 3e-9)
thp = ph.cone_angle_eff_deg(aa, 400e3)
for form in ("low", "neubauer"):
    for Rs in (1.5, 2.0):
        sel = (thp < ph.theta_c_closure_deg(MAa, Rs, form)) & (MAa > 1)
        if sel.any():
            print(f"degenerate mean state ({form}, R*={Rs}): {aa[sel].min():.3f}-{aa[sel].max():.3f} AU")
i = np.argmin(abs(aa - ph.corotation_radius_AU()))
print(f"theta_c at a_co (M_A={MAa[i]:.2f}): {ph.theta_c_closure_deg(MAa[i], 1.5):.0f}-{ph.theta_c_closure_deg(MAa[i], 1.5, 'neubauer'):.0f} deg")
print(f"M_A=1 radius {aa[np.argmin(abs(MAa-1))]:.3f} AU = {aa[np.argmin(abs(MAa-1))]*AU/Rsun:.1f} R_sun")
Sfull = (pedersen_conductance(2.5e-9, 85, 65), pedersen_conductance(2.5e-9, 0, 250))
print(f"full column range {Sfull[0]:.2g}-{Sfull[1]:.2g} S; ratio to Sigma_eff(5 deg) {Sfull[0]/(S5*2):.0f}-{Sfull[1]/(S5*1.5):.0f}; "
      f"ion term {Sb['ions_sza60_F70']:.2g} S, ratio {Sb['ions_sza60_F70']/(S5*1.5):.0f}")
print(f"ion-term theta_c (R*=2): {ph.theta_c_deg(mu0*Sb['ions_sza60_F70']*V0/2):.3f} deg")

print("--- column densities (Fig. 4a,b)")
from dimag.testparticle import column_density
xe = np.linspace(-4, 12, 161)
ye = np.linspace(-3, 17, 201)
P = PLANETS["Mars"]; Ee = ph.escape_energy_eV(P["M"], P["R"], P["h_exo"], M_ION["O+"])
for G in (1.0, 25.0):
    N = column_density(M_ION["O+"], 4.0, ev["V0"], ev["B0"], G * Ee, P["R"], P["M"], xedges=xe, yedges=ye,
                       n_launch=6000, t_max=4000.0)[0] / 1e4
    print(f"Gamma={G}: max column {N.max():.2e} cm-2, share of column at X > 1.5 RM {N[xe[:-1] > 1.5].sum() / N.sum():.2f}")

# --- direction of the ion stream in the X-Y plane (Fig. 3d): trajectories versus theta + arctan(V_E / V_par) ---
from dimag.testparticle import run
print("\nStream direction from the sunward axis (median over ions, displacement over 5 gyroperiods after 4000 s)")
for G in (1.0, 25.0):
    vpar = np.sqrt(2 * G * Ee * eV / M_ION["O+"])
    for t in (0.5, 1.0, 2.0, 3.0, 4.0):
        tr, _ = run(M_ION["O+"], t, ev["V0"], ev["B0"], G * Ee, P["R"], P["M"], t_max=8200.0, dt=0.5, n_launch=300,
                    keep_every=4)
        d = tr[3025] - tr[2000]
        ok = np.isfinite(d).all(axis=1)
        ang = np.median(np.degrees(np.arctan2(d[ok, 1], d[ok, 0])))
        pred = t + np.degrees(np.arctan(np.sin(np.radians(t)) * ev["V0"] / vpar))
        print(f"  Gamma={G:4.0f} theta={t:3.1f}: trajectories {ang:5.1f} deg, theta+arctan(V_E/V_par) {pred:5.1f} deg")

# --- change of |B| by full exclusion of the transverse field (Fig. 4a-c) ---
from dimag.testparticle import field_perturbation
uu = np.linspace(-3, 3, 241) * P["R"]
print("\nLargest change of |B| outside the obstacle r = R_M + 200 km by exclusion of the transverse field")
for t in (1.0, 4.0, 5.0, 10.0, 55.0):
    d = field_perturbation(t, ev["B0"], P["R"] + P["h_exo"], "xy", uu, uu)[0]
    dyz = field_perturbation(t, ev["B0"], P["R"] + P["h_exo"], "yz", uu, uu)[0]
    print(f"  theta={t:4.1f}: decrease {-100 * np.nanmin(d):.1f}%, increase {100 * np.nanmax(d):.1f}%; "
          f"Y-Z plane at most {100 * np.nanmax(np.abs(dyz)):.2f}%")

# --- known planets of Sun-like stars in the degenerate band (Fig. 5d) ---
import csv
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "exoplanets_pscomppars.csv")
with open(DATA, encoding="utf-8") as fh:
    rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
num = lambda x: float(x) if x not in ("", None) else np.nan
A = np.array([num(r["pl_orbsmax"]) for r in rows]); Rp = np.array([num(r["pl_rade"]) for r in rows])
Ms = np.array([num(r["st_mass"]) for r in rows]); Te_ = np.array([num(r["st_teff"]) for r in rows])
sun_like = (Ms >= 0.8) & (Ms <= 1.2) & (Te_ >= 5200) & (Te_ <= 6300) & np.isfinite(A)
small = sun_like & (Rp < 1.6)
aa2 = np.logspace(-2, np.log10(3), 1500)
MA2 = ph.alfven_mach_planet(aa2, 400e3, 5e6, 3.0e-9)
deg2 = (ph.cone_angle_eff_deg(aa2, 400e3) < ph.theta_c_closure_deg(MA2, 1.5, "low")) & (MA2 > 1)
lo2, hi2 = aa2[deg2].min(), aa2[deg2].max()
inb = (A >= lo2) & (A <= hi2)
print(f"\nExoplanet Archive: {len(rows)} planets; Sun-like hosts (0.8-1.2 Msun, 5200-6300 K) {sun_like.sum()}, "
      f"of which R < 1.6 R_E {small.sum()}")
print(f"  in the degenerate band {lo2:.3f}-{hi2:.3f} AU: {(inb & sun_like).sum()} ({(inb & small).sum()} small); "
      f"inside 20 R_sun: {(sun_like & (A < 20 * Rsun / AU)).sum()}")

# --- the two criteria at Mars and Venus (Extended Data Fig. 5) ---
print("\nMars and Venus")
MA_ev = ev["V0"] / ph.alfven_speed(ev["B0"], ev["n0"])
print(f"  theta_c at the event M_A={MA_ev:.1f}: {ph.theta_c_closure_deg(MA_ev, 1.5):.1f}-"
      f"{ph.theta_c_closure_deg(MA_ev, 1.5, 'neubauer'):.1f} deg")
for th in (11.0,):
    lo, hi = ph.m_star(1.5, "low") / np.sin(np.radians(th)), ph.m_star(1.5, "neubauer") / np.sin(np.radians(th))
    print(f"  degenerate at {th:.0f} deg requires M_A <= {lo:.1f}-{hi:.1f}")
print(f"  planet-frame Parker-wind M_A: Venus {ph.alfven_mach_planet(0.723, 400e3, 5e6, 3e-9):.1f}, "
      f"Mars {ph.alfven_mach_planet(1.524, 400e3, 5e6, 3e-9):.1f}")
for nm, pots in (("Mars", (2.0, 8.0, 11.0)), ("Venus", (8.8, 9.9, 11.0))):
    Pl = PLANETS[nm]
    Ee_ = ph.escape_energy_eV(Pl["M"], Pl["R"], Pl["h_exo"], M_ION["O+"])
    for U in pots:
        tx = np.degrees(np.arcsin(np.sqrt(2 * U * eV / M_ION["O+"]) / 400e3))
        print(f"  {nm} O+: potential {U:4.1f} V -> Gamma {U / Ee_:.2f}, crossover {tx:.2f} deg (400 km/s)")
for nm, th in (("Mars", 4.0), ("Venus", 11.0)):
    vE = 400e3 * np.sin(np.radians(th))
    print(f"  field-aligned O+ energy for theta_x = {th:.0f} deg ({nm}): {0.5 * M_ION['O+'] * vE ** 2 / eV:.0f} eV")
