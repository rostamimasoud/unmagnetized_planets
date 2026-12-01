"""Reduced theory of the degenerate induced magnetosphere: closed-form relations.

Equation numbers in the docstrings refer to the Methods of the accompanying paper.
"""
import numpy as np
from .constants import mu0, e, kB, mp, G, AU, Msun, OMEGA_SUN, eV


def rad(x):
    return np.radians(x)


# ----------------------------------------------------------------------------- upstream plasma
def alfven_speed(B, n, m=mp):
    return B / np.sqrt(mu0 * n * m)


def sound_speed(Tp, Te, m=mp, gamma=5.0 / 3.0):
    return np.sqrt(gamma * kB * (Tp + Te) / m)


def ion_inertial_length(n, m=mp):
    return np.sqrt(m / (mu0 * n * e ** 2))


# ----------------------------------------------------------------------------- ambipolar balance
def theta_A_deg(Te_eV, H, V0, B0):
    """Ambipolar critical angle, sin(theta_A) = k_B T_e / (e H V0 B0)."""
    return np.degrees(np.arcsin(np.clip(np.asarray(Te_eV) / (np.asarray(H) * V0 * B0), 0, 1)))


def lambda_ratio(theta_deg, Te_eV, H, V0, B0):
    """Lambda = E_conv / E_amb = e H V0 B0 sin(theta) / (k_B T_e)."""
    return H * V0 * B0 * np.sin(rad(theta_deg)) / Te_eV


# ----------------------------------------------------------------------------- induction balance
def induction_capacity(Sigma, V0, Rstar=1.0):
    """C = mu0 Sigma V0 / R_* ; the barrier forms for C sin(theta) >= 1."""
    return mu0 * np.asarray(Sigma, float) * V0 / Rstar


def theta_c_deg(C):
    """Induction critical angle for an induction capacity C = mu0 Sigma V0 / R_* (nan if C < 1)."""
    C = np.asarray(C, float)
    out = np.full_like(C, np.nan)
    ok = C >= 1
    out[ok] = np.degrees(np.arcsin(1.0 / C[ok]))
    return out


def sigma_over_rstar_calibrated(theta_c=5.0, V0=400e3):
    """Sigma_eff / R_* that places the transition at theta_c."""
    return 1.0 / (mu0 * V0 * np.sin(rad(theta_c)))


def series_conductance(Sigma_P, Sigma_ext):
    """Effective conductance of an ionospheric layer in series with an external closure path."""
    return 1.0 / (1.0 / np.asarray(Sigma_P, float) + 1.0 / np.asarray(Sigma_ext, float))


def alfven_conductance(vA, M_perp=0.0):
    """Conductance of one Alfven wing, 1/(mu0 v_A (1 + M_perp^2)^(1/2)) for a flow perpendicular to B with Alfven
    Mach number M_perp (Neubauer 1980); 1/(mu0 v_A) in the limit M_perp -> 0."""
    return 1.0 / (mu0 * vA * np.sqrt(1.0 + np.asarray(M_perp, float) ** 2))


def m_star(Rstar=1.5, form="low"):
    """Critical perpendicular Alfven Mach number m* of the closure hypothesis, sin(theta_c) = m*/M_A.

    In the frame moving along B at V0 cos(theta) the electric field is unchanged and the flow is perpendicular to B
    at V0 sin(theta), with M_perp = M_A sin(theta). Two wings give R_m^eff = 2 M_perp mu0 v_A Sigma_A, so the barrier
    condition R_m^eff >= R_* reads 2 M_perp >= R_* ("low", Sigma_A = 1/(mu0 v_A)) or
    2 M_perp / (1 + M_perp^2)^(1/2) >= R_* ("neubauer", full flow factor; no solution for R_* >= 2)."""
    if form == "low":
        return Rstar / 2.0
    return Rstar / np.sqrt(4.0 - Rstar ** 2) if Rstar < 2 else np.inf


def theta_c_closure_deg(MA, Rstar=1.5, form="low"):
    """Induction angle of the Alfven-closure hypothesis, sin(theta_c) = m*/M_A (90 deg where m* >= M_A)."""
    return np.degrees(np.arcsin(np.clip(m_star(Rstar, form) / np.asarray(MA, float), 0, 1)))


def residual_field(theta_deg, dBpar=0.0):
    """Low-altitude induced field below the switch, in units of B0: the excluded transverse component
    B0 sin(theta) plus the screened part dBpar of fluctuations of the flow-aligned component."""
    s = np.sin(rad(theta_deg))
    return np.sqrt(s ** 2 + dBpar ** 2)


def pileup_ratio(theta_deg, C, MA, kappa, width=0.1, dBpar=0.0):
    """Schematic dayside field ratio B/B0 across the induction switch (an assumed functional form).

    Above the switch (C sin(theta) > 1) the field piles up to sqrt(2 kappa) M_A B0. Below it the field near
    the planet is the penetrating upstream field plus the low-altitude induced field of residual_field().
    The switch is represented by a smooth step of relative width `width` in C sin(theta).
    """
    x = np.asarray(C) * np.sin(rad(theta_deg))
    f = 0.5 * (1.0 + np.tanh(np.log(np.maximum(x, 1e-12)) / width))
    Bdeg = np.sqrt(1.0 + residual_field(theta_deg, dBpar) ** 2)
    Bnom = np.sqrt(2 * kappa) * MA
    return Bdeg + (Bnom - Bdeg) * f


def poynting_fraction(theta_deg, MA):
    """Flow-aligned convective Poynting flux over the kinetic energy flux: S.V/(V rho V^3/2) = 2 sin^2(theta)/M_A^2."""
    return 2 * np.sin(rad(theta_deg)) ** 2 / np.asarray(MA) ** 2


def diffusion_time(sigma, L):
    """Magnetic diffusion time mu0 sigma L^2 of a conducting layer."""
    return mu0 * sigma * L ** 2


# ----------------------------------------------------------------------------- energetics and Hall scale
def hall_scale(B0, ne, V0, theta_deg):
    """L_H = B/(mu0 n_e e V0 sin(theta)) = d_i/(M_A sin(theta))."""
    return B0 / (mu0 * ne * e * V0 * np.sin(rad(theta_deg)))


def w_pick_eV(m, V0, theta_deg):
    """Peak pickup energy 2 m V0^2 sin^2(theta)."""
    return 2 * m * V0 ** 2 * np.sin(rad(theta_deg)) ** 2 / eV


def escape_energy_eV(M, R, h, m):
    return G * M * m / (R + h) / eV


def larmor_radius(m, V0, theta_deg, B):
    """Pickup gyroradius m V0 sin(theta)/(e B)."""
    return m * V0 * np.sin(rad(theta_deg)) / (e * B)


def mass_loading_critical(gamma=5.0 / 3.0):
    """Critical mass-loading ratio for a hypersonic flow loaded with ions at rest (Biermann et al. 1967)."""
    return 1.0 / (gamma ** 2 - 1.0)


# ----------------------------------------------------------------------------- stellar geometry
def cone_angle_eff_deg(a_AU, Vw, Omega=OMEGA_SUN, Mstar=Msun):
    """Planet-frame cone angle of an ideal Parker field for a circular prograde equatorial orbit."""
    a = np.asarray(a_AU) * AU
    vK = np.sqrt(G * Mstar / a)
    return np.degrees(np.abs(np.arctan(Omega * a / Vw) - np.arctan(vK / Vw)))


def parker_angle_deg(a_AU, Vw, Omega=OMEGA_SUN):
    return np.degrees(np.arctan(Omega * np.asarray(a_AU) * AU / Vw))


def corotation_radius_AU(Omega=OMEGA_SUN, Mstar=Msun):
    return (G * Mstar / Omega ** 2) ** (1.0 / 3.0) / AU


def alfven_mach_planet(a_AU, Vw, n1, Br1, Omega=OMEGA_SUN, Mstar=Msun):
    """Alfven Mach number of a Parker wind in the frame of a planet on a circular prograde orbit.

    n1, Br1: density [m^-3] and radial field [T] at 1 AU; n and B_r fall as a^-2, B_phi = B_r Omega a / Vw.
    The relative flow speed includes the orbital velocity, |V_w r_hat - v_K phi_hat|.
    """
    a = np.asarray(a_AU, float)
    n = n1 / a ** 2
    Br = Br1 / a ** 2
    Bphi = Br * Omega * a * AU / Vw
    vA = np.hypot(Br, Bphi) / np.sqrt(mu0 * n * mp)
    vK = np.sqrt(G * Mstar / (a * AU))
    return np.hypot(Vw, vK) / vA


# ----------------------------------------------------------------------------- weakened dipole
def magnetopause_RE(M_ratio, pdyn, BE=3.1e-5, f=2.0):
    """Chapman-Ferraro stand-off distance in Earth radii; f = 2 for boundary compression."""
    return ((f * BE) ** 2 / (2 * mu0 * pdyn)) ** (1.0 / 6.0) * np.asarray(M_ratio) ** (1.0 / 3.0)


def critical_moment(pdyn, R_obs=1.1, BE=3.1e-5, f=2.0):
    """Dipole moment (relative to present) below which the stand-off distance falls inside R_obs."""
    return (R_obs / magnetopause_RE(1.0, pdyn, BE, f)) ** 3
