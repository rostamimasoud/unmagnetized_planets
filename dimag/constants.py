"""Physical constants, planetary data and reference parameter sets (SI units)."""
import numpy as np

# --- constants ---
mu0 = 4e-7 * np.pi
e = 1.602176634e-19
kB = 1.380649e-23
me = 9.1093837e-31
mp = 1.67262192e-27
amu = 1.66053907e-27
G = 6.6743e-11
AU = 1.495978707e11
Msun = 1.98847e30
Rsun = 6.957e8
eV = e

# --- planets: radius [m], mass [kg], exobase altitude [m] ---
PLANETS = {
    "Mars": dict(R=3389.5e3, M=6.4171e23, h_exo=200e3, a_AU=1.524),
    "Venus": dict(R=6051.8e3, M=4.8675e24, h_exo=200e3, a_AU=0.723),
    "Earth": dict(R=6371.0e3, M=5.9722e24, h_exo=500e3, a_AU=1.0),
}
RM = PLANETS["Mars"]["R"]
OMEGA_SUN = 2.87e-6            # sidereal equatorial rotation rate of the Sun [rad s^-1]
A_PLANET = {"Mercury": 0.387, "Venus": 0.723, "Earth": 1.0, "Mars": 1.524}

# --- ion masses ---
M_ION = {"H+": 1.00728 * amu, "O+": 15.999 * amu, "O2+": 31.998 * amu, "CO2+": 43.989 * amu}

# --- reference event: Mars, 2 July 2018, upstream values of Zhang et al. (2024) ---
EVENT = dict(n0=1.35e6, V0=419e3, Tp=1.1e5, Te=1.5e5, Bx=2.55e-9, By=0.16e-9)
EVENT["B0"] = float(np.hypot(EVENT["Bx"], EVENT["By"]))
EVENT["theta_deg"] = float(np.degrees(np.arctan2(EVENT["By"], EVENT["Bx"])))
EVENT["theta_inst_deg"] = 7.0          # cone angle from averaged instantaneous values

# --- generic scaling values ---
GEN = dict(V0=400e3, B0=2e-9)
THETA_C_FID = 5.0                      # fiducial transition angle at Mars [deg]
THETA_C_UPPER = 10.0                   # upper bound: threshold used to count radial-IMF orbits [deg]
THETA_NOMINAL_EVIDENCE = 57.0          # nominal Parker cone angle at which Mars has a barrier [deg]
R_STAR = (1.5, 2.0)                    # geometric factor: sphere, planar sheet

# topside ionosphere of Mars
TE_NOM, TE_RANGE = 0.2, (0.05, 2.0)    # electron temperature [eV]; upper end for heated electrons
H_NOM, H_RANGE = 100e3, (50e3, 200e3)  # electron-density scale height [m]
LN_CONTRAST = (5.0, 7.0)               # ln(n_e,0 / n_e,inf)
