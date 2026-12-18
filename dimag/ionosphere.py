"""Height-integrated Pedersen conductance of the dayside ionosphere of Mars from a Chapman-layer model.

The neutral atmosphere is CO2 with an exponential profile; the electron density is a Chapman layer below
the transition altitude and an exponential topside above it; ion (O2+) and electron Pedersen conductivities
use the momentum-transfer collision frequencies with CO2 tabulated by Schunk & Nagy (2009).
"""
import numpy as np
from .constants import e, me, amu

# reference values (moderate solar activity, subsolar point). The neutral column above the subsolar Chapman
# peak equals one absorption depth, n(z_m0) H sigma_abs = 1, with an EUV absorption cross-section of CO2.
SIGMA_ABS = 2.0e-21                                       # [m^2]
CHAPMAN = dict(n_m0=1.8e11, z_m0=125e3, F_ref=100.0, k_F=0.37)
NEUTRAL = dict(H=10e3, z_ref=CHAPMAN["z_m0"])
NEUTRAL["n_ref"] = 1.0 / (SIGMA_ABS * NEUTRAL["H"])      # CO2 density at z_ref [m^-3]
TOPSIDE = dict(z_t=200e3, H_p=40e3)
TE = dict(z_mid=250e3, T0=500.0, T_top=3000.0, w=45e3)  # electron temperature profile [K]


def neutral_density(z, n_ref=NEUTRAL["n_ref"], z_ref=NEUTRAL["z_ref"], H=NEUTRAL["H"]):
    return n_ref * np.exp(-(z - z_ref) / H)


def electron_density(z, sza_deg=0.0, F107=100.0, H_n=NEUTRAL["H"], **kw):
    """Chapman layer, n_m0 (F/F_ref)^k_F at the subsolar point, joined smoothly (in log n over ~15 km) to an
    exponential topside of scale height H_p above z_t."""
    p = dict(CHAPMAN); p.update(TOPSIDE); p.update(kw)
    chi = np.radians(np.clip(sza_deg, 0, 89.0))
    n_m = p["n_m0"] * (F107 / p["F_ref"]) ** p["k_F"]

    def chapman(zz):
        y = (zz - p["z_m0"]) / H_n
        return n_m * np.exp(0.5 * (1.0 - y - np.exp(-y) / np.cos(chi)))

    top = chapman(p["z_t"]) * np.exp(-(z - p["z_t"]) / p["H_p"])
    w = 0.5 * (1.0 + np.tanh((z - p["z_t"]) / 15e3))
    return np.exp((1 - w) * np.log(np.maximum(chapman(z), 1e-300)) + w * np.log(top))


def electron_temperature(z, T0=TE["T0"], T_top=TE["T_top"], z_mid=TE["z_mid"], w=TE["w"]):
    """Electron temperature rising from T0 in the photochemical region to T_top in the topside."""
    return T0 + (T_top - T0) * 0.5 * (1.0 + np.tanh((z - z_mid) / w))


def nu_in(n_co2):
    """O2+ - CO2 momentum-transfer collision frequency, 5.63e-10 n(CO2) [cm^3 s^-1] (non-resonant)."""
    return 5.63e-16 * n_co2


def nu_en(n_co2, Te):
    """Electron - CO2 collision frequency, 3.68e-8 (1 + 4.1e-11 |4500 - Te|^2.93) n(CO2) [cm^3 s^-1]."""
    return 3.68e-14 * (1.0 + 4.1e-11 * np.abs(4500.0 - Te) ** 2.93) * n_co2


def pedersen_conductivity(z, B, sza_deg=0.0, F107=100.0, m_i=32.0 * amu, electrons=True, **kw):
    nn = neutral_density(z, **{k: kw[k] for k in ("n_ref", "z_ref", "H") if k in kw})
    ne = electron_density(z, sza_deg, F107, H_n=kw.get("H", NEUTRAL["H"]))
    Om_i, Om_e = e * B / m_i, e * B / me
    ki = nu_in(nn) / Om_i
    sig = ne * e / B * ki / (1 + ki ** 2)
    if electrons:
        ke = nu_en(nn, electron_temperature(z)) / Om_e
        sig = sig + ne * e / B * ke / (1 + ke ** 2)
    return sig


def pedersen_conductance(B, sza_deg=0.0, F107=100.0, z=None, **kw):
    if z is None:
        z = np.linspace(90e3, 800e3, 7101)
    return np.trapezoid(pedersen_conductivity(z, B, sza_deg, F107, **kw), z)
