"""Cone-angle statistics.

A Fisher (von Mises-Fisher) distribution of the IMF axis about the mean Parker direction of Mars (55 deg, above
arccos(3^-1/2) = 54.7 deg) never puts more than the isotropic fraction 1 - cos(theta) below theta (the fraction
decreases with the concentration), so it cannot reproduce the 2% of MAVEN orbits with cone angles below 10 deg.
We therefore use a mixture: a fraction w of the time the IMF axis is Fisher-distributed about the flow direction
with concentration k_r (radial population), the rest of the time Fisher-distributed about the Parker direction with
a low concentration of 0.5 (nominal population). The weight w is fixed by the 2% below 10 deg for an assumed k_r.
"""
import numpy as np


def sample_fisher(kappa, n, rng):
    """Unit vectors about +z with Fisher concentration kappa (3-D inversion sampling)."""
    xi = rng.random(n)
    w = 1.0 + np.log(xi + (1.0 - xi) * np.exp(-2.0 * kappa)) / kappa
    phi = 2 * np.pi * rng.random(n)
    s = np.sqrt(np.clip(1 - w ** 2, 0, None))
    return np.stack([s * np.cos(phi), s * np.sin(phi), w], axis=1)


def fisher_about(theta_nom_deg, kappa, n=400000, seed=1):
    """Axial cone angles (0-90 deg) of a Fisher-distributed IMF axis about a mean direction at theta_nom."""
    rng = np.random.default_rng(seed)
    b = sample_fisher(kappa, n, rng)
    t = np.radians(theta_nom_deg)
    flow = np.array([np.sin(t), 0.0, np.cos(t)])
    return np.degrees(np.arccos(np.clip(np.abs(b @ flow), 0, 1)))


def isotropic_fraction(theta_c):
    return 1.0 - np.cos(np.radians(theta_c))


def mixture_angles(w, k_r, theta_nom_deg=55.0, kappa_nom=0.5, n=1000000, seed=2):
    """Cone angles of a mixture: fraction w Fisher about the flow (k_r), 1-w Fisher about theta_nom (kappa_nom)."""
    n_r = int(round(w * n))
    a = fisher_about(0.0, k_r, n_r, seed)
    b = fisher_about(theta_nom_deg, kappa_nom, n - n_r, seed + 1)
    return np.concatenate([a, b])


def calibrate_weight(k_r, target=0.02, theta_ref=10.0, theta_nom_deg=55.0, kappa_nom=0.5):
    """Weight w of the radial population for which a fraction `target` of cone angles lies below theta_ref."""
    f_r = np.mean(fisher_about(0.0, k_r, 400000, 5) < theta_ref)
    f_n = np.mean(fisher_about(theta_nom_deg, kappa_nom, 400000, 6) < theta_ref)
    return float(np.clip((target - f_n) / (f_r - f_n), 0, 1))
