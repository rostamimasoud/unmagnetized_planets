"""Test-particle model of planetary ions in the fields of the degenerate state.

Mars-Sun-electric field (MSE) frame: x towards the Sun, z along E_conv. Two field models:
  "uniform"  - B0 = B0 (s cos(theta), sin(theta), 0) and E = -V0 x B0 everywhere (unshielded limit);
  "excluded" - the transverse component B0 sin(theta) is excluded from a sphere of radius a (dipole of moment
               -2 pi a^3 B0 sin(theta) / mu0 along y), the flow-aligned component passes, and E = -V0 x B with
               the local field (ideal convection of the upstream flow).
Ions move under the Lorentz force and point-mass gravity (Boris scheme). Sources:
  "exobase"   - launched from the dayside exobase along the outward field with the ambipolar energy W_par;
  "exosphere" - born at rest from an exponential hot-oxygen exosphere on the dayside (upstream of x = 0).
"""
import numpy as np
from .constants import e, G, eV


def fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    lam = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(phi), np.sin(phi) * np.cos(lam), np.sin(phi) * np.sin(lam)], 1)


def fibonacci_dayside(n_day=300, sza_max=80.0):
    """About n_day quasi-uniform directions on the dayside with solar zenith angle below sza_max."""
    frac = (1 - np.cos(np.radians(sza_max))) / 2
    p = fibonacci_sphere(int(np.ceil(n_day / frac)))
    return p[p[:, 0] >= np.cos(np.radians(sza_max))]


class Fields:
    def __init__(self, theta_deg, V0, B0, model="uniform", a=None, sx=1.0):
        th = np.radians(theta_deg)
        self.B0v = B0 * np.array([sx * np.cos(th), np.sin(th), 0.0])
        self.V0v = np.array([-V0, 0.0, 0.0])
        self.model, self.a, self.Bt = model, a, B0 * np.sin(th)

    def __call__(self, x):
        if self.model == "uniform":
            B = np.broadcast_to(self.B0v, x.shape).copy()
        else:
            r2 = np.sum(x ** 2, axis=1)[:, None]
            r5 = r2 ** 2.5
            y = x[:, 1:2]
            c = 0.5 * self.a ** 3 * self.Bt
            B = self.B0v[None, :] + c * (np.array([0.0, 1.0, 0.0])[None, :] / r2 ** 1.5 - 3 * y * x / r5)
        E = -np.cross(np.broadcast_to(self.V0v, x.shape), B)
        return E, B


def boris_push(x, v, E, B, qm, dt, g):
    vm = v + (qm * E + g) * dt / 2
    t = qm * B * dt / 2
    s = 2 * t / (1 + np.sum(t * t, axis=1, keepdims=True))
    vp = vm + np.cross(vm + np.cross(vm, t), s)
    return vp + (qm * E + g) * dt / 2


def launch(source, n, m, R, h0, W_par_eV, f, rng, H_exo=600e3, r_max=4.0):
    if source == "exobase":
        r0 = fibonacci_dayside(n) * (R + h0)
        _, B = f(r0)
        bh = B / np.linalg.norm(B, axis=1, keepdims=True)
        s = np.sign(np.sum(r0 * bh, axis=1))[:, None]
        return r0, s * bh * np.sqrt(2 * W_par_eV * eV / m)
    # exosphere: radius from n ~ exp(-(r-R-h0)/H) weighted by r^2, dayside upstream half-space x > 0
    out = []
    while sum(len(o) for o in out) < n:
        rr = R + h0 + rng.exponential(H_exo, 4 * n)
        keep = (rr < r_max * R) & (rng.random(4 * n) < (rr / (R + h0)) ** 2 / (r_max * R / (R + h0)) ** 2)
        d = rng.normal(size=(keep.sum(), 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 0] = np.abs(d[:, 0])
        out.append(d * rr[keep][:, None])
    r0 = np.concatenate(out)[:n]
    return r0, np.zeros_like(r0)


def run(m, theta_deg, V0, B0, W_par_eV, R, M, h0=200e3, h_loss=150e3, dt=0.25, t_max=1500.0, n_launch=300,
        keep_every=20, r_out=None, q=e, model="uniform", source="exobase", seed=3):
    """Integrate ion trajectories. Returns (positions [n_keep, n_ion, 3] in units of R with NaN after loss,
    final state). Ions beyond r_out*R are frozen and counted as escaped."""
    f = Fields(theta_deg, V0, B0, model, a=R + h0)
    rng = np.random.default_rng(seed)
    x, v = launch(source, n_launch, m, R, h0, W_par_eV, f, rng)
    lost = np.zeros(len(x), bool)
    out_ = np.zeros(len(x), bool)
    qm = q / m
    keep = [x / R]
    for it in range(int(t_max / dt)):
        act = ~(lost | out_)
        if not act.any():
            break
        xa = x[act]
        E, B = f(xa)
        r = np.linalg.norm(xa, axis=1)[:, None]
        va = boris_push(xa, v[act], E, B, qm, dt, -G * M * xa / r ** 3)
        x[act] = xa + va * dt
        v[act] = va
        rn = np.linalg.norm(x, axis=1)
        lost |= act & (rn < R + h_loss)
        if r_out is not None:
            out_ |= act & (rn > r_out * R)
        if it % keep_every == 0:
            keep.append(np.where(lost[:, None], np.nan, x / R))
    return np.array(keep), dict(x=x / R, v=v, lost=lost, out=out_)


def column_density(m, theta_deg, V0, B0, W_par_eV, R, M, Q=4.8e25, xedges=None, yedges=None, h0=200e3,
                   h_loss=150e3, dt=1.0, t_max=4000.0, n_launch=3000, model="uniform", q=e):
    """Steady-state column density (m^-2) in the X-Y plane of ions from a dayside exobase source of rate Q (s^-1).

    Each launched ion represents Q/n of the source; its residence time in a cell, accumulated over the trajectory,
    gives the steady-state number of ions in that cell. Returns (N, xedges, yedges) with N[i, j] for x-bin i and
    y-bin j, in units of R."""
    if xedges is None:
        xedges = np.linspace(-4, 6, 101)
    if yedges is None:
        yedges = np.linspace(-3, 17, 201)
    f = Fields(theta_deg, V0, B0, model, a=R + h0)
    rng = np.random.default_rng(7)
    x, v = launch("exobase", n_launch, m, R, h0, W_par_eV, f, rng)
    n = len(x)
    alive = np.ones(n, bool)
    H = np.zeros((len(xedges) - 1, len(yedges) - 1))
    qm = q / m
    for _ in range(int(t_max / dt)):
        if not alive.any():
            break
        xa = x[alive]
        E, B = f(xa)
        r = np.linalg.norm(xa, axis=1)[:, None]
        va = boris_push(xa, v[alive], E, B, qm, dt, -G * M * xa / r ** 3)
        xa = xa + va * dt
        x[alive], v[alive] = xa, va
        h, _, _ = np.histogram2d(xa[:, 0] / R, xa[:, 1] / R, bins=(xedges, yedges))
        H += h * dt
        rn = np.linalg.norm(x, axis=1)
        alive &= rn > R + h_loss
    area = np.outer(np.diff(xedges), np.diff(yedges)) * R ** 2
    return H * (Q / n) / area, xedges, yedges


def column_maps(m, theta_deg, V0, B0, W_par_eV, R, M, Q=4.8e25, edges=None, h0=200e3, h_loss=150e3, dt=1.0,
                t_max=4000.0, n_launch=3000, model="uniform", q=e, block=1.0, r_kill=None):
    """Steady-state column densities (m^-2) through the box spanned by `edges`, projected on the X-Y, X-Z and Y-Z
    planes, and the mean ion velocity in blocks of `block` R, for a dayside exobase source of rate Q (s^-1). t_max
    must exceed the time the ions take to leave the box.

    `edges` maps "x", "y", "z" to bin edges in units of R. Returns dict(plane -> (N, edges_1, edges_2, U1, U2,
    block_edges_1, block_edges_2)) with N[i, j] for bin i of the first and bin j of the second coordinate and
    U1, U2 the residence-weighted mean velocity components (m s^-1) in the blocks (NaN where no ion resides)."""
    if edges is None:
        edges = dict(x=np.linspace(-4, 12, 161), y=np.linspace(-3, 17, 201), z=np.linspace(-4, 6, 101))
    planes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    names = "xyz"
    bedges = {k: np.arange(edges[k][0], edges[k][-1] + 1e-9, block) for k in names}
    f = Fields(theta_deg, V0, B0, model, a=R + h0)
    rng = np.random.default_rng(7)
    x, v = launch("exobase", n_launch, m, R, h0, W_par_eV, f, rng)
    n = len(x)
    alive = np.ones(n, bool)
    acc = {}
    for p, (i, j) in planes.items():
        e1, e2, b1, b2 = edges[names[i]], edges[names[j]], bedges[names[i]], bedges[names[j]]
        acc[p] = [np.zeros((len(e1) - 1, len(e2) - 1)), np.zeros((len(b1) - 1, len(b2) - 1)),
                  np.zeros((len(b1) - 1, len(b2) - 1)), np.zeros((len(b1) - 1, len(b2) - 1))]
    qm = q / m
    for _ in range(int(t_max / dt)):
        if not alive.any():
            break
        xa = x[alive]
        E, B = f(xa)
        r = np.linalg.norm(xa, axis=1)[:, None]
        va = boris_push(xa, v[alive], E, B, qm, dt, -G * M * xa / r ** 3)
        xa = xa + va * dt
        x[alive], v[alive] = xa, va
        xr = xa / R
        inbox = np.all([(xr[:, k] >= edges[names[k]][0]) & (xr[:, k] < edges[names[k]][-1]) for k in range(3)], axis=0)
        xr, vb = xr[inbox], va[inbox]
        for p, (i, j) in planes.items():
            e1, e2, b1, b2 = edges[names[i]], edges[names[j]], bedges[names[i]], bedges[names[j]]
            acc[p][0] += np.histogram2d(xr[:, i], xr[:, j], bins=(e1, e2))[0] * dt
            acc[p][1] += np.histogram2d(xr[:, i], xr[:, j], bins=(b1, b2))[0] * dt
            acc[p][2] += np.histogram2d(xr[:, i], xr[:, j], bins=(b1, b2), weights=vb[:, i])[0] * dt
            acc[p][3] += np.histogram2d(xr[:, i], xr[:, j], bins=(b1, b2), weights=vb[:, j])[0] * dt
        rn = np.linalg.norm(x, axis=1)
        alive &= rn > R + h_loss
        if r_kill is not None:                                  # ions far outside the box no longer contribute
            alive &= rn < r_kill * R
    out = {}
    for p, (i, j) in planes.items():
        e1, e2, b1, b2 = edges[names[i]], edges[names[j]], bedges[names[i]], bedges[names[j]]
        area = np.outer(np.diff(e1), np.diff(e2)) * R ** 2
        H, T, S1, S2 = acc[p]
        with np.errstate(invalid="ignore", divide="ignore"):
            U1, U2 = np.where(T > 0, S1 / T, np.nan), np.where(T > 0, S2 / T, np.nan)
        out[p] = (H * (Q / n) / area, e1, e2, U1, U2, b1, b2)
    return out


def field_perturbation(theta_deg, B0, a, plane, u, w):
    """|B|/B0 - 1 and the in-plane field components of the excluded-field model on the grid (u, w) of `plane`
    ("xy", "xz" or "yz"; the third coordinate is zero). Coordinates in m. NaN inside the sphere of radius a."""
    f = Fields(theta_deg, 1.0, B0, "excluded", a=a)
    U, W = np.meshgrid(u, w, indexing="ij")
    pts = np.zeros(U.shape + (3,))
    i, j = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    pts[..., i], pts[..., j] = U, W
    with np.errstate(divide="ignore", invalid="ignore"):
        _, B = f(pts.reshape(-1, 3))
    B = B.reshape(U.shape + (3,))
    dB = np.linalg.norm(B, axis=-1) / B0 - 1
    inside = U ** 2 + W ** 2 < a ** 2
    dB[inside] = np.nan
    return dB, B[..., i], B[..., j]


def pickup_analytic(E, B0, qm, t):
    """Velocity and position of an ion born at rest in uniform E = E e1, B = B0 e3 (Methods): returns v1, v2, x1, x2."""
    w = qm * B0
    u = E / B0
    return (u * np.sin(w * t), -u * (1 - np.cos(w * t)), u / w * (1 - np.cos(w * t)), -u * (t - np.sin(w * t) / w))


def partition(m, theta_deg, V0, B0, W_par_eV, R, M, r_out=6.0, t_max=4e4, dt=0.5, n_launch=300,
              model="uniform", source="exobase", cone_deg=45.0):
    """Fractions of launched ions that return to the planet, remain bound, or escape (beyond r_out) into the
    upstream sector (within cone_deg of the sunward direction), the cross-flow sector (within cone_deg of the
    +-y axis in the x-y projection, i.e. |y| > |x| for 45 deg) or the downstream sector."""
    _, st = run(m, theta_deg, V0, B0, W_par_eV, R, M, dt=dt, t_max=t_max, n_launch=n_launch,
                keep_every=10 ** 9, r_out=r_out, model=model, source=source)
    x, lost, out_ = st["x"], st["lost"], st["out"]
    n = len(x)
    ang = np.degrees(np.arctan2(np.hypot(x[:, 1], x[:, 2]), x[:, 0]))       # angle from the sunward axis
    up = out_ & (ang < cone_deg)
    down = out_ & (ang > 180 - cone_deg)
    plume = out_ & ~up & ~down
    return dict(returned=lost.sum() / n, bound=(~lost & ~out_).sum() / n, upstream=up.sum() / n,
                plume=plume.sum() / n, downstream=down.sum() / n, n=n)
