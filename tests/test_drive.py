"""Perturbative fast-ion drive in Boozer geometry: Fu-Van Dam scaling, Koenies 2018 TAE, sign rules, gradients."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import alfvex
from alfvex.continuum import AMU

S = (jnp.arange(200) + 0.5) / 200
R0 = jnp.sqrt((1.75 - 1.71) / 0.16)  # q = (m + 1/2)/n = 1.75 for m = 10, n = 6
TAE = jnp.stack([jnp.exp(-(((jnp.sqrt(S) - R0) / 0.0425) ** 2) / 2)] * 2, axis=1)
HARM = ((10, 6), (11, 6))
ITPA = alfvex.circular_torus(s=S, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * S), epsilon_B=0.1)
RHO = alfvex.mass_density(2e19, 1.00727647)
AXI = dict(helical=0, nzeta=1)  # axisymmetric: exact on one toroidal point


def koenies_density(scale=1.0):
    """Koenies et al., NF 58 126027 (2018), eq. 1."""
    c0, c1, c2, c3 = 0.49123, 0.298228, 0.198739, 0.521298
    return scale * 1.44131e17 * c3 * jnp.exp(-(c2 / c1) * jnp.tanh((jnp.sqrt(S) - c0) / c2))


def tae_gamma(t_kev, scale=1.0, omega=4.0e5, n=6, geo=ITPA):
    ions = alfvex.FastIons(density=koenies_density(scale), temperature_ev=t_kev * 1e3)
    return alfvex.growth_rate(omega, TAE, geo, ((10 * n // 6, n), (11 * n // 6, n)), ions, RHO, **AXI)


def test_fu_van_dam_maxwellian_scaling():
    """Weak toroidicity (|B| = B0 (1 - eps sqrt(s) cos theta), eps = 1e-4, R0 = 1e4 a), flat Maxwellian, the two
    v_par = v_A resonances (j = m + 1 of m = 10 and j = m - 1 of m = 11): gamma ~ -x (1 + 2 x^2 + 2 x^4) exp(-x^2) at fixed
    beta_h, x = v_A / v_th (Fu & Van Dam 1989; Betti & Freidberg 1992), and the absolute coefficient of the zero-orbit-width
    integral done in closed form with NumPy: kernel ``-(1 + xi^2) eps / (B0 a^2) [sqrt(s) sin(theta) phi' + i m cos(theta) phi /
    (2 sqrt(s))] e^{i m theta}``, orbit average -> ``|C|^2 = (1 + xi^2)^2 eps^2 (phi_r -+ m phi / r)^2 / (16 B0^2 a^4)``,
    resonance at ``v = v_par / xi``, ``int_0^1 2 xi dxi xi^-8 (1 + xi^2)^2 exp(-x^2 / xi^2) = 2 (1 + 2 x^2 + 2 x^4) exp(-x^2) / x^6``,
    psi' = B0 a^2 / 2, and ``W = int rho |grad phi|^2 / (2 B0^2) dV``. The prefactor ``gamma = pi^4 m_f^2 P / W`` (``P`` the radial
    integral) is that of the module docstring, fixed by the Koenies gate below, not derived here. Approximations: O(eps) toroidal
    corrections and the v_A / 3 resonances (other j, excluded; their Maxwellian factor is exp(-x^2 / 9) with x = v_A / v_th)."""
    R0, a, B0, eps, io, m_f, vpar, e = 1e4, 1.0, 3.0, 1e-4, 1 / 1.75, alfvex.FastIons().mass_amu * AMU, 1e6, 1.602176634e-19
    rho = float(RHO)
    geo = alfvex.circular_torus(s=S, major_radius=R0, minor_radius=a, B0=B0, iota=io, epsilon_B=eps)
    r, r0, w = np.sqrt(np.asarray(S)), 0.5, 0.1
    f = np.exp(-(((r - r0) / w) ** 2) / 2)
    fr = -(r - r0) / w**2 * f
    trapz = lambda y: np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(r))  # noqa: E731
    W = sum(4 * np.pi**2 * R0 * rho / (2 * B0**2) * trapz(r * (fr**2 + m**2 * f**2 / r**2)) for m in (10, 11))
    kappa = abs(11 * io - 6)  # |j iota - k| of both v_A resonances
    omega = vpar * kappa / R0

    tilt = 1e-4  # n(s) = n0 (1 - tilt s); the gradient term subtracts T j tilt / (omega e |psi'|) from the profile factor (peaked drives)

    def analytic(x, m, sign, grad=False):
        v_th = vpar / x
        n = 1e22 / (0.5 * m_f * vpar**2 / x**2 / e)  # fixed beta_h
        prof = (1 - tilt * r**2) - (0.5 * m_f * v_th**2 * (m + sign) * tilt / (omega * e * 0.5 * B0 * a**2) if grad else 0.0)
        radial = trapz(prof * 0.5 * B0 * a**2 * eps**2 / (16 * B0**2 * a**4) * (fr - sign * m * f / r) ** 2 * 2 * r)
        return (
            -(np.pi**4)
            * m_f**2
            / W
            * 4
            * n
            * v_th
            * R0**2
            * (1 + 2 * x**2 + 2 * x**4)
            * np.exp(-(x**2))
            / (m_f * np.pi**1.5 * kappa * B0)
            * radial
        )

    x = np.array([1.0, 1.5, 2.0, 2.5])
    gam, grad = [], []
    for xi in x:
        t_ev = 0.5 * m_f * vpar**2 / xi**2 / e
        for ions, out in ((alfvex.FastIons(1e22 / t_ev, t_ev), gam), (alfvex.FastIons(1e22 / t_ev * (1 - tilt * S), t_ev), grad)):
            pairs, g = alfvex.growth_rate(omega, jnp.stack([f, f], 1), geo, HARM, ions, RHO, resolved=True, **AXI)
            by_j = dict(zip(pairs[:, 0].tolist(), np.asarray(g), strict=True))
            out.append([by_j[11], by_j[10]])
    gam, grad = np.array(gam), np.array(grad)
    assert (gam < 0).all() and (np.abs(gam) > 1e-3).all()  # flat density: pure Landau damping, nonzero
    np.testing.assert_allclose(gam[:, 0], [analytic(xi, 10, 1) for xi in x], rtol=1e-3)
    np.testing.assert_allclose(gam[:, 1], [analytic(xi, 11, -1) for xi in x], rtol=1e-3)
    shape = x * (1 + 2 * x**2 + 2 * x**4) * np.exp(-(x**2))
    np.testing.assert_allclose(gam / shape[:, None], (gam[0] / shape[0]) * np.ones((4, 1)), rtol=1e-3)
    # density tilt: the gradient term carries the orbit's poloidal harmonic j (11 and 10), not n / iota = 10.5 (a 5% change of the term)
    np.testing.assert_allclose(grad[:, 0], [analytic(xi, 10, 1, True) for xi in x], rtol=1e-3)
    np.testing.assert_allclose(grad[:, 1], [analytic(xi, 11, -1, True) for xi in x], rtol=1e-3)
    assert (np.abs(grad / gam - 1) > 0.02).all()  # the term is not a perturbation of the check


def test_koenies_2018_tae_growth_rates():
    """ZOW passing drive in the Boozer form of the ad hoc equilibrium vs Koenies et al. (2018), fig. 1a: the pooled ZLR band
    (8-10, 25-33, 38-43 x10^3/s) is not a reference here (see ``test_zow_curve_is_bracketed_by_the_passing_only_drive``); the circular
    large-aspect-ratio model gave 4.4, 16.6, 33.1, 65 x10^3/s and the Boozer form with n/iota in the
    gradient term 4.33, 16.52, 32.94, 64.85."""
    gam = np.array([tae_gamma(t) for t in (100.0, 200.0, 300.0, 400.0)])
    # regression values of this code at the atomic deuterium mass; the nuclear default moves them by 0.4e-4 to 2.5e-4
    np.testing.assert_allclose(gam, [4.290e3, 16.39e3, 32.72e3, 64.50e3], rtol=1e-3)
    np.testing.assert_allclose(gam, [4.4e3, 16.6e3, 33.1e3, 65e3], rtol=0.04)  # O(1/n) labelling change of the gradient term, ~1.5%
    assert 0.8 * 40e3 < gam[2] < 1.2 * 40e3


def test_drive_sign_and_flat_profile():
    """The radial term ``j dF/ds / (omega Z e psi')`` with ``j ~ n / iota`` drives a peaked profile for ``n iota psi' < 0``: in
    ``circular_torus`` ``psi' < 0`` (the left-handed Boozer angles of section 7 of the plan), so ``n > 0`` drives there."""
    g = alfvex.geometry.surface_grid(ITPA, 16, 1)
    assert (jnp.mean(g.sqrt_g * g.B**2, axis=(1, 2)) / (ITPA.G + ITPA.iota * ITPA.I) < 0).all()  # psi' as in the drive kernel
    flat = alfvex.FastIons(density=1e17, temperature_ev=200e3)
    for ions in (flat, alfvex.FastIons(density=1e17, kind="slowing_down")):
        g = [alfvex.growth_rate(4e5, TAE, ITPA, ((10 * n // 6, n), (11 * n // 6, n)), ions, RHO, **AXI) for n in (6, -6)]
        assert g[0] == pytest.approx(g[1]) and g[0] < 0  # no gradient: pure dF/dE (Landau) damping
    assert tae_gamma(200.0, n=6) > 0 > tae_gamma(200.0, n=-6)  # (m, n) -> (-m, -n): counter-propagating
    hollow = alfvex.FastIons(density=koenies_density()[::-1], temperature_ev=200e3)
    assert alfvex.growth_rate(4e5, TAE, ITPA, HARM, hollow, RHO, **AXI) < 0  # dF/dP_zeta reversed
    assert alfvex.ion_landau_damping(4e5, TAE, ITPA, HARM, 20e3, 2e19, **AXI) > 0


@pytest.mark.parametrize("arg", [0, 1, 2])
def test_gradients_match_finite_differences(arg):
    f = lambda a: tae_gamma(*[200.0, 1.0, 4.0e5][:arg], a, *[200.0, 1.0, 4.0e5][arg + 1 :])  # noqa: E731
    x0 = [200.0, 1.0, 4.0e5][arg]
    h = 1e-4 * x0
    assert jax.grad(f)(x0) == pytest.approx((f(x0 + h) - f(x0 - h)) / (2 * h), rel=1e-5)


def test_geometry_and_mode_gradients():
    """``jax.grad`` with respect to every geometry leaf and the mode, along a random direction, vs central FD."""
    f = lambda geo, phi: alfvex.growth_rate(4e5, phi, geo, HARM, alfvex.FastIons(koenies_density(), 200e3), RHO, **AXI)  # noqa: E731
    key = jax.random.PRNGKey(1)
    leaves, tree = jax.tree_util.tree_flatten((ITPA, TAE))
    du = [1e-2 * jnp.abs(x).mean() * jax.random.normal(jax.random.fold_in(key, i), x.shape) for i, x in enumerate(leaves)]
    du = jax.tree_util.tree_unflatten(tree, [d * 0 if i in (1, 2) else d for i, d in enumerate(du)])  # xm, xn are integers
    move = lambda t: jax.tree_util.tree_map(lambda x, d: x + t * d, (ITPA, TAE), du)  # noqa: E731
    grad = jax.grad(lambda p: f(*p))((ITPA, TAE))
    ad = sum(jnp.vdot(a, b) for a, b in zip(jax.tree_util.tree_leaves(grad), jax.tree_util.tree_leaves(du), strict=True))
    fd = (f(*move(1e-5)) - f(*move(-1e-5))) / 2e-5
    assert ad == pytest.approx(fd, rel=1e-5)


def test_slowing_down_is_normalized_with_its_smoothed_edge():
    """``int F d^3 v = 1`` for the erfc-smoothed birth edge (plain quadrature), and the edge drive ``dF/dE`` is its derivative."""
    ions = alfvex.FastIons(kind="slowing_down", birth_ev=300e3, critical_ev=100e3)
    m = ions.mass_amu * AMU
    vb = np.sqrt(2 * 300e3 * 1.602176634e-19 / m)
    v = jnp.linspace(1e-6, 1.5 * vb, 400001)
    dfde, f = alfvex.drive._distribution(v, ions)
    assert float(jnp.trapezoid(4 * jnp.pi * v**2 * f, v)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(dfde[5:-1], np.gradient(f, v)[5:-1] / (m * v[5:-1]), rtol=1e-6, atol=1e-6 * float(jnp.abs(dfde).max()))
    with pytest.raises(ValueError, match="unknown FastIons kind"):
        alfvex.FastIons(kind="slowing-down")


def test_duplicated_toroidal_samples_leave_the_drive_unchanged():
    """The passing boundary uses the exact ``max |B|``: ``nzeta`` identical copies of an axisymmetric surface agree to 1e-10."""
    gam = [
        alfvex.growth_rate(4e5, TAE, ITPA, HARM, alfvex.FastIons(koenies_density(), 200e3), RHO, helical=0, nzeta=nz) for nz in (1, 4, 16)
    ]
    assert gam[0] == pytest.approx(gam[1], rel=1e-10) and gam[0] == pytest.approx(gam[2], rel=1e-10)


def test_slowing_down_gradient_is_finite():
    f = lambda w: alfvex.growth_rate(
        w, TAE, ITPA, HARM, alfvex.FastIons(koenies_density(), birth_ev=300e3, critical_ev=100e3, kind="slowing_down"), RHO, **AXI
    )  # noqa: E731
    assert jnp.isfinite(f(4e5)) and jnp.isfinite(jax.grad(f)(4e5))


def test_ctok_global_tae_drive():
    """Full chain on CTOK: the ALFVEX TAE (272.8 kHz, n = 2) from the shift-invert solve, then its drive by peaked deuterons."""
    geo = alfvex.read_boozmn(Path(__file__).parent / "data" / "boozmn_ctok.nc").full_mesh()
    harmonics, rho = alfvex.mode_family(2, 12), alfvex.mass_density(1e19, 2 * 1.00727647)
    ev = alfvex.eigenmodes(geo, harmonics, rho, target_hz=272.8e3, count=4)
    i = int(jnp.argmin(jnp.abs(ev.frequencies_hz - 272.8e3)))
    assert ev.frequencies_hz[i] == pytest.approx(272.8e3, rel=1e-3)
    omega = jnp.sqrt(ev.omega2[i])
    gam = [
        alfvex.growth_rate(omega, ev.structures[i], geo, harmonics, alfvex.FastIons(1e17 * (1 - geo.s) ** 2, t), rho, **AXI)
        for t in (25e3, 50e3)
    ]
    np.testing.assert_allclose(np.array(gam) / omega, [7.04e-4, 3.30e-3], rtol=1e-2)  # gamma / omega; j vs n/iota: 23% / 7% lower
    assert 0 < alfvex.ion_landau_damping(omega, ev.structures[i], geo, harmonics, 1e3, 1e19, mass_amu=2.0, **AXI) < 1e-4 * omega


# --- 3-D structure: the drive is built from the orbit's own harmonics (j, k) and the flux label, not from the mode's n ---

NS = 40
S40 = (jnp.arange(NS) + 0.5) / NS
MODE = jnp.stack([jnp.exp(-(((jnp.sqrt(S40) - 0.5) / 0.1) ** 2) / 2)] * 2, axis=1)
LOOSE = dict(nodes=16, ntheta=32, nzeta=32)  # not an eigenmode and not the TAE resonance: any mode and omega test the algebra


def torus(current=False):
    """Circular tokamak with q ~ 1.45 and, optionally, a toroidal current (I x30)."""
    geo = alfvex.circular_torus(
        s=S40, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.45 + 0.1 * S40), epsilon_B=0.1, current=current
    )
    return replace(geo, I=30 * geo.I)


def relabel(geo, n):
    """Helical relabelling ``theta = theta' + N zeta``: a tokamak becomes a quasi-helically symmetric ``B(theta - N zeta)`` field."""
    return replace(geo, xn=geo.xn + n * geo.xm, iota=geo.iota + n, G=geo.G - n * geo.I, nfp=n)


def mirror(geo, angle):
    """The same device in ``-theta`` or ``-zeta`` coordinates (``iota -> -iota``, ``I -> -I``): negative-iota or n-reversed."""
    return replace(geo, iota=-geo.iota, I=-geo.I, **{"xm": -geo.xm} if angle == "theta" else {"xn": -geo.xn})


def drive(geo, harmonics, ions=None, phi=MODE, omega=4e5, **options):
    ions = ions or alfvex.FastIons(density=1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)
    return alfvex.growth_rate(omega, phi, geo, harmonics, ions, RHO, **{**LOOSE, **options})


@pytest.mark.parametrize("current", [False, True])
@pytest.mark.parametrize("n", [2, 4])
def test_quasi_helical_relabelling_leaves_the_drive_unchanged(current, n):
    """``B(theta - N zeta)`` on ``N`` field periods and its relabelled axisymmetric twin are one device: gamma agrees to 4e-5 (the
    wrap of the small-divisor FFT on a finite grid). The gradient term carries the poloidal harmonic ``j``, which relabelling
    keeps; the mode's ``n_h / iota`` changes by up to 20% here (the previous form), and the gradient term is not small."""
    tok, harm = torus(current), ((10, 6), (11, 6))
    qh = relabel(tok, n)
    g0 = drive(tok, harm, helical=0, nzeta=1)
    g1 = drive(qh, tuple((m, k + m * n) for m, k in harm), helical=3)
    assert g1 == pytest.approx(g0, rel=1e-4)
    flat = alfvex.FastIons(density=1e17 * jnp.mean(jnp.exp(-8 * S40)), temperature_ev=200e3)
    assert abs(g0 / drive(tok, harm, flat, helical=0, nzeta=1) - 1) > 0.2


def test_axisymmetric_limit_ignores_toroidal_sidebands():
    """An axisymmetric field viewed as three field periods with helical sidebands is the ``helical = 0``, ``nzeta = 1`` result."""
    tok, harm = torus(), ((10, 6), (11, 6))
    assert drive(replace(tok, nfp=3), harm, helical=1) == pytest.approx(drive(tok, harm, helical=0, nzeta=1), rel=1e-9)


@pytest.mark.parametrize("angle", ["theta", "zeta"])
def test_negative_iota_and_n_reversal_describe_the_same_device(angle):
    """``theta -> -theta`` (negative iota, ``m -> -m``) and ``zeta -> -zeta`` (``n -> -n``, ``iota -> -iota``) give the same gamma, and
    the second swaps the co- and counter-passing resonances ``(j, k) -> (j, -k)``: both passing directions carry drive."""
    qh = relabel(torus(True), 2)
    harm = ((10, 6 + 20), (11, 6 + 22))
    flipped = tuple((-m, n) for m, n in harm) if angle == "theta" else tuple((m, -n) for m, n in harm)
    (p0, g0), (p1, g1) = (drive(g, h, helical=3, resolved=True) for g, h in ((qh, harm), (mirror(qh, angle), flipped)))
    assert jnp.sum(g1) == pytest.approx(jnp.sum(g0), rel=1e-12)
    d0 = dict(zip(map(tuple, p0.tolist()), g0.tolist(), strict=True))
    d1 = dict(zip(map(tuple, p1.tolist()), g1.tolist(), strict=True))
    iota = float(qh.iota[NS // 2])
    co = {jk: g for jk, g in d0.items() if jk[0] * iota - jk[1] > 0}
    counter = {jk: g for jk, g in d0.items() if jk[0] * iota - jk[1] < 0}
    assert max(map(abs, co.values())) > 1.0 and max(map(abs, counter.values())) > 1.0  # both directions carry drive
    if angle == "zeta":
        assert all(d1[(j, -k)] == pytest.approx(g, rel=1e-12, abs=1e-9) for (j, k), g in d0.items())
    else:
        assert all(d1[(-j, k)] == pytest.approx(g, rel=1e-12, abs=1e-9) for (j, k), g in d0.items())


def test_amplitude_phase_density_and_passivity():
    """gamma is independent of the mode's amplitude and global phase (but not of the harmonics' relative phase), linear in the fast-ion
    density, and a spatially uniform Maxwellian or slowing-down distribution is passive: gamma <= 0 at every frequency."""
    qh, harm = relabel(torus(), 2), ((10, 6 + 20), (11, 6 + 22))
    base = drive(qh, harm, helical=3)
    c = 3.7 * jnp.exp(0.9j)
    assert drive(qh, harm, phi=c * MODE.astype(complex), helical=3) == pytest.approx(base, rel=1e-12)
    twist = MODE.astype(complex) * jnp.array([1.0, jnp.exp(1.2j)])
    assert abs(drive(qh, harm, phi=twist, helical=3) / base - 1) > 1e-2
    ions = alfvex.FastIons(density=1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)
    scaled = replace(ions, density=3.0 * ions.density)
    assert drive(qh, harm, scaled, helical=3) == pytest.approx(3 * base, rel=1e-12)
    for kind in ("maxwellian", "slowing_down"):
        uniform = alfvex.FastIons(density=1e17, temperature_ev=200e3, birth_ev=300e3, critical_ev=100e3, kind=kind)
        assert all(drive(qh, harm, uniform, omega=w, helical=3) < 0 for w in (2e5, 4e5, 8e5))


# --- regularizations are explicit parameters and gamma converges as each goes to zero ---


def helical_torus(iota, eps=0.1, delta=0.05):
    """Analytic ``B = B0 (1 - eps sqrt(s) cos(theta) - delta sqrt(s) cos(theta - zeta))``, one field period: a helical (2, 1) product
    harmonic of 1/|B| makes ``iota k_theta + k_zeta`` vanish at ``iota = 1/2``."""
    g, z = alfvex.circular_torus(s=S40, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=iota, epsilon_B=eps), jnp.zeros_like(S40)
    pad = lambda a: jnp.concatenate([a, z[:, None]], 1)
    pads = {k: pad(getattr(g, k)) for k in ("rmnc", "rmns", "zmnc", "zmns", "pmnc", "pmns", "bmns", "gmnc", "gmns")}
    bmnc = jnp.stack([3.0 + z, -3 * eps * jnp.sqrt(S40), z, -3 * delta * jnp.sqrt(S40)], 1)
    return replace(g, xm=jnp.array([0.0, 1, 2, 1]), xn=jnp.array([0.0, 0, 0, 1]), bmnc=bmnc, **pads)


def test_passing_boundary_and_node_regularizations_converge():
    """``boundary`` removes the layer ``lambda > (1 - boundary) / B_max`` (the log-singular trapped-passing edge); gamma converges to
    the 256-node value as it goes to 0 (relative error 1.4e-1, 1.8e-2, 1.0e-3, 2e-6 at 0.1, 0.01, 0.001, 1e-4: first order up to a
    logarithm) and in the Gauss-Legendre node count (3.5e-3, 9e-4, 3.5e-4, 2e-5 at 8, 16, 32, 64)."""
    tok, harm, opt = torus(), ((10, 6), (11, 6)), dict(helical=0, nzeta=1, ntheta=64)
    ref = drive(tok, harm, nodes=256, **opt)
    err = [abs(drive(tok, harm, nodes=64, boundary=b, **opt) / ref - 1) for b in (1e-1, 1e-2, 1e-3, 1e-4)]
    assert err[0] < 0.2 and err[1] < 2.5e-2 and err[2] < 1.5e-3 and err[3] < 1e-4 and err == sorted(err, reverse=True)
    nodes = [abs(drive(tok, harm, nodes=n, **opt) / ref - 1) for n in (8, 16, 32, 64)]
    assert nodes[0] < 5e-3 and nodes[3] < 1e-4 and nodes == sorted(nodes, reverse=True)


def test_birth_edge_smoothing_converges_quadratically():
    """The erfc-smoothed birth edge of a slowing-down distribution has relative width ``birth_width``; gamma converges as it goes to 0
    with error ``O(width^2)`` (successive differences shrink by 4 - 5 per halving) once ``nodes >~ 2 / width`` resolves the edge."""
    tok, harm = torus(), ((10, 6), (11, 6))
    dens = 1e17 * jnp.exp(-8 * S40)
    g = [
        drive(
            tok,
            harm,
            alfvex.FastIons(dens, kind="slowing_down", birth_ev=300e3, critical_ev=100e3, birth_width=w),
            helical=0,
            nzeta=1,
            ntheta=64,
            nodes=512,
        )
        for w in (0.08, 0.04, 0.02, 0.01)
    ]
    ratio = [(g[i] - g[i + 1]) / (g[i + 1] - g[i + 2]) for i in range(2)]
    assert all(4.0 < r < 5.5 for r in ratio) and abs(g[3] / (g[3] - (g[2] - g[3]) / 3) - 1) < 1e-3


def test_small_divisor_guard_converges_and_is_sensitive_near_rational_surfaces():
    """``guard`` in ``kappa / (kappa^2 + guard^2)``, the small-divisor cutoff of the orbit-angle inversion ``(iota d_theta + d_zeta) chi
    = h / <h> - 1`` (nothing to cut in axisymmetry: ``kappa = iota k_theta`` only vanishes at ``k_theta = 0``). Relative error against
    ``guard = 1e-6`` at ``guard = 0.1, 0.01, 0.001, 0.0001``: away from low-order rationals 6e-3, 8e-5, 1e-7, 1e-8; with
    ``iota = 1/2`` crossed at ``s = 1/4`` (shear 0.3) 5e-3, 2e-4, 1e-5, 1e-7; at ``iota = 1/2`` over the whole mode (shear 0.02) the
    resonant (2, -1) component of ``h`` is in the sum for every surface and the error is 2e-2, 1e-2, 3e-2, 2e-3."""
    harm, h = ((1, 1), (2, 1)), dict(helical=1, sidebands=2, ntheta=32, nzeta=16)
    rates = {"away": 0.43 + 0.03 * S40, "crossing": 0.5 + 0.3 * (S40 - 0.25), "flat": 0.5 + 0.02 * (S40 - 0.25)}
    err = {}
    for name, iota in rates.items():
        geo = helical_torus(iota)
        ref = drive(geo, harm, guard=1e-6, **h)
        err[name] = [abs(drive(geo, harm, guard=x, **h) / ref - 1) for x in (1e-1, 1e-2, 1e-3, 1e-4)]
    assert err["away"] == sorted(err["away"], reverse=True) and err["away"][2] < 1e-6
    assert err["crossing"][0] < 1e-2 and err["crossing"][1] < 5e-4 and err["crossing"][3] < 1e-6
    assert err["flat"][2] > 1e-2 > err["flat"][3] > 1e-4  # the sensitive case: guard must go below the shear-limited |kappa| ~ 1e-3


# --- ITPA ladder, rung 2: fixed-mode zero-orbit-width, passing particles only ---

# CAS3D-K (ZOW), Koenies et al. NF 58 126027 (2018), fig. 1a dotted curve, read from the vector figure: (T_f / keV, gamma / 1e3 s^-1);
# the points hidden behind other markers (100-135 keV) are not used. Passing and trapped content of the curve is not stated in the paper.
ZOW = {82: 4.26, 139: 14.60, 163: 19.98, 191: 25.17}


def test_zow_curve_is_bracketed_by_the_passing_only_drive():
    """ALFVEX is passing-only; the Koenies CAS3D-K (ZOW) curve is stated to have no FOW and no FLR but its trapped content is not given, so
    this is an unmatched comparison: ALFVEX / CAS3D-K = 0.58 - 0.60 from 82 to 191 keV (a constant share, as expected for a missing
    trapped contribution of about 40%, which is not established). Frozen-mode validity: |gamma| / omega = 6e-3 - 4e-2 (omega = 4.0e5)."""
    for t, zow in ZOW.items():
        gam = float(tae_gamma(float(t)))
        assert 0.5 < gam / (zow * 1e3) < 0.7 and gam / 4e5 < 0.05


def test_a_sector_mode_is_driven_as_the_standing_wave_of_its_two_travelling_components():
    """A cosine- or sine-sector mode ``x`` of :func:`alfvex.eigenmodes` is the standing wave ``Re sum x_h exp(i(m theta - n zeta))``,
    the sum of the travelling waves ``x / 2`` on ``(m, n)`` and ``conj(x) / 2`` on ``(-m, -n)``. In a tokamak with ``helical = 0``
    they resonate at ``k = n`` and ``k = -n`` and share the energy ``W / 2`` each, so they do not interfere and
    ``gamma = (gamma_+ + gamma_-) / 2`` exactly (``nzeta = 32`` resolves their ``exp(2 i n zeta)`` product). The counter-propagating
    wave is damped by the gradient term, which changes sign with ``j``, so the standing rate is far from ``gamma_+``."""
    tok, harm, opt = torus(), np.array([[10.0, 6.0], [11.0, 6.0]]), dict(helical=0, nzeta=32)
    plus, minus = drive(tok, harm, **opt), drive(tok, -harm, **opt)
    assert plus > 0 > minus
    for phi in (MODE, -1j * MODE):  # a cosine- and a sine-sector structure
        assert drive(tok, harm, phi=phi, standing=True, **opt) == pytest.approx((plus + minus) / 2, rel=1e-10)
    listed = drive(tok, np.concatenate([harm, -harm[:1]]), phi=jnp.concatenate([MODE, 0 * MODE[:, :1]], 1), standing=True, **opt)
    # (-10, -6) listed with no amplitude merges with its copy; its own sidebands widen the resonance set (8e-6 here)
    assert listed == pytest.approx((plus + minus) / 2, rel=1e-4)
    old = drive(tok, harm, phi=MODE, **opt)  # the travelling reading of the same structure
    assert old == plus and abs(drive(tok, harm, standing=True, **opt) / old - 1) > 1


def test_folded_rows_are_driven_as_the_travelling_wave_of_their_block():
    """A tokamak list holding n = 6 and n = -6 is one block on (m, 6) and (-m', 6). ``structures`` fold a (-m', 6) unknown onto
    the listed (m', -6) row as its conjugate: the same potential at t = 0, running backwards in time, so its drive is that of
    another wave. :func:`alfvex.eigen.travelling` puts the row back, and the rate equals that of the block's own harmonics."""
    from alfvex.eigen import travelling

    tok, opt = torus(), dict(helical=0, nzeta=32)
    h = np.array([[10.0, 6.0], [11.0, 6.0], [10.0, -6.0], [11.0, -6.0]])
    block = np.array([[10.0, 6.0], [11.0, 6.0], [-10.0, 6.0], [-11.0, 6.0]])
    ev, ref = alfvex.eigenmodes(tok, h, RHO), alfvex.eigenmodes(tok, block, RHO, parity="single")
    np.testing.assert_allclose(ev.omega2, ref.omega2, rtol=1e-10)
    folded = np.flatnonzero(
        (np.abs(np.asarray(ev.structures)[..., 2:]) ** 2).sum((1, 2)) > 0.9 * (np.abs(np.asarray(ev.structures)) ** 2).sum((1, 2))
    )
    assert len(folded) >= 3
    for k in folded[:: max(1, len(folded) // 3)][:3]:
        w = float(np.sqrt(ev.omega2[k]))
        want = drive(tok, block, phi=ref.structures[k], omega=w, **opt)
        hh, phi = travelling(tok, h, ev.structures[k])
        assert drive(tok, hh, phi=phi, omega=w, **opt) == pytest.approx(want, rel=1e-8)
        assert abs(drive(tok, h, phi=ev.structures[k], omega=w, **opt) / want - 1) > 0.1  # the folded reading


def test_a_pair_of_sector_modes_is_driven_as_a_two_mode_ledger():
    """Plan 8.5: two modes closer than the drive couples them are one 2 x 2 problem, dc/dt = (diag(-i omega) + Gamma) c.
    In a tokamak the cosine and sine modes of n = 6 are degenerate, so its rates are those of the two travelling waves,
    gamma_+ on (m, 6) and gamma_- on (-m, -6), to 1e-8. With the partner moved 20% away in frequency the coupling only
    shifts the diagonal (standing) rates by |Gamma_ab|^2 / delta omega, here below 1e-6 of them."""
    from alfvex.drive import pair_rates

    tok, h, opt = torus(), np.array([[10.0, 6.0], [11.0, 6.0]]), dict(helical=0, nzeta=32)
    cos, sin = (alfvex.eigenmodes(tok, h, RHO, parity=p) for p in (1, -1))
    k = len(cos.omega2) // 2
    w = float(np.sqrt(cos.omega2[k]))
    assert abs(np.sqrt(sin.omega2[k]) / w - 1) < 1e-10
    x = jnp.stack([cos.structures[k], sin.structures[k]])
    rate = lambda om, y: drive(tok, h, phi=y, omega=om, standing=True, **opt)  # noqa: E731
    ions = alfvex.FastIons(density=1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)  # as in drive()
    ledger = lambda om: pair_rates(om, x, jnp.array([False, True]), tok, h, ions, RHO, **{**LOOSE, **opt})  # noqa: E731
    plus, minus = drive(tok, h, phi=x[0], omega=w, **opt), drive(tok, -h, phi=jnp.conj(x[0]), omega=w, **opt)
    np.testing.assert_allclose(np.sort(ledger(jnp.array([w, w])).rates), np.sort([minus, plus]), rtol=1e-8)
    far = jnp.array([w, 1.2 * w])
    diag = [rate(far[0], x[0]), rate(far[1], x[1])]
    np.testing.assert_allclose(np.sort(ledger(far).rates), np.sort(diag), rtol=1e-6)


def test_cluster_top_is_lipschitz_where_the_projected_matrix_is_degenerate():
    """``top = lambda_max`` of the Hermitian 2 x 2 equals ``eigvalsh``; at Gamma_aa = Gamma_bb, Gamma_ab = 0 (an uncoupled tokamak
    pair) ``sqrt`` of zero gave a NaN gradient; with the double ``where`` it is the finite subgradient (1/2, 1/2, 0, 0)."""
    from alfvex.drive import _top

    for a, b, re, im in ((2.0, -1.0, 0.7, 0.0), (1.0, 1.0, 0.3, -0.2), (0.5, 0.1, 0.0, 0.0)):
        want = np.linalg.eigvalsh(np.array([[a, re + 1j * im], [re - 1j * im, b]])).max()
        assert float(_top(a, b, re, im)) == pytest.approx(want, rel=1e-14)
    grad = jax.grad(_top, (0, 1, 2, 3))(1.0, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(grad, [0.5, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(jax.grad(_top, (0, 1, 2, 3))(1.0, 1.0, 1e-3, 0.0), [0.5, 0.5, 1.0, 0.0], rtol=1e-12)


def test_a_sector_pair_is_reported_as_a_set_with_smooth_cluster_quantities():
    """Decision memo study_fax_design, part 3: the 2 x 2 rates of a pair have a square-root branch point (exceptional point,
    EP) where the coupling |Gamma_ab| equals half the splitting, and in a tokamak Gamma_aa = Gamma_bb, so a per-mode label is a
    tie. The pair is reported as a set (sorted, ``rates`` descending in index order, ``partner`` the other index), with the
    largest eigenvalue of the projected power matrix ``top = mean + sqrt((Gamma_aa - Gamma_bb)^2 / 4 + |Gamma_ab|^2)`` and the
    trace for optimizers. The degenerate n = 6 pair with the sine mode moved by hand to put the EP at fast-ion density scale
    c = 1: every ingredient is linear in c, so ``top`` and ``trace`` are linear and their derivatives equal central differences
    (step 2e-3 c) to 1e-6; the larger rate's derivative misses them by more than 0.1 at c = 1.001 (memo: 0.59 at 0.99 c_EP)."""
    from alfvex.drive import pair_rates

    tok, h, opt = torus(), np.array([[10.0, 6.0], [11.0, 6.0]]), dict(helical=0, nzeta=32)
    cos, sin = (alfvex.eigenmodes(tok, h, RHO, parity=p) for p in (1, -1))
    k = len(cos.omega2) // 2
    w, x = float(np.sqrt(cos.omega2[k])), jnp.stack([cos.structures[k], sin.structures[k]])
    ions = lambda c: alfvex.FastIons(density=c * 1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)  # noqa: E731
    run = lambda c, om: pair_rates(om, x, jnp.array([False, True]), tok, h, ions(c), RHO, **{**LOOSE, **opt})  # noqa: E731
    one = run(1.0, jnp.array([w, w]))
    assert one.partner.tolist() == [1, 0] and one.rates[0] >= one.rates[1]
    np.testing.assert_allclose(one.top, one.rates.max(), rtol=1e-8)  # degenerate: lambda_max(Gamma) is the larger rate
    np.testing.assert_allclose(one.trace, one.rates.sum(), rtol=1e-8)
    om = jnp.array([w, w + 2 * float(one.top[0] - one.trace[0] / 2)])  # splitting 2 |Gamma_ab|: the EP at c = 1
    for name in ("top", "trace", "rates"):
        f = lambda c, name=name: getattr(run(c, om), name)[0]  # noqa: E731
        ad, fd = float(jax.grad(f)(1.001)), float((f(1.002) - f(1.0)) / 2e-3)
        if name == "rates":
            assert abs(ad / fd - 1) > 0.1
        else:
            assert ad == pytest.approx(fd, rel=1e-6)


def test_an_unpaired_mode_has_the_gradient_of_its_own_rate():
    """Two cosine-sector modes have no partner, so each keeps its own standing-wave rate, and so does its gradient. The pair
    branch is still evaluated with the mode as its own partner, where the square root of the discriminant is at zero; at zero
    fast-ion density (every rate 0) its infinite derivative times the masked zero gave a NaN gradient."""
    from alfvex.drive import pair_rates

    tok, h, opt = torus(), np.array([[10.0, 6.0], [11.0, 6.0]]), dict(helical=0, nzeta=32)
    cos = alfvex.eigenmodes(tok, h, RHO, parity=1)
    k = len(cos.omega2) // 2
    w, x = jnp.sqrt(cos.omega2[k : k + 2]), cos.structures[k : k + 2]
    ions = lambda c: alfvex.FastIons(density=c * 1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)  # noqa: E731
    run = lambda c: pair_rates(w, x, jnp.array([False, False]), tok, h, ions(c), RHO, **{**LOOSE, **opt})  # noqa: E731
    own = lambda c: drive(tok, h, ions(c), phi=x[0], omega=w[0], standing=True, **opt)  # noqa: E731
    assert run(1.0).partner.tolist() == [0, 1]
    for c in (0.0, 1.0):
        np.testing.assert_allclose(jax.grad(lambda c: run(c).rates[0])(c), jax.grad(own)(c), rtol=1e-10)
    np.testing.assert_array_equal(run(1.0).rates, [own(1.0), drive(tok, h, ions(1.0), phi=x[1], omega=w[1], standing=True, **opt)])


def test_pair_rates_do_not_depend_on_the_sign_of_an_eigenvector():
    """An eigensolver returns each mode up to its sign. The coupling Gamma_ab of a pair is odd in the sign of either mode and
    enters only as |Gamma_ab|^2, so the rates, ``top``, ``trace``, ``drive_risk`` and its gradient (fast-ion density scale and
    the two frequencies) must not change when the sine mode is flipped. The pair is split by 1% and 20% in frequency, where
    the own rates at omega_a, omega_b differ from those at the mean frequency of the cross terms: subtracting them from the
    two-sign rates moved ``top`` under a flip by 6e-5 and 5% relative. The degenerate pair at zero density has a zero
    discriminant; its rates take the zero subgradient of the square root there, as ``top`` does, instead of NaN."""
    from alfvex.drive import pair_rates

    tok, h, opt = torus(), np.array([[10.0, 6.0], [11.0, 6.0]]), dict(helical=0, nzeta=32)
    cos, sin = (alfvex.eigenmodes(tok, h, RHO, parity=p) for p in (1, -1))
    k = len(cos.omega2) // 2
    w, x = float(np.sqrt(cos.omega2[k])), jnp.stack([cos.structures[k], sin.structures[k]])
    ions = lambda c: alfvex.FastIons(density=c * 1e17 * jnp.exp(-8 * S40), temperature_ev=200e3)  # noqa: E731
    run = lambda c, om, y: pair_rates(om, y, jnp.array([False, True]), tok, h, ions(c), RHO, **{**LOOSE, **opt})  # noqa: E731
    risk = lambda c, om, y: alfvex.drive_risk(run(c, om, y).rates)  # noqa: E731
    flip = x.at[1].multiply(-1.0)
    for om in (jnp.array([w, 1.01 * w]), jnp.array([w, 1.2 * w])):
        for a, b in zip(run(1.0, om, x), run(1.0, om, flip), strict=True):
            np.testing.assert_allclose(b, a, rtol=1e-13)
        for a, b in zip(jax.grad(risk, (0, 1))(1.0, om, x), jax.grad(risk, (0, 1))(1.0, om, flip), strict=True):
            np.testing.assert_allclose(b, a, rtol=1e-12)
    np.testing.assert_allclose(jax.jit(lambda c: run(c, om, flip).top)(1.0), run(1.0, om, x).top, rtol=1e-12)  # traced pairs
    own = jax.grad(lambda c: drive(tok, h, ions(c), phi=x[0], omega=w, standing=True, **opt))(0.0)
    np.testing.assert_allclose(jax.grad(lambda c: run(c, jnp.array([w, w]), x).rates[0])(0.0), own, rtol=1e-6)


# --- the kit case of the radial derivative (plan step 1.5): Koenies torus, n = 1e17 (1 - 0.65 s), two Gaussians at s = 1/4 ---

ATOMIC_D = 2.01410178  # atomic deuterium mass (u): the plan's numbers of step 1.5 were measured with it


def kit_run(ns, nodes):
    """``growth_rate`` on ``ns`` surfaces and ``nodes`` pitches of the case of plan step 1.5 (32 theta points, axisymmetric)."""
    s = (jnp.arange(ns) + 0.5) / ns
    geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
    phi = jnp.stack([jnp.exp(-(((jnp.sqrt(s) - 0.5) / 0.0425) ** 2) / 2)] * 2, axis=1)
    return s, lambda ions, **o: alfvex.growth_rate(4e5, phi, geo, HARM, ions, RHO, **{"nodes": nodes, "ntheta": 32, **AXI, **o})


@pytest.mark.parametrize(("ns", "nodes", "ref", "nuclear"), [(32, 32, -3549.327652, -3548.191645), (40, 16, -3598.463681, -3597.311593)])
def test_temperature_profile_is_differentiated_at_fixed_energy(ns, nodes, ref, nuclear):
    """``d_s F0 = f_M {n' + n [E/T - 3/2] T'/T}`` at fixed ``E`` (section 7: radial derivatives at fixed E and mu) for
    ``T = 139 [1 + 0.8 (s - 1/4)]`` keV, ``n = 1e17 (1 - 0.65 s)``. Oracle: the same kernel with a distribution written here whose radial
    term is the centred difference (h = 1e-5 in s) of ``n(s) f_M(E; T(s))`` at the fixed resonant energy, so the geometry and resonance
    weights are shared and only ``d_s F0`` is tested. Plan step 1.5 gives -3549.33 (32 x 32) and -3598.46 s^-1 (40 x 16) at the atomic
    deuterium mass; 1.2.0 returned +2297.92 (T aligned with the pitch axis), a shape error, or +1318.16 / +1336.02 (T' dropped).
    Tolerance 1e-8: the truncation of the centred difference, h^2 |d^3F/ds^3| / |dF/ds| < 1e-8 for E/T < 10 and T'/T < 0.8.
    ``nuclear``: the same case at the default nuclear deuteron mass, a regression value of this code."""
    s, run = kit_run(ns, nodes)
    dens, temp = (lambda x: 1e17 * (1 - 0.65 * x)), (lambda x: 139e3 * (1 + 0.8 * (x - 0.25)))
    m, e, col, h = ATOMIC_D * AMU, 1.602176634e-19, s[:, None], 1e-5
    maxwell = lambda x, v: dens(x) * (m / (2 * jnp.pi * temp(x) * e)) ** 1.5 * jnp.exp(-0.5 * m * v**2 / (temp(x) * e))  # noqa: E731

    def oracle(v, ions):  # (dF/dE per unit density, F) with F = (d_s F0 at fixed E) / n', so that the kernel's n' F is d_s F0
        return -maxwell(col, v) / (dens(col) * temp(col) * e), (maxwell(col + h, v) - maxwell(col - h, v)) / (2 * h * -0.65e17)

    ions = alfvex.FastIons(dens(s), temp(s), mass_amu=ATOMIC_D)
    with pytest.MonkeyPatch.context() as patch, jax.disable_jit():
        patch.setattr(alfvex.drive, "_distribution", oracle)
        reference = float(run(ions))
    assert reference == pytest.approx(ref, rel=1e-8)
    for t in (temp(s), temp(s)[:, None]):  # one value per surface, as a vector or a column
        assert float(run(replace(ions, temperature_ev=t))) == pytest.approx(reference, rel=1e-8)
    flat = run(replace(ions, temperature_ev=jnp.full(ns, 139e3)))
    assert flat == pytest.approx(run(replace(ions, temperature_ev=139e3)), rel=1e-12)  # a flat profile is the scalar
    with pytest.raises(ValueError):
        run(replace(ions, temperature_ev=temp(s)[:5]))
    assert float(run(alfvex.FastIons(dens(s), temp(s)))) == pytest.approx(nuclear, rel=1e-9)


def test_zero_guard_sets_the_mean_of_the_orbit_angle_to_zero():
    """The orbit angle ``chi`` of ``(iota d_theta + d_zeta) chi = h / <h> - 1`` is defined up to a constant: its ``k = 0`` Fourier
    component is 0/0 at ``guard = 0`` and is set to zero. Plan step 1.5 (b): 8220.74853 s^-1 on 24 surfaces and 8 pitches (Koenies
    density, 139 keV, atomic deuterium mass), equal to the result at ``guard = 1e-6`` within 1e-13 (the gate of the step; the guard
    enters at second order). A zero divisor of a nonconstant component (here ``iota = 1/2``, ``(k_theta, k_zeta) = (2, -1)``) has no
    finite inverse and raises on the host."""
    s, run = kit_run(24, 8)
    c0, c1, c2, c3 = 0.49123, 0.298228, 0.198739, 0.521298  # koenies_density on these surfaces
    ions = alfvex.FastIons(1.44131e17 * c3 * jnp.exp(-(c2 / c1) * jnp.tanh((jnp.sqrt(s) - c0) / c2)), 139e3, mass_amu=ATOMIC_D)
    zero = float(run(ions, guard=0.0))
    assert zero == pytest.approx(8220.74853, rel=1e-9)
    assert zero == pytest.approx(float(run(ions, guard=1e-6)), rel=1e-13)
    assert float(run(replace(ions, mass_amu=alfvex.FastIons().mass_amu), guard=0.0)) == pytest.approx(8220.197188, rel=1e-9)  # regression
    with pytest.raises(ValueError, match="rational"):
        drive(helical_torus(0.5 + 0 * S40), ((1, 1), (2, 1)), helical=1, sidebands=2, ntheta=32, nzeta=16, guard=0.0)
    assert jnp.isfinite(drive(helical_torus(0.5 + 0 * S40), ((1, 1), (2, 1)), helical=1, sidebands=2, ntheta=32, nzeta=16, guard=1e-3))


def test_species_mass_is_nuclear_and_charge_is_explicit():
    """Section 7 of the plan: nuclear masses, charge numbers explicit. The default species is the deuteron, 2.013553212 u (CODATA 2018),
    not the deuterium atom (2.01410178 u, which adds the electron); the bulk ions of ``ion_landau_damping`` are protons, 1.00727647 u.
    The drift work ``Ze v_d . dE`` does not depend on ``Z`` and the radial term of ``Q F = dF/dE + j dF/ds / (omega Z e psi')`` goes as
    ``1/Z``, so ``gamma(Z = 2) = (gamma(1) + gamma(-1)) / 2 + (gamma(1) - gamma(-1)) / 4`` (algebraic, to rounding). Zero charge
    divides by zero and is refused."""
    assert alfvex.FastIons().mass_amu == pytest.approx(2.013553212, rel=1e-9)
    s, run = kit_run(24, 8)
    g1, gm, g2 = (float(run(alfvex.FastIons(1e17 * (1 - 0.65 * s), 139e3, charge=z))) for z in (1.0, -1.0, 2.0))
    assert g2 == pytest.approx((g1 + gm) / 2 + (g1 - gm) / 4, rel=1e-12) and abs(g1 - gm) > 0.1 * abs(g1)
    with pytest.raises(ValueError, match="charge"):
        alfvex.FastIons(charge=0.0)
    with pytest.raises(ValueError, match="charge"):
        alfvex.ion_landau_damping(4e5, TAE, ITPA, HARM, 20e3, 2e19, charge=0, **AXI)
    bulk = [alfvex.ion_landau_damping(4e5, TAE, ITPA, HARM, 20e3, 2e19, **AXI, **m) for m in ({}, {"mass_amu": 1.00727647})]
    assert bulk[0] == bulk[1]  # the bulk ions default to protons


def _field(c, s, xm, xn, nt, nz):
    """Samples ``(1, nt, nz)`` on the kernel grid and the harmonics of ``|B| = sum c cos(m t - n z) + s sin(m t - n z)``."""
    th, ze = np.meshgrid(2 * np.pi * np.arange(nt) / nt, 2 * np.pi * np.arange(nz) / nz, indexing="ij")
    field = (*(jnp.atleast_2d(jnp.asarray(a, float)) for a in (c, s)), *(jnp.asarray(a, float) for a in (xm, xn)))
    return alfvex.geometry.synthesize(*field, jnp.asarray(th), jnp.asarray(ze))[0], field


@pytest.mark.parametrize("p", [0.2, 0.37, 0.5])
def test_passing_boundary_maximum_on_a_helical_ridge(p):
    """``B = 3 (1 + 0.05 cos(theta - zeta - c))`` has its maximum 3.15 T on a ridge across both grid axes, between samples
    (``c = p dtheta``) and at phases that are not cell fractions. Newton on the Fourier series from the largest sample finds it to
    rounding (decision memo study_fax_design, part 4: 4e-16 on a quasi-helical field, against 5.1e-5 for the 3 x 3 quadratic fit);
    tolerance 1e-14 T (50 ulp of 3.15). It is never below the largest sample."""
    for nt, nz, c in ((32, 16, p * 2 * np.pi / 32), (64, 32, p * 2 * np.pi / 64), (32, 16, 1.1 + p)):
        b, field = _field([3.0, 0.15 * np.cos(c)], [0.0, 0.15 * np.sin(c)], [0, 1], [0, 1], nt, nz)
        got = float(alfvex.drive._bmax(b, field)[0])
        assert abs(got - 3.15) < 1e-14 and got >= float(jnp.max(b))


def test_passing_boundary_maximum_is_smooth_under_a_translation():
    """A quasi-helical |B| (nfp 4, the maximum off the symmetry points) translated by ``d`` in theta over three cells of the 64 x 32
    grid: the true ``B_max`` does not change, so its derivative is 0. Memo part 4 measured 6.3e-4 T^-1/rad jumps for the quadratic
    fit and 2.7e-10 for Newton; gate 1e-9 on the value spread and on the derivative (121 points). Flat and zeta-free fields keep
    the sample and the one-angle Newton step."""
    m, n = np.array([0, 1, 1, 2, 0]), np.array([0, 4, 0, 4, 4])
    amp, ph = np.array([1.0, 0.08, 0.02, 0.015, 0.01]), np.array([0.0, 0.3, -0.7, 1.1, 0.4])
    bmax = lambda d: alfvex.drive._bmax(*_field(amp * jnp.cos(ph + m * d), amp * jnp.sin(ph + m * d), m, n, 64, 32))[0]  # noqa: E731
    d = np.linspace(0.0, 3 * 2 * np.pi / 64, 121)
    values = np.array([float(bmax(x)) for x in d])
    slopes = np.array([float(jax.grad(bmax)(x)) for x in d])
    assert np.ptp(values) < 1e-9 and np.abs(slopes).max() < 1e-9
    flat = jax.value_and_grad(lambda c: alfvex.drive._bmax(*_field([c], [0.0], [0], [0], 8, 4))[0])(3.0)  # every sample ties
    assert flat[0] == 3.0 and flat[1] == pytest.approx(1.0, rel=1e-12)
    axis = alfvex.drive._bmax(*_field([3.0, 0.15 * np.cos(0.01)], [0.0, 0.15 * np.sin(0.01)], [0, 1], [0, 0], 64, 1))
    assert abs(float(axis[0]) - 3.15) < 1e-14  # nzeta = 1: no zeta curvature, Newton in theta alone
    seam = [
        alfvex.drive._bmax(*_field([3.0, 0.15 * np.cos(d)], [0.0, 0.15 * np.sin(d)], [0, 1], [0, 0], 64, 1))[0]
        for d in (np.pi / 64, -np.pi / 64)
    ]
    assert abs(float(seam[0] - seam[1])) < 1e-14  # the tie of samples 63 and 0 wraps across the seam


def test_passing_boundary_maximum_falls_back_to_the_largest_sample():
    """Samples whose largest point sits where the series has only positive curvature and a nonzero slope (``B = cos theta``
    sampled as ``cos(theta - 0.6 pi)``): Newton takes no step and the root is not stationary. The value is then the largest
    sample (memo study_fax_design, part 4.5: fallback to the sample), not NaN."""
    b = _field([0.0, np.cos(0.6 * np.pi)], [0.0, np.sin(0.6 * np.pi)], [0, 1], [0, 0], 10, 1)[0]
    field = _field([0.0, 1.0], [0.0, 0.0], [0, 1], [0, 0], 10, 1)[1]
    assert float(alfvex.drive._bmax(b, field)[0]) == float(jnp.max(b))


def test_growth_rate_uses_the_refined_maximum():
    """``B = B0 (1 - eps sqrt(s) cos(theta - c))`` with ``c = 0.3 dtheta``: the maximum lies between samples, so the passing boundary of
    ``growth_rate`` moves by the refinement (relative O(eps dtheta^2) ~ 1e-5) and gamma with it."""
    tok = torus()
    c = 0.3 * 2 * np.pi / 64
    rotated = replace(tok, bmnc=tok.bmnc.at[:, 1].multiply(np.cos(c)), bmns=tok.bmns.at[:, 1].set(tok.bmnc[:, 1] * np.sin(c)))
    run = lambda: drive(rotated, ((10, 6), (11, 6)), helical=0, nzeta=1, ntheta=64)  # noqa: E731
    with pytest.MonkeyPatch.context() as patch, jax.disable_jit():
        patch.setattr(alfvex.drive, "_bmax", lambda b, field: jnp.max(b, axis=(1, 2)))
        sampled = float(run())
    assert abs(float(run()) / sampled - 1) > 1e-7


def curved_error(n_s):
    """Relative error of the kernel against the analytic-derivative oracle on ``n_s`` surfaces (see the test below)."""
    s, run = kit_run(n_s, 8)
    col, m, e = s[:, None], alfvex.FastIons().mass_amu * AMU, 1.602176634e-19
    dens, ddens = 1e17 * jnp.exp(-3 * col), -3e17 * jnp.exp(-3 * col)
    temp, dtemp = 139e3 * (1 + 0.8 * (col - 0.25) - 0.6 * (col - 0.25) ** 2), 139e3 * (0.8 - 1.2 * (col - 0.25))

    def oracle(v, ions):  # F = (analytic d_s F0) / (the kernel's n'), so that the kernel's n' F is the analytic d_s F0
        fm = (m / (2 * jnp.pi * temp * e)) ** 1.5 * jnp.exp(-0.5 * m * v**2 / (temp * e))
        exact = fm * (ddens + dens * (0.5 * m * v**2 / (temp * e) - 1.5) * dtemp / temp)
        return -fm / (temp * e), exact / alfvex.geometry._d_ds(dens, s)

    ions = alfvex.FastIons(dens[:, 0], temp[:, 0])
    with pytest.MonkeyPatch.context() as patch, jax.disable_jit():
        patch.setattr(alfvex.drive, "_distribution", oracle)
        reference = float(run(ions))
    return abs(float(run(ions)) / reference - 1)


def test_curved_profiles_converge_to_the_analytic_fixed_energy_derivative():
    """Curved ``n = 1e17 exp(-3 s)`` and ``T = 139 [1 + 0.8 (s - 1/4) - 0.6 (s - 1/4)^2]`` keV: the oracle is the kernel with the analytic
    ``d_s F0 = f_M [n' + n (E/T - 3/2) T'/T]``. The kernel takes ``n'`` and ``T'`` by the three-point derivative on the surfaces (second
    order, ``alfvex.geometry._d_ds``), so the error falls by 4 from 32 to 64 surfaces (accepted 3 to 5); measured 3.7e-3 on 32."""
    errs = [curved_error(n_s) for n_s in (32, 64)]
    assert 3 < errs[0] / errs[1] < 5


def test_zero_guard_mask_keeps_the_derivative_at_an_exact_rational_zero():
    """At ``iota = 1/2`` the harmonic (2, -1) of the grid has ``kappa = 0`` exactly; with ``guard > 0`` its inverse ``kappa / (kappa^2 +
    guard^2)`` is 0 with slope ``1 / guard^2`` in iota. Only the constant component is masked, so ``jax.grad`` in a uniform iota shift
    equals the central difference (h = 1e-8, far below guard = 1e-3; tolerance 1e-5). Masking every ``kappa == 0`` would set that
    slope to ``1 / (guard^2 + 1)``."""
    f = lambda t: drive(helical_torus(0.5 + t + 0 * S40), ((1, 1), (2, 1)), helical=1, sidebands=2, ntheta=32, nzeta=16, guard=1e-3)  # noqa: E731
    h = 1e-8
    assert float(jax.grad(f)(0.0)) == pytest.approx(float((f(h) - f(-h)) / (2 * h)), rel=1e-5)


def test_soft_bmax_is_smooth_across_a_swap_of_maxima_and_bounded():
    """Two bumps of |B| exchange the global maximum at a = 0: the hard maximum has a slope jump there, so a central difference
    across the swap misses both one-sided derivatives; the soft maximum (``softness``) is smooth, so AD matches the central
    difference, and it lies within ``softness <|B|> ln(T Z)`` above the largest sample."""
    from alfvex.drive import _soft_max

    th, ze = np.meshgrid(np.linspace(0, 2 * np.pi, 32, endpoint=False), np.linspace(0, 2 * np.pi, 16, endpoint=False), indexing="ij")
    bump = lambda z: np.exp(-((th - np.pi) ** 2 + (ze - z) ** 2) / 0.3)  # noqa: E731
    B = lambda a: jnp.asarray(1.0 + (0.1 + a) * bump(0)[None] + (0.1 - a) * bump(np.pi)[None])  # noqa: E731
    hard = lambda a: jnp.max(B(a))  # noqa: E731
    h = 1e-4
    assert abs((hard(h) - hard(-h)) / (2 * h)) < 0.5 * abs(jax.grad(hard)(h))  # the hard maximum kinks: slopes +1 and -1
    for s in (1e-2, 1e-3):
        soft = lambda a, s=s: _soft_max(B(a), s)[0]  # noqa: E731
        assert float(jax.grad(soft)(0.0)) == pytest.approx(float((soft(h) - soft(-h)) / (2 * h)), rel=1e-5, abs=1e-6)
        top, bound = float(jnp.max(B(0.0))), s * float(jnp.mean(B(0.0))) * np.log(B(0.0).size)
        assert top <= float(soft(0.0)) <= top + bound
    tok = torus()
    rates = [drive(tok, ((10, 6), (11, 6)), helical=0, nzeta=1, softness=s) for s in (None, 1e-3)]
    assert rates[1] == pytest.approx(rates[0], rel=0.05)  # a small bias in the passing boundary
    for bad in (0.0, -1e-3, np.nan, np.inf):
        with pytest.raises(ValueError, match="softness must be positive and finite"):
            drive(tok, ((10, 6), (11, 6)), helical=0, nzeta=1, softness=bad)
    assert jnp.isnan(_soft_max(B(0.0), jnp.asarray(-1e-3)))  # under jit the check is skipped: NaN, not a soft minimum


def test_soft_bmax_drive_gradient_across_a_swap_of_maxima():
    """|B| = B0 (1 - eps sqrt(s) cos(theta) + 0.01 cos(2 zeta) + a cos(zeta)) has maxima at zeta = 0 and pi that swap at a = 0. At
    a = 2e-4 they differ by 1.2e-3 T, inside the soft temperature 1e-3 <|B|>, so both carry weight. jax.grad of the rate in a matches
    central differences at h = 1e-5 and 1e-6 (measured 1.4e-6 and 2.1e-8: second order); the hard rate's central difference at
    h = 1e-3 crosses the swap and misses its derivative by 68%. Only the k = n resonances (helical = 0): enough for B_max."""

    def rate(a, softness):
        g, z = torus(), jnp.zeros((NS, 2))
        pads = {k: jnp.concatenate([getattr(g, k), z], 1) for k in ("rmnc", "rmns", "zmnc", "zmns", "pmnc", "pmns", "bmns", "gmnc", "gmns")}
        bmnc = jnp.concatenate([g.bmnc, 3 * jnp.stack([0.01 + 0 * S40, 2e-4 + a + 0 * S40], 1)], 1)
        geo = replace(g, xm=jnp.array([0.0, 1, 2, 0, 0]), xn=jnp.array([0.0, 0, 0, 2, 1]), bmnc=bmnc, **pads)
        return drive(geo, ((10, 6), (11, 6)), helical=0, sidebands=1, ntheta=32, nzeta=16, softness=softness)

    grad = float(jax.grad(rate)(0.0, 1e-3))
    for h, tol in ((1e-5, 1e-5), (1e-6, 1e-6)):
        assert grad == pytest.approx(float((rate(h, 1e-3) - rate(-h, 1e-3)) / (2 * h)), rel=tol)
    hard = lambda a: rate(a, None)  # noqa: E731
    assert abs(float((hard(1e-3) - hard(-1e-3)) / 2e-3) / float(jax.grad(hard)(0.0)) - 1) > 0.5
