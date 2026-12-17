"""Continuum gates: analytic uniform-field limit, STELLGAP CTOK parity, gap formulas."""

import functools
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from netCDF4 import Dataset

import alfvex
from alfvex.continuum import MU0, generalized_eigh, spectral_blocks
from alfvex.eigen import dense, global_matrices
from alfvex.geometry import symmetric

DATA = Path(__file__).parent / "data"


def test_uniform_field_continuum_is_k_parallel_v_alfven():
    geo = alfvex.circular_torus(iota=jnp.linspace(0.3, 0.6, 24))
    harmonics = alfvex.mode_family((1, 2), 4)
    rho = alfvex.mass_density(1e19, 2.0)
    f = alfvex.continuum(geo, harmonics, rho)
    k = (harmonics[:, 1] - harmonics[:, 0] * geo.iota[:, None]) / 5.5
    exact = jnp.sort(jnp.abs(k) * 2.7 / jnp.sqrt(MU0 * rho) / (2 * jnp.pi), axis=1)
    np.testing.assert_allclose(f, exact, rtol=1e-9)


def test_matrices_are_hermitian_and_resolution_converged():
    geo = alfvex.read_boozmn(DATA / "boozmn_ctok.nc").surfaces(slice(10, 90, 10))
    h = alfvex.mode_family(2, 6)
    K, M = alfvex.continuum_matrices(geo, h, 3.4e-8)
    np.testing.assert_allclose(K, jnp.conj(jnp.swapaxes(K, -1, -2)), atol=1e-12 * float(jnp.abs(K).max()))
    np.testing.assert_allclose(alfvex.continuum(geo, h, 3.4e-8, 32, 32), alfvex.continuum(geo, h, 3.4e-8, 64, 64), rtol=1e-9)


@functools.cache
def _ctok_khz():
    """ALFVEX continuum of the packet ``boozmn_ctok.nc`` (n = 2, m = 0..12, deuterium at 1e19 m^-3), kHz."""
    with pytest.warns(UserWarning, match="outer half surface .* is not in the file"):  # jlist = 2..100 of ns_b = 101
        geo = alfvex.read_boozmn(DATA / "boozmn_ctok.nc")
    rho = alfvex.mass_density(1e19, 2 * 1.00727647)  # two proton masses; STELLGAP uses 2 x 1.67e-27 kg (plasma.dat)
    return np.asarray(geo.s), np.asarray(jax.jit(lambda g: alfvex.continuum(g, alfvex.mode_family(2, 12), rho))(geo)) / 1e3


def _stellgap_ctok_errors(name):
    """Relative L2 error of the 13 sorted branches per surface against a STELLGAP CTOK reference, on the 97 common surfaces."""
    s, khz = _ctok_khz()
    ref = np.load(DATA / name)
    # STELLGAP averages half-mesh rows k, k+1 onto full surface k = 2..ns-1 but labels it
    # k/(ns-1) (stellgap rho = nsurf/nsurf_max), one cell outward of the physical (k-1)/(ns-1).
    s_ref = ref["s"] - 1.0 / 100.0  # boozmn_ctok.nc has ns_b = 101
    inside = (s > s_ref[0]) & (s < s_ref[-1])
    expected = np.stack([np.interp(s[inside], s_ref, col) for col in ref["khz"].T], axis=1)
    return s[inside], np.linalg.norm(khz[inside] - expected, axis=1) / np.linalg.norm(expected, axis=1)


def test_stellgap_ctok_parity():
    """Against STELLGAP rebuilt with the outer Boozer half surface restored from the packet's WOUT (plan step 1.6:
    measured maximum 0.70%, mean 0.42%, 95th percentile 0.67%; gate maximum 1%, mean 0.5%)."""
    s, errors = _stellgap_ctok_errors("stellgap_ctok_edge_continuum.npz")
    assert errors.size == 97
    assert np.max(errors) < 1e-2 and np.mean(errors) < 5e-3


def test_archived_stellgap_ctok_fails_at_the_edge_without_the_outer_half_surface(tmp_path):
    """The packet STELLGAP output was built from a metric whose outer surface averages the last half surface with zeros
    (``metric_element_create_ver8.46.f``, lines 9-17): ALFVEX differs by 5.20% at s = 0.965 and 16.45% at s = 0.975 (plan step 1.6),
    and the two references agree inside, where the restored surface does not enter."""
    s, errors = _stellgap_ctok_errors("stellgap_ctok_continuum.npz")
    np.testing.assert_allclose(s[-2:], [0.965, 0.975])
    np.testing.assert_allclose(errors[-2:], [0.0520, 0.1645], rtol=1e-2)
    old, new = (np.load(DATA / f) for f in ("stellgap_ctok_continuum.npz", "stellgap_ctok_edge_continuum.npz"))
    np.testing.assert_array_equal(old["s"], new["s"])
    drift = np.linalg.norm(old["khz"] - new["khz"], axis=1) / np.linalg.norm(new["khz"], axis=1)
    assert drift[old["s"] < 0.85].max() < 1e-6 and drift.max() > 0.1
    complete = tmp_path / "boozmn_ctok.nc"  # the same file with ns_b = 100: its last half surface is present
    complete.write_bytes((DATA / "boozmn_ctok.nc").read_bytes())
    with Dataset(complete, "a") as ds:
        ds["ns_b"].assignValue(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alfvex.read_boozmn(complete)


def test_gaps_and_gap_location():
    center, width = alfvex.gaps(jnp.array([[1.0, 2.0, 5.0, 5.5], [0.0, 3.0, 3.5, 4.0]]))
    np.testing.assert_allclose(center, [3.5, 1.5])
    np.testing.assert_allclose(width, [3.0, 3.0])
    assert alfvex.gap_location(1, 1, 1) == pytest.approx((2 / 3, 1 / 3))  # TAE: iota = 2n/(2m+1)
    assert alfvex.gap_location(4, 1, 0, -1, 4)[0] == pytest.approx(2.0)  # MAE: iota = (2n - nfp)/(2m)


def test_elliptic_two_mode_gap_has_full_width_two_f0_c():
    """``circular_torus(iota=1)``, ellipticity kappa on the (0, 1)-(2, 1) crossing: the edge separation is ``2 f0 |c|``,
    ``c = (kappa^2 - 1) / (2 (kappa^2 + 1))`` the complex Fourier coefficient of ``|grad s|^2 / <|grad s|^2> - 1``, and
    ``|c|^2 (iota dm - n)^2`` of the cost is the squared full width in ``w_A`` units (``w_A = B0 / (R0 sqrt(mu0 rho))``)."""
    base, kappa, harmonics, rho = alfvex.circular_torus(iota=1.0), 1.001, [[0, 1], [2, 1]], alfvex.mass_density(1e19, 2.0)
    geo = replace(base, zmns=base.zmns.at[:, 1].multiply(kappa))
    f0 = alfvex.continuum(base, harmonics, rho)[:, 0]  # both branches cross at f0
    c = (kappa**2 - 1) / (2 * (kappa**2 + 1))
    center, width = alfvex.gaps(alfvex.continuum(geo, harmonics, rho))
    np.testing.assert_allclose(width, 2 * f0 * c, rtol=1e-6)
    np.testing.assert_allclose(center, f0, rtol=1e-6)
    f_a = 2.7 / (5.5 * jnp.sqrt(MU0 * rho)) / (2 * jnp.pi)
    assert alfvex.continuum_cost(geo, (0, 0)) / 2 == pytest.approx(jnp.sum((width / f_a) ** 2), rel=1e-2)  # +-(dm, n) twice


def test_radial_derivative_on_irregular_grids():
    from alfvex.geometry import _d_ds

    s = jnp.array([0.1, 0.2, 0.8])
    np.testing.assert_allclose(_d_ds(s**2, s), 2 * s, atol=1e-14)
    s = jnp.array([0.05, 0.12, 0.3, 0.41, 0.66, 0.7, 0.98])  # irregular: exact for quadratics, shape-agnostic
    a = jnp.stack([s**2, 1 - 3 * s], axis=1)
    np.testing.assert_allclose(_d_ds(a, s), jnp.stack([2 * s, -3 + 0 * s], axis=1), atol=1e-13)
    err = []
    for n in (16, 32, 64):  # jittered grid, second-order convergence including the ends
        x = jnp.linspace(0.0, 1.0, n) + 0.3 * jnp.sin(7.0 * jnp.arange(n)) / n
        err.append(float(jnp.abs(_d_ds(jnp.sin(3 * x), x) - 3 * jnp.cos(3 * x)).max()))
    assert err[0] / err[1] > 3.5 and err[1] / err[2] > 3.5


@pytest.mark.parametrize("shape", [(20, 3), (3, 20)])
def test_read_boozmn_orientation_follows_named_dimensions(tmp_path, shape):
    from netCDF4 import Dataset

    ns, mn = shape
    rng = np.random.default_rng(0)
    path = tmp_path / "boozmn_synth.nc"
    with Dataset(path, "w") as ds:
        for name, size in (("radius", ns + 2), ("comput_surfs", ns), ("mn_mode", mn), ("mn_modes", mn), ("pack_rad", ns)):
            ds.createDimension(name, size)
        bmnc = rng.normal(size=(ns, mn))
        for name, dims, value, kind in (
            ("bmnc_b", ("pack_rad", "mn_modes"), bmnc, "f8"),
            ("jlist", ("comput_surfs",), np.arange(2, ns + 2), "i4"),
            ("ixm_b", ("mn_mode",), np.arange(mn), "i4"),
            ("ixn_b", ("mn_mode",), np.zeros(mn), "i4"),
            *((name, ("radius",), np.ones(ns + 2), "f8") for name in ("iota_b", "bvco_b", "buco_b")),
        ):
            ds.createVariable(name, kind, dims)[:] = value
    geo = alfvex.read_boozmn(path)
    assert geo.bmnc.shape == shape and geo.rmnc.shape == shape
    np.testing.assert_array_equal(geo.bmnc, bmnc)


def test_read_boozmn_without_jlist_numbers_rows_as_booz_xform(tmp_path):
    """A file without ``jlist`` holds the half surfaces 2..ns: its rows were read as 1..ns - 1, one surface inward, with s < 0 first
    and the profiles shifted by one row."""
    from netCDF4 import Dataset

    src = Path(__file__).parent / "data" / "boozmn_ctok.nc"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = alfvex.read_boozmn(src)
    with Dataset(src) as a, Dataset(tmp_path / "boozmn_nojlist.nc", "w") as b:
        for name, dim in a.dimensions.items():
            b.createDimension(name, len(dim))
        for name, v in a.variables.items():
            if name != "jlist":  # CTOK's rows are 2..100, every half surface up to its gap at the edge
                b.createVariable(name, v.datatype, v.dimensions)[...] = v[...]
    with pytest.warns(UserWarning, match="outer half surface 101"):  # the rows stop at 100 of ns_b = 101, as with jlist
        geo = alfvex.read_boozmn(tmp_path / "boozmn_nojlist.nc")
    for name in ("s", "iota", "G", "I", "bmnc"):
        np.testing.assert_array_equal(getattr(geo, name), getattr(ref, name))
    with Dataset(tmp_path / "boozmn_nojlist.nc") as a, Dataset(tmp_path / "boozmn_bare.nc", "w") as b:  # neither jlist nor ns_b
        for name, dim in a.dimensions.items():
            b.createDimension(name, len(dim))
        for name, v in a.variables.items():
            if name != "ns_b":
                b.createVariable(name, v.datatype, v.dimensions)[...] = v[...]
    bare = alfvex.read_boozmn(tmp_path / "boozmn_bare.nc")  # ns is then the last row, 100
    np.testing.assert_allclose(bare.s, (np.arange(2, 101) - 1.5) / 99)
    np.testing.assert_array_equal(bare.I, ref.I)


def test_circular_torus_jacobian_includes_the_toroidal_current():
    """With ``current=True`` the Boozer Jacobian ``(G + iota I) / B^2`` was built from ``G`` alone."""
    s = (jnp.arange(24) + 0.5) / 24
    for kw in (dict(current=True), dict(pressure=[2e4, -2e4])):
        geo = alfvex.circular_torus(s=s, major_radius=10.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1, **kw)
        assert float(jnp.max(geo.I)) > 0
        D = geo.G + geo.iota * geo.I
        np.testing.assert_allclose(geo.gmnc[:, :2], jnp.stack([D / 9.0, 2 * D * 0.1 * jnp.sqrt(s) / 9.0], 1), rtol=1e-14)


def test_circular_torus_is_traceable_and_frequency_scales_with_B0():
    sum_f = lambda b: alfvex.continuum(alfvex.circular_torus(B0=b), [[1.0, 1.0]], 3.4e-8).sum()  # noqa: E731
    assert jax.grad(sum_f)(3.0) == pytest.approx(sum_f(3.0) / 3.0, rel=1e-10)  # f ~ G/R = B0
    two = lambda b: alfvex.continuum(alfvex.circular_torus(B0=b), [[1.0, 1.0], [2.0, 1.0]], 3.4e-8).sum()  # noqa: E731
    assert jax.jit(two)(3.0) == pytest.approx(two(3.0))  # H = 1 under jit hits an XLA:CPU FFT layout bug in jax 0.11


def test_a_zero_branch_leaves_the_continuum_derivatives_finite():
    # mode_family(0, 3) holds (0, 0): k_par = 0, omega^2 = 0 up to round-off on every surface
    s = (jnp.arange(8) + 0.5) / 8
    f = lambda e: alfvex.continuum(alfvex.circular_torus(s=s, iota=0.4, epsilon_B=e), alfvex.mode_family(0, 3), 3.4e-8, 32, 4)  # noqa: E731
    v = f(0.1)
    assert jnp.min(v) == 0.0
    jac = jax.jacrev(f)(0.1)
    assert jnp.all(jnp.isfinite(jac))
    assert jnp.all(jac[v == 0.0] == 0.0)
    h = 1e-5
    fd = (f(0.1 + h) - f(0.1 - h)) / (2 * h)
    live = v > 1e3
    assert live.sum() >= 5 * len(s)
    np.testing.assert_allclose(jac[live], fd[live], rtol=1e-7, atol=1e-7 * jnp.max(jnp.abs(fd)))
    assert jnp.isfinite(jax.grad(lambda e: alfvex.gap_closure(f(e)))(0.1))


def test_inputs_are_validated_on_the_host():
    geo, h, rho = alfvex.circular_torus(), alfvex.mode_family(1, 8), 3.4e-8
    with pytest.raises(ValueError, match="aliases"):
        alfvex.continuum(geo, h, rho, 8, 4)  # dm = 8 wraps onto dm = 0
    assert np.isfinite(alfvex.continuum(alfvex.circular_torus(epsilon_B=0.1), h, rho, 17, 4)).all()
    with pytest.raises(ValueError, match="aliases"):
        alfvex.continuum(geo, [[1.0, 0.0], [1.0, 2.0]], rho, 32, 4, parity="single")  # by default n = 0 and 2 are separate blocks
    for solve in (global_matrices, lambda *a, **k: alfvex.eigenmodes(*a, target_hz=1e5, count=2, **k)):
        with pytest.raises(ValueError, match="aliases"):  # the global operator used to accept it
            solve(geo, h, rho, ntheta=8, nzeta=4)
    with pytest.raises(ValueError, match="density"):
        alfvex.continuum(geo, h, 0.0, 32, 4)
    with pytest.raises(ValueError, match="increasing"):
        alfvex.surface_grid(replace(geo, s=geo.s[::-1]))
    with pytest.raises(ValueError, match="G \\+ iota I"):
        alfvex.continuum(replace(geo, G=0 * geo.G), h, rho, 32, 4)
    with pytest.raises(ValueError, match="positive"):
        alfvex.surface_grid(replace(geo, bmnc=geo.bmnc.at[:, 0].set(-1.0)))


@pytest.mark.parametrize("solver", [alfvex.continuum, alfvex.continuum_matrices, global_matrices])
@pytest.mark.parametrize(
    ("harmonics", "density", "iota", "match"),
    [
        ([[3.0, 2.0], [3.0, 2.0], [4.0, 2.0]], 3.4e-8, 0.4, "distinct"),
        ([[1.5, 1.0]], 3.4e-8, 0.4, "integers"),
        (np.zeros((0, 2)), 3.4e-8, 0.4, "non-empty"),
        ([[1.0, 1.0]], np.inf, 0.4, "finite"),
        ([[1.0, 1.0]], np.ones(3), 0.4, "one value per surface"),
        ([[1.0, 1.0]], 3.4e-8, np.nan, "iota"),
    ],
)
def test_bad_inputs_are_rejected(solver, harmonics, density, iota, match):
    geo = alfvex.circular_torus(s=(jnp.arange(8) + 0.5) / 8, iota=iota)
    with pytest.raises(ValueError, match=match):
        solver(geo, jnp.asarray(harmonics), density)


def test_global_matrices_validate_density_and_surfaces():
    geo, h = alfvex.circular_torus(s=(jnp.arange(8) + 0.5) / 8), alfvex.mode_family(1, 3)
    with pytest.raises(ValueError, match="density"):
        global_matrices(geo, h, 0.0, 16, 4)
    for s in (geo.s.at[0].set(0.0), geo.s.at[-1].set(1.0)):
        with pytest.raises(ValueError, match="strictly inside"):
            global_matrices(replace(geo, s=s), h, 3.4e-8, 16, 4)
    with pytest.raises(ValueError, match="distinct"):
        global_matrices(geo, jnp.concatenate([h, h[:1]]), 3.4e-8, 16, 4)
    assert jnp.all(jnp.isfinite(dense(global_matrices(geo, h, 3.4e-8, 16, 4)[0])))


def test_mass_density_is_in_atomic_mass_units():
    assert float(alfvex.mass_density(1e19, 2.01410178)) == pytest.approx(1e19 * 2.01410178 * 1.66053906660e-27, rel=1e-12)


def test_float32_is_refused():
    """With jax_enable_x64 turned off after import, the continuum failed with a TypeError and a targeted solve ran in float32
    to an unconverged status (residual 1.5e-8 against tol 1e-10)."""
    geo, h = alfvex.circular_torus(), alfvex.mode_family(1, 3)
    jax.config.update("jax_enable_x64", False)
    try:
        for solve in (alfvex.continuum, lambda *a: alfvex.eigenmodes(*a, target_hz=1e5, count=2)):
            with pytest.raises(ValueError, match="float64"):
                solve(geo, h, 3.4e-8)
    finally:
        jax.config.update("jax_enable_x64", True)


def test_generalized_eigh_matches_explicit_inverse_and_residual():
    rng = np.random.default_rng(1)
    a, b = (rng.normal(size=(3, 9, 9)) + 1j * rng.normal(size=(3, 9, 9)) for _ in range(2))
    K, M = a + a.conj().swapaxes(-1, -2), b @ b.conj().swapaxes(-1, -2) + 9 * np.eye(9)
    lam, x = generalized_eigh(jnp.asarray(K), jnp.asarray(M))
    Linv = np.linalg.inv(np.linalg.cholesky(M))
    ref = np.linalg.eigvalsh(Linv @ K @ Linv.conj().swapaxes(-1, -2))
    np.testing.assert_allclose(lam, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(K @ x, M @ x * lam[:, None, :], atol=1e-11)
    np.testing.assert_allclose(x.conj().swapaxes(-1, -2) @ M @ x, np.broadcast_to(np.eye(9), (3, 9, 9)), atol=1e-12)


@pytest.fixture
def asymmetric_torus():
    """Elongated, shifted torus with every stellarator-asymmetric harmonic switched on (small, positive Jacobian)."""
    g = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.05)
    z = lambda c: 0.01 * jnp.outer(jnp.linspace(0.5, 1.0, 9), jnp.array(c))  # noqa: E731
    return replace(g, rmns=z([0.0, 1.0, 0.5]), zmnc=z([0.0, 1.0, 0.5]), bmns=z([0.0, 1.0, 0.5]), gmns=z([0.0, 1.0, 0.5]) * g.G[0] / 2.7**2)


def test_asymmetric_geometry_is_hermitian_finite_and_differentiable(asymmetric_torus):
    geo, h = asymmetric_torus, jnp.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    grid = alfvex.surface_grid(geo, 16, 8)
    assert all(jnp.isfinite(x).all() for x in jax.tree_util.tree_leaves(grid))
    K, M = alfvex.continuum_matrices(geo, h, 3.4e-8, 16, 8)
    for A in (K, M):
        np.testing.assert_allclose(A, jnp.conj(jnp.swapaxes(A, -1, -2)), atol=1e-14 * float(jnp.abs(A).max()))
    assert jnp.abs(K.imag).max() > 1e-6 * jnp.abs(K.real).max()  # sine harmonics make the matrices complex
    loss = lambda g: (alfvex.continuum(g, h, 3.4e-8, 16, 8)[:, :3] ** 2).sum() / 1e12  # noqa: E731
    shifted = lambda name, direction, e: replace(geo, **{name: getattr(geo, name) + e * direction})  # noqa: E731
    grads = jax.grad(loss)(geo)
    for name in ("rmns", "zmnc", "bmns", "gmns"):
        direction = getattr(geo, name) / 0.01 * jnp.array([0.0, 1.0, 0.5])
        fd = (loss(shifted(name, direction, 1e-4)) - loss(shifted(name, direction, -1e-4))) / 2e-4
        assert abs(fd) > 1e-8, name
        assert float(jnp.sum(getattr(grads, name) * direction)) == pytest.approx(float(fd), rel=1e-5), name


def test_symmetric_geometry_is_solved_in_real_arithmetic(asymmetric_torus):
    """A stellarator-symmetric geometry, on the host or traced, gives real matrices equal to the complex assembly."""
    from alfvex.continuum import _continuum_matrices
    from alfvex.eigen import _global_matrices

    geo, h, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.05), alfvex.mode_family(1, 3), 3.4e-8
    assert symmetric(geo) and not symmetric(asymmetric_torus)
    grid = alfvex.surface_grid(geo, 16, 8)
    cases = (
        (lambda g: alfvex.continuum_matrices(g, h, rho, 16, 8), _continuum_matrices(geo, grid, h, rho, None, 5 / 3, 1)),
        (lambda g: global_matrices(g, h, rho, 16, 8), _global_matrices(geo, grid, h, rho, False, 1)),
    )
    for f, complex_path in cases:
        assert all(a.dtype == jnp.complex128 for a in jax.tree_util.tree_leaves(complex_path))
        for got in (f(geo), jax.jit(f)(geo)):
            assert all(a.dtype == jnp.float64 for a in jax.tree_util.tree_leaves(got))
            for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(complex_path), strict=True):
                np.testing.assert_allclose(a, b, atol=1e-15 * float(jnp.abs(b).max()))
    modes = lambda g, **t: alfvex.eigenmodes(g, h, rho, ntheta=16, nzeta=8, **t).omega2  # noqa: E731
    for target in ({}, {"target_hz": 2e5, "count": 4}):
        np.testing.assert_allclose(modes(geo, **target), jax.jit(lambda g, t=target: modes(g, **t))(geo), rtol=1e-11)


def test_parity_sectors_on_a_traced_geometry(asymmetric_torus):
    """Symmetry is a static fact of the geometry, so a traced symmetric geometry keeps its sectors and an asymmetric one is refused."""
    geo, h, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.05), alfvex.mode_family(1, 3), 3.4e-8
    assert alfvex.continuum(geo, h, rho, 16, 8, parity=1).shape == (9, 4)
    for f in (lambda g: alfvex.continuum(g, h, rho, 16, 8, parity=1), lambda g: global_matrices(g, h, rho, 16, 8, parity=-1)):
        for a, b in zip(jax.tree_util.tree_leaves(f(geo)), jax.tree_util.tree_leaves(jax.jit(f)(geo)), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15 * float(jnp.abs(a).max()))
        with pytest.raises(ValueError, match="stellarator-symmetric"):
            jax.jit(f)(asymmetric_torus)


def test_traced_geometry_keeps_the_symmetry_facts_of_its_constructor():
    """The facts that choose the real path, the coupled families and the one-period average are static fields set by each
    constructor, so eager and compiled calls agree; ``dataclasses.replace`` under ``jax.jit`` cannot inherit facts its new
    arrays may break. The ``nfp = 1`` field with an ``n = 1`` harmonic of ``R`` and ``Z`` is three-dimensional: ``n = 0``
    and ``n = 1`` couple, so the default basis is one self-conjugate family: 6 cosine and 6 sine branches per surface."""
    from alfvex.geometry import field_period

    s, h, rho = jnp.linspace(0.1, 0.9, 9), alfvex.mode_family((0, 1), 3, 1), 3.4e-8
    torus = alfvex.circular_torus(s=s, iota=0.4, epsilon_B=0.1)
    helical = replace(torus, xn=torus.xn.at[2].set(1.0))
    facts = lambda g: (g.axisymmetric, g.stellsym, g.nfp_periodic)  # noqa: E731
    assert facts(torus) == (True, True, True) and facts(helical) == (False, True, True)
    assert facts(replace(helical, nfp=2)) == (False, True, False) and not replace(torus, bmns=torus.bmnc).stellsym
    eager, compiled = alfvex.continuum(helical, h, rho, 16, 8), jax.jit(lambda g: alfvex.continuum(g, h, rho, 16, 8))(helical)
    assert eager.shape == compiled.shape == (9, 12)
    np.testing.assert_allclose(compiled, eager, rtol=1e-12)
    modes = lambda g: alfvex.eigenmodes(g, h, rho, ntheta=16, nzeta=8).omega2  # noqa: E731
    np.testing.assert_allclose(jax.jit(modes)(helical), modes(helical), rtol=1e-10)
    added = lambda g, **p: alfvex.continuum(replace(g, bmns=g.bmns.at[:, 1].add(5e-3)), h, rho, 16, 8, **p)  # noqa: E731
    assert added(torus).shape == (9, 9)  # eager: n = 0 on both signs (6) and n = 1 alone (3)
    with pytest.raises(ValueError, match="axisymmetry"):  # traced replace: unknown axisymmetry would decide the blocks
        jax.jit(added)(torus)
    single = lambda g: added(g, parity="single")  # noqa: E731
    np.testing.assert_allclose(jax.jit(single)(torus), single(torus), rtol=1e-12)  # no stale stellsym under jit
    zeta_points = lambda f, g: jax.jit(lambda g: alfvex.surface_grid(f(g), 16, 8, field_period(f(g), 8)).B)(g).shape[-1]  # noqa: E731
    two = lambda g: replace(g, nfp=2)  # noqa: E731
    assert zeta_points(lambda g: g, two(torus)) == 4 and zeta_points(two, torus) == zeta_points(two, helical) == 8  # unknown: full turn
    for f in (lambda g: field_period(two(g), 8), lambda g: zeta_points(lambda x: x, two(g))):
        with pytest.raises(ValueError, match="multiple of nfp"):
            f(helical)


def test_constructors_state_the_facts_under_jit():
    """Inside ``jax.jit`` every array of a constructor is traced; the facts come from its host inputs or are stated, so they
    equal the eager ones, and the design path (``from_booz_xform``) can solve a parity sector."""
    from alfvex.geometry import Geometry, field_period, from_booz_xform

    s, h, rho = jnp.linspace(0.1, 0.9, 9), alfvex.mode_family((0, 1), 3, 1), 3.4e-8
    facts = lambda g: (g.axisymmetric, g.stellsym, g.nfp_periodic)  # noqa: E731
    torus = lambda e, nfp=1: alfvex.circular_torus(s=s, iota=0.4, epsilon_B=e, nfp=nfp)  # noqa: E731
    raw = {k: np.asarray(getattr(torus(0.1), k)) for k in ("s", "xm", "xn", "bmnc", "rmnc", "zmns", "gmnc", "iota", "G", "I")}
    out = {"ixm_b": raw["xm"], "ixn_b": raw["xn"], "iota_b": raw["iota"], "bvco_b": raw["G"], "buco_b": raw["I"]}
    out.update({f"{k}_b": raw[k] for k in ("bmnc", "rmnc", "zmns", "gmnc")})
    builders = (  # host inputs inside jit, as in the design path where vmex gives NumPy mode lists
        lambda: torus(jnp.asarray(0.1)),
        lambda: Geometry.from_arrays(1, **raw),
        lambda: from_booz_xform(out, s, 1),
        lambda: from_booz_xform({**out, "bmns_b": jnp.zeros_like(out["bmnc_b"])}, s, 1, stellsym=True, axisymmetric=True),
    )
    for build in builders:
        assert facts(jax.jit(build)()) == facts(build()) == (True, True, True)
    groups = lambda e: tuple(map(tuple, alfvex.mode_families(torus(e), h)))  # noqa: E731
    assert groups(0.1) == ((0, 1, 2), (3, 4, 5))  # axisymmetric: one family per n
    assert jax.jit(lambda e: jnp.asarray([len(g) for g in groups(e)]))(0.1).tolist() == [3, 3]
    period = jax.jit(lambda e: alfvex.surface_grid(torus(e, 2), 16, 8, field_period(torus(e, 2), 8)).B)(0.1)
    assert period.shape[-1] == 4  # nfp_periodic stated by circular_torus
    sector = lambda e: alfvex.continuum(torus(e), h, rho, 16, 8, parity=1)[:, 0].sum()  # noqa: E731
    fd = (sector(0.1 + 1e-5) - sector(0.1 - 1e-5)) / 2e-5
    for grad in (jax.grad(sector), jax.jit(jax.grad(sector))):
        assert float(grad(0.1)) == pytest.approx(float(fd), rel=1e-6)
    np.testing.assert_allclose(jax.vmap(sector)(jnp.array([0.05, 0.1])), [sector(0.05), sector(0.1)], rtol=1e-12)
    design = lambda o: alfvex.continuum(from_booz_xform(o, s, 1), h, rho, 16, 8, parity=1)  # noqa: E731
    np.testing.assert_allclose(jax.jit(design)(out), design(out), rtol=1e-12)


def test_a_stated_fact_must_agree_with_concrete_arrays():
    """A fact stated to a constructor is trusted only where the arrays are traced; on the host it must equal the computed one,
    otherwise a compiled call would solve a different problem from the eager one (a sine harmonic of |B| on the real path)."""
    g = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 3), iota=0.4, epsilon_B=0.1)
    arrays = {k: getattr(g, k) for k in ("s", "xm", "xn", "bmnc", "rmnc", "zmns", "gmnc", "iota", "G", "I")}
    assert alfvex.Geometry.from_arrays(1, **arrays, stellsym=True).stellsym
    with pytest.raises(ValueError, match="stellsym=True contradicts"):
        alfvex.Geometry.from_arrays(1, **arrays, bmns=0.01 * g.bmnc, stellsym=True)
    with pytest.raises(ValueError, match="axisymmetric=False contradicts"):
        alfvex.Geometry.from_arrays(1, **arrays, axisymmetric=False)


def test_symmetry_facts_use_one_tolerance_and_a_wrong_traced_fact_gives_nan():
    """One rule for every symmetry fact: asymmetric harmonics below 1e-9 of the largest symmetric harmonic of the same table
    count as zero. Treating such a field as symmetric errs by about 1.3e3 eps^2 (decision memo study_fax_design, part 2),
    so rounding at 1e-12 is symmetric on the host, for a stated fact and under ``jax.jit``; at 1e-6 the host fact is False,
    a stated True is refused on the host and gives NaN under trace instead of a silent error."""
    g = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 3), iota=0.4, epsilon_B=0.1)
    arrays = {k: getattr(g, k) for k in ("s", "xm", "xn", "bmnc", "rmnc", "zmns", "gmnc", "iota", "G", "I")}
    h, rho = alfvex.mode_family(1, 3), 1e-7
    build = lambda e, **facts: alfvex.Geometry.from_arrays(1, **arrays, bmns=e * g.bmnc, **facts)  # noqa: E731
    assert build(1e-12).stellsym and build(1e-12, stellsym=True).stellsym
    assert not build(1e-6).stellsym
    with pytest.raises(ValueError, match="stellsym=True contradicts"):
        build(1e-6, stellsym=True)
    sector = lambda e: alfvex.continuum(build(e, stellsym=True, axisymmetric=True), h, rho, 16, 8, parity=1)  # noqa: E731
    np.testing.assert_allclose(jax.jit(sector)(1e-12), alfvex.continuum(build(1e-12), h, rho, 16, 8, parity=1), rtol=1e-10)
    assert np.isnan(np.asarray(jax.jit(sector)(1e-6))).all()
    assert np.isnan(np.asarray(jax.jit(jax.grad(lambda e: sector(e).sum()))(1e-6)))
    pad = lambda a, col: jnp.concatenate([a, col[:, None]], 1)  # noqa: E731 - one more harmonic, (m, n) = (1, 1)
    tilted = lambda e: alfvex.Geometry.from_arrays(  # noqa: E731 - |B| of the (1, 1) harmonic e bmnc_0: not axisymmetric
        1,
        **{
            **{k: v for k, v in arrays.items() if k not in ("xm", "xn", "bmnc")},
            **{k: pad(arrays[k], 0 * g.s) for k in ("rmnc", "zmns", "gmnc")},
        },
        xm=jnp.append(g.xm, 1.0),
        xn=jnp.append(g.xn, 1.0),
        bmnc=pad(g.bmnc, e * g.bmnc[:, 0]),
        axisymmetric=True,
    )
    axi = lambda e: alfvex.continuum(tilted(e), h, rho, 16, 8, parity=1)  # noqa: E731
    assert np.isfinite(np.asarray(jax.jit(axi)(1e-12))).all() and np.isnan(np.asarray(jax.jit(axi)(1e-6))).all()


def test_one_period_average_is_refused_when_a_toroidal_number_is_not_a_multiple_of_nfp():
    """``nfp = 2`` with an ``n = 1`` harmonic of ``R`` and ``Z``: the field has no half-turn period, so the averages over one
    period drop the ``dn = 1`` couplings. The host refuses the inconsistent geometry; a traced ``xn`` cannot be checked and
    gets the full turn."""
    from alfvex.continuum import _continuum_matrices
    from alfvex.eigen import _global_matrices
    from alfvex.geometry import field_period, surface_grid

    geo = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.1, nfp=2)
    helical, h, rho = replace(geo, xn=geo.xn.at[2].set(1.0)), alfvex.mode_family((0, 1), 3, 1), 3.4e-8
    assert field_period(geo, 8) == 2 and field_period(geo, 7) == 1
    full, half = surface_grid(helical, 16, 8), surface_grid(helical, 16, 8, 2)
    ref = _continuum_matrices(helical, full, h, rho, None, 5 / 3, 1)
    wrong = _continuum_matrices(helical, half, h, rho, None, 5 / 3, 2)
    assert jnp.abs(wrong[0] - ref[0]).max() > 1e-3 * jnp.abs(ref[0]).max()  # the half-turn average is wrong here
    cases = (
        (lambda g: alfvex.continuum_matrices(g, h, rho, 16, 8), ref),
        (lambda g: global_matrices(g, h, rho, 16, 8), _global_matrices(helical, full, h, rho, False, 1)),
    )
    for f, want in cases:
        for run in (f, jax.jit(f)):  # the static nfp_periodic refuses the traced call too
            with pytest.raises(ValueError, match="multiple of nfp"):
                run(helical)
        traced_xn = lambda x, f=f: f(replace(helical, xn=x))  # noqa: E731 - a traced xn cannot be checked: full turn
        for a, b in zip(jax.tree_util.tree_leaves(jax.jit(traced_xn)(helical.xn)), jax.tree_util.tree_leaves(want), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12 * float(jnp.abs(b).max()))
    for nzeta in (8, 7):
        with pytest.raises(ValueError, match="multiple of nfp"):
            field_period(helical, nzeta)


def test_default_basis_is_both_signs_split_into_independent_blocks(asymmetric_torus):
    """n = 0 in a tokamak couples (m, 0) to (-m', 0): the default is the cos and sin sectors (symmetric geometry) or one
    complex pencil on both signs (asymmetric or traced), the spectrum of the two-sign list either way; n != 0 is unchanged."""
    sym = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.1)
    h, both, rho = alfvex.mode_family(0, 4, 1), np.concatenate([alfvex.mode_family(0, 4, 1), -alfvex.mode_family(0, 4, 1)]), 3.4e-8
    assert [(b.parity, len(b.rows)) for b in spectral_blocks(sym, h)] == [(1, 4), (-1, 4)]
    assert [(b.parity, len(b.rows)) for b in spectral_blocks(asymmetric_torus, h)] == [(None, 8)]
    assert [b.parity for b in spectral_blocks(sym, alfvex.mode_family(1, 4))] == [None]  # n != 0 alone: the single-sign list
    pair = spectral_blocks(sym, alfvex.mode_family((1, -1), 3))  # n = 1 with n = -1: one pencil, (0, -1) is (0, 1) conjugated
    assert [(b.parity, len(b.rows), int((b.sign < 0).sum())) for b in pair] == [(None, 7, 3)]
    for geo in (sym, asymmetric_torus):
        two = alfvex.continuum(geo, both, rho, parity="single")
        np.testing.assert_allclose(alfvex.continuum(geo, h, rho), two, rtol=1e-10)
        np.testing.assert_allclose(jax.jit(lambda g: alfvex.continuum(g, h, rho))(geo), two, rtol=1e-10)  # traced: one pencil
        assert np.abs(alfvex.continuum(geo, h, rho, parity="single")[:, :4] - two[:, ::2]).max() > 1e-3 * two.max()
        ref = alfvex.eigenmodes(geo, both, rho, parity="single")
        full = alfvex.eigenmodes(geo, h, rho)
        np.testing.assert_allclose(full.omega2, ref.omega2, rtol=1e-10)
        mid = float(np.median(ref.frequencies_hz))
        near = alfvex.eigenmodes(geo, h, rho, target_hz=mid, count=6)
        np.testing.assert_allclose(near.omega2, np.sort(ref.omega2[np.argsort(np.abs(ref.omega2 - (2 * np.pi * mid) ** 2))[:6]]), rtol=1e-9)
        assert near.status.converged and full.structures.shape == (len(ref.omega2), 9, 4)
        F, G = (dense(A) for A in global_matrices(geo, both, rho))  # every mode, mapped to the listed harmonics,
        y = np.concatenate([full.structures, np.conj(full.structures)], -1).reshape(len(full.omega2), -1)  # is an eigenvector
        r = np.linalg.norm(y @ F.T - full.omega2[:, None] * (y @ G.T), axis=1) / np.linalg.norm(y @ F.T, axis=1)
        assert r.max() < 1e-8
    f = lambda r, g=sym: alfvex.frequency_hz(g, h, r, 2, 3)  # noqa: E731
    np.testing.assert_allclose(jax.grad(f)(rho), -f(rho) / (2 * rho), rtol=1e-8)
    loss = lambda e: alfvex.frequency_hz(alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=e), h, rho, 2, 3)  # noqa: E731
    assert jax.grad(loss)(0.1) == pytest.approx((loss(0.1 + 1e-5) - loss(0.1 - 1e-5)) / 2e-5, rel=1e-5)


def test_unknown_axisymmetry_refuses_a_toroidal_family_under_jit():
    """With nfp = 1 axisymmetry decides whether (m, n) couples to (-m', -n) through (m + m', 2 n): eagerly a tokamak n = 1 list
    is one block of 4 branches, a three-dimensional field would give 8. A geometry rebuilt inside ``jax.jit`` does not know
    which, so the default basis is refused (as for several |n|); an n = 0 list does not depend on it and is solved."""
    geo, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.1), 3.4e-8
    for h, ok in ((alfvex.mode_family(1, 3), False), (alfvex.mode_family(0, 3, 1), True)):
        f = lambda b, h=h: alfvex.continuum(replace(geo, bmnc=b), h, rho, 16, 8)  # noqa: E731
        if ok:
            np.testing.assert_allclose(jax.jit(f)(geo.bmnc), f(geo.bmnc), rtol=1e-12)
        else:
            assert f(geo.bmnc).shape == (9, 4)
            with pytest.raises(ValueError, match="axisymmetry"):
                jax.jit(f)(geo.bmnc)


def test_count_above_the_basis_size_raises():
    """A targeted solve asks for at most as many modes as the basis has unknowns (surfaces x harmonics, summed over the
    blocks), as for one pencil: 9 x 4 in each sector of the n = 0 family, 9 x 4 for the single n = 1 family."""
    geo, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=0.1), 3.4e-8
    for h, size in ((alfvex.mode_family(0, 4, 1), 72), (alfvex.mode_family(1, 3), 36)):
        with pytest.raises(ValueError, match="count"):
            alfvex.eigenmodes(geo, h, rho, target_hz=2e5, count=size + 1)


def stellarator(nfp, epsilon_B=0.1, sine=0.0):
    """Circular torus whose ``m = 2`` harmonic of ``|B|``, ``R`` and ``Z`` turns into ``(2, nfp)``: a stellarator-symmetric
    three-dimensional field, or an asymmetric one with a ``sin(theta)`` harmonic of ``|B|`` of amplitude ``sine`` (T)."""
    g = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.4, epsilon_B=epsilon_B, nfp=nfp)
    return replace(g, xn=g.xn.at[2].set(nfp), bmnc=g.bmnc.at[:, 2].set(-0.2 * g.s), bmns=g.bmns.at[:, 1].set(sine))


def test_sectors_give_the_full_basis_and_an_asymmetric_field_takes_the_complex_path():
    """N = 1 at nfp = 2 is self-conjugate: on a symmetric field the cosine and sine sectors together are the spectrum of the
    two-sign list (theory, section 2) to 1e-10. A sine harmonic of |B| (1e-2 T) breaks the symmetry: the default is then one
    complex pencil on both signs, again the two-sign spectrum, and it differs from the sector solve of the symmetric field."""
    h, rho = alfvex.mode_family((1, 3), 3), 3.4e-8
    both, sym, asym = np.concatenate([h, -h]), stellarator(2), stellarator(2, sine=1e-2)
    full = alfvex.continuum(sym, both, rho, 16, 16, parity="single")
    sectors = np.sort(np.concatenate([alfvex.continuum(sym, h, rho, 16, 16, parity=p) for p in (1, -1)], 1), 1)
    np.testing.assert_allclose(sectors, full, rtol=1e-10)
    np.testing.assert_allclose(alfvex.continuum(sym, h, rho, 16, 16), full, rtol=1e-10)
    assert [(b.parity, len(b.rows)) for b in spectral_blocks(asym, h)] == [(None, 16)]
    complex_path = alfvex.continuum(asym, h, rho, 16, 16)
    np.testing.assert_allclose(complex_path, alfvex.continuum(asym, both, rho, 16, 16, parity="single"), rtol=1e-10)
    assert np.abs(complex_path / full - 1).max() > 1e-5
    with pytest.raises(ValueError, match="stellarator-symmetric"):
        alfvex.continuum(asym, h, rho, 16, 16, parity=1)


def test_completion_leaves_a_family_that_is_not_self_conjugate_unchanged():
    """N = 1 at nfp = 5 has 2 N != 0 (mod 5): (m, n) never couples to (-m', -n'), so the default basis is the list as given
    and the two-sign list only doubles every branch (theory, section 2), to 1e-12. The 40-point grid is one period of
    8 points; a 32-point full turn aliases the products with the (2, 5) harmonic at 2e-7."""
    h, rho = alfvex.mode_family((1, 6, -4), 3), 3.4e-8
    geo = stellarator(5)
    single = alfvex.continuum(geo, h, rho, 16, 40, parity="single")
    np.testing.assert_allclose(alfvex.continuum(geo, h, rho, 16, 40), single, rtol=1e-12)
    doubled = alfvex.continuum(geo, np.concatenate([h, -h]), rho, 16, 40, parity="single")
    for copy in (doubled[:, ::2], doubled[:, 1::2]):
        np.testing.assert_allclose(copy, single, rtol=1e-12)


@pytest.mark.parametrize("sine, parity", [(0.0, 1), (0.0, -1), (0.0, None), (1e-3, None)])
def test_dense_and_targeted_values_and_reverse_derivatives_agree(sine, parity):
    """The real path in each sector, both sectors merged, and the complex two-sign pencil of an asymmetric field: the
    targeted solve of the most isolated interior eigenvalue equals the dense one, and so does its reverse-mode derivative in
    epsilon_B (both exact first derivatives of one simple eigenvalue)."""
    h, rho, grid = alfvex.mode_family((1, 3), 3), 3.4e-8, dict(ntheta=16, nzeta=16, parity=parity)
    w2 = np.asarray(alfvex.eigenmodes(stellarator(2, sine=sine), h, rho, **grid).omega2)
    k = 1 + int(np.argmax(np.minimum(np.diff(w2)[:-1], np.diff(w2)[1:])[: len(w2) // 2]))
    target = float(np.sqrt(w2[k] + 0.1 * (w2[k + 1] - w2[k])) / (2 * np.pi))  # off the eigenvalue: the shift stays regular
    dense_f = lambda e: alfvex.frequency_hz(stellarator(2, e, sine), h, rho, k, k + 1, **grid)  # noqa: E731
    near_f = lambda e: alfvex.frequency_hz(stellarator(2, e, sine), h, rho, 0, 1, target_hz=target, count=1, **grid)  # noqa: E731
    assert near_f(0.1) == pytest.approx(dense_f(0.1), rel=1e-10)
    assert jax.grad(near_f)(0.1) == pytest.approx(jax.grad(dense_f)(0.1), rel=1e-7)


def test_default_angle_grid_is_the_smallest_unaliased_one():
    """``<f exp(i dm theta)>`` on N points aliases dm with dm - N, so the grid needs N > 2 max|dm| (theory, section 2). The
    default is the smallest even such grid, at least 32: m = 1..20 on both signs spans 40, so 82 x 32; the same explicit
    grid gives the same branches, and the 1.2.0 default of 32 is refused."""
    geo, h, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 5), iota=0.4, epsilon_B=0.1), alfvex.mode_family(0, 20, 1), 3.4e-8
    np.testing.assert_allclose(alfvex.continuum(geo, h, rho), alfvex.continuum(geo, h, rho, 82, 32), rtol=1e-12)
    for f in (lambda g: alfvex.continuum(g, h, rho, 32), jax.jit(lambda g: alfvex.continuum(g, h, rho, 32))):
        with pytest.raises(ValueError, match="ntheta=32 aliases"):  # also under jax.jit
            f(geo)
    modes = alfvex.eigenmodes(geo, h, rho)
    np.testing.assert_allclose(modes.omega2, alfvex.eigenmodes(geo, h, rho, ntheta=82, nzeta=32).omega2, rtol=1e-10)


def test_default_toroidal_grid_holds_whole_field_periods(monkeypatch):
    """The default ``nzeta`` is a multiple of ``nfp``, so the averages run over one field period (``field_period``): at
    ``nfp = 5`` the 32-point minimum becomes 40, 8 points per period, and the result is that of the explicit 40-point grid."""
    geo, h, rho = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 5), iota=0.4, epsilon_B=0.1, nfp=5), alfvex.mode_family(5, 4, 1), 3.4e-8
    module, seen = sys.modules["alfvex.continuum"], []
    sample = module.surface_grid
    monkeypatch.setattr(module, "surface_grid", lambda g, t, z, p=1: seen.append((t, z, p)) or sample(g, t, z, p))
    np.testing.assert_allclose(alfvex.continuum(geo, h, rho), alfvex.continuum(geo, h, rho, 32, 40), rtol=1e-12)
    assert seen[0] == (32, 40, 5)


def test_continuum_vanishes_at_the_rational_surface_and_families_match_a_full_torus_solve():
    """Spong et al. (2003): every row of the continuum stiffness carries ``m iota - n``, so at ``m iota = n`` (here (5, 2) at
    iota = 0.4) the spectrum has an exact zero on every surface, and none at iota = 0.41. The families ``n mod nfp`` do not
    couple: their blocks give the spectrum of one full-torus solve of every listed harmonic on both signs (33 toroidal
    points, not a multiple of nfp, so the whole turn), to 1e-12."""
    rho, h = 3.4e-8, alfvex.mode_family((0, 2), 6, 1)
    f = np.asarray(alfvex.continuum(stellarator(2), h, rho))
    off = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, 9), iota=0.41, epsilon_B=0.1, nfp=2)
    assert (f.min(1) < 1e-6 * f.max()).all() and (np.asarray(alfvex.continuum(off, h, rho)).min(1) > 1e-2 * f.max()).all()
    h = alfvex.mode_family((0, 1, 2, 3), 3, 1)
    full = alfvex.continuum(stellarator(2), np.unique(np.concatenate([h, -h]), axis=0), rho, 32, 33, parity="single")
    np.testing.assert_allclose(alfvex.continuum(stellarator(2), h, rho, 32, 32), full, rtol=1e-12)


def test_booz_xform_output_dictionary_matches_the_file_reader():
    """The traceable converter reads ``gmn_b`` when ``gmnc_b`` is absent and prefers ``gmnc_b`` when both are given."""
    from netCDF4 import Dataset

    ref = alfvex.read_boozmn(DATA / "boozmn_ctok.nc")
    with Dataset(DATA / "boozmn_ctok.nc") as ds:
        jlist = np.asarray(ds["jlist"][:], dtype=int) - 1
        out = {k: np.asarray(ds[k][:]) for k in ("bmnc_b", "rmnc_b", "zmns_b", "gmn_b", "ixm_b", "ixn_b")}
        out.update({k: np.asarray(ds[k][:])[jlist] for k in ("iota_b", "bvco_b", "buco_b")})
    geo = alfvex.geometry.from_booz_xform(out, ref.s, ref.nfp)
    for name in ("s", "iota", "G", "I", "xm", "xn", "bmnc", "rmnc", "zmns", "gmnc"):
        np.testing.assert_array_equal(getattr(geo, name), getattr(ref, name))
    assert float(jnp.abs(geo.gmnc).max()) > 0 and not jnp.any(geo.bmns) and geo.nfp == ref.nfp
    both = alfvex.geometry.from_booz_xform({**out, "gmnc_b": 2 * out["gmn_b"]}, ref.s, ref.nfp)
    np.testing.assert_array_equal(both.gmnc, 2 * ref.gmnc)


# Sound-coupled continuum: pure sound branch, Winsor's GAM, the acoustic gap top (docs/theory.md section 2).
R0, B0, P, GAMMA = 5.5, 2.7, 1e3, 5.0 / 3.0
RHO = alfvex.mass_density(1e19, 2.0)
CS = float(jnp.sqrt(GAMMA * P / RHO))


def torus(eps, q):
    return alfvex.circular_torus(
        major_radius=R0, minor_radius=eps * R0 or 0.5, B0=B0, iota=1 / q, epsilon_B=eps, s=jnp.array([0.25, 0.5, 0.75])
    )


def test_sound_is_off_by_default_and_changes_nothing():
    geo, h = torus(0.05, 2.0), alfvex.mode_family(1, 3)
    np.testing.assert_array_equal(alfvex.continuum(geo, h, RHO), alfvex.continuum(geo, h, RHO, pressure=None))
    assert alfvex.continuum(geo, h, RHO, pressure=P).shape == (3, 2 * len(h))


@pytest.mark.parametrize("p", [P, 2e5])
def test_pure_sound_branch_is_the_slow_wave_without_curvature(p):
    """Cheng & Chance (1986) eq. 13b with K_s = 0: w^2 = k_par^2 c_s^2 B^2/(B^2 + mu0 gamma p), the tube speed."""
    q = 2.3  # no rational surface among the harmonics
    geo, h = torus(0.0, q), alfvex.mode_family((1, 2), 3, 1)
    f = alfvex.continuum(geo, h, RHO, pressure=p)
    cs2 = GAMMA * p / RHO
    tube = jnp.sqrt(cs2 / (1 + 4e-7 * jnp.pi * GAMMA * p / B0**2))
    sound = jnp.sort(tube * jnp.abs(h[:, 1] - h[:, 0] / q) / R0 / (2 * jnp.pi))
    exact = jnp.concatenate([jnp.broadcast_to(sound, (3, len(h))), alfvex.continuum(geo, h, RHO)], 1)  # the two halves decouple
    np.testing.assert_allclose(f, jnp.sort(exact, 1), rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("q", [1.7, 3.0])
def test_geodesic_acoustic_mode_matches_winsor(q):
    geo = torus(0.02, q)
    f = alfvex.continuum(geo, alfvex.mode_family(0, 4, -4), RHO, 48, 16, pressure=P) * 2 * jnp.pi
    gam = jnp.sqrt(2 * GAMMA * P / (RHO * R0**2) * (1 + 1 / (2 * q**2)))
    nearest = jnp.take_along_axis(f, jnp.argmin(jnp.abs(f - gam), 1)[:, None], 1)[:, 0]
    np.testing.assert_allclose(nearest, gam, rtol=1e-3)  # O(beta + eps^2): 3e-4 here
    acoustic = jnp.sort(f, 1)[:, 2] / (CS / (q * R0))  # lowest nonzero branch: m = 1 acoustic, the BAAE gap top c_s/(q R)
    np.testing.assert_allclose(acoustic, 1.0, rtol=1e-3)


def test_sound_inputs_are_validated_and_geodesic_curvature_vanishes_in_a_uniform_field():
    geo, h = torus(0.05, 2.0), alfvex.mode_family(1, 2)
    for bad, match in ((-1.0, "pressure"), (jnp.ones(2), "pressure")):
        with pytest.raises(ValueError, match=match):
            alfvex.continuum(geo, h, RHO, pressure=bad)
    with pytest.raises(ValueError, match="gamma"):
        alfvex.continuum(geo, h, RHO, pressure=P, gamma=0.0)
    K, M = alfvex.continuum_matrices(torus(0.0, 2.0), h, RHO, pressure=P)
    np.testing.assert_allclose(K[:, : len(h), len(h) :], 0.0, atol=1e-12 * float(jnp.abs(K).max()))
