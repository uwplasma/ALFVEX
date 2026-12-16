"""Mode classification, smooth objectives, rejection of unconverged selections and fixed-geometry derivatives (no vmex)."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import alfvex
from alfvex.objectives import Design, _reject, classify_modes

DATA = Path(__file__).parent / "data"
HARMONICS, RHO = alfvex.mode_family(6, 13, 9), alfvex.mass_density(2e19, 1.00727647)
OPTIONS = dict(ntheta=16, nzeta=4, target_hz=6.46e4, count=4, iters=100)


def konies(N=40):
    s = (jnp.arange(N) + 0.5) / N
    return alfvex.circular_torus(s=s, major_radius=10.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)


def design(**options):
    return Design("", (), (), HARMONICS, RHO, 24, {**OPTIONS, **options})


def asymmetric(N=9):
    """Torus with every stellarator-asymmetric harmonic on, and a tangent that moves all of them and ``iota``, ``B``."""
    g = alfvex.circular_torus(s=jnp.linspace(0.1, 0.9, N), iota=0.4, epsilon_B=0.05, major_radius=10.0, B0=3.0)
    z = lambda c: 0.01 * jnp.outer(jnp.linspace(0.5, 1.0, N), jnp.array(c))  # noqa: E731
    geo = replace(g, rmns=z([0.0, 1.0, 0.5]), zmnc=z([0.0, 1.0, 0.5]), bmns=z([0.0, 1.0, 0.5]), gmns=z([0.0, 1.0, 0.5]) * g.G[0] / 9.0)
    tangent = jax.tree_util.tree_map(jnp.zeros_like, geo)
    return geo, replace(
        tangent, rmns=geo.rmns, zmnc=-geo.zmnc, bmns=geo.bmns / 0.01 * 1e-3, gmns=geo.gmns, bmnc=1e-3 * geo.bmnc, iota=1e-2 * jnp.ones(N)
    )


def test_classification_separates_gap_modes_from_the_continuum_on_ctok():
    """The n = 2 CTOK TAE gap (232-396 kHz at s = 0.45) holds isolated modes; the modes that peak at s > 0.6 sit on a branch."""
    geo = alfvex.read_boozmn(DATA / "boozmn_ctok.nc")
    r = classify_modes(
        geo, alfvex.mode_family(2, 12), alfvex.mass_density(1e19, 2.0), nodes=48, count=12, target_hz=275e3, iters=1000, nzeta=4
    )
    gap, outer = r.isolated, r.peak_s > 0.6
    assert gap.any() and outer.sum() >= 4
    assert (
        np.all(r.margin[gap] > 0.1) and np.all(np.abs(r.peak_s[gap] - 0.45) < 0.03) and np.all(np.abs(r.frequency_hz[gap] - 273e3) < 15e3)
    )
    assert not r.isolated[outer].any() and r.margin[outer].max() < 0.03
    assert np.all(r.shift[gap] < 1e-2) and np.all(r.overlap[gap] > 0.9)


def test_uniform_field_modes_are_all_continuum_like():
    """The uniform-field spectrum fills the continuum: every mode peaks where its frequency meets a branch."""
    geo = alfvex.circular_torus(s=(jnp.arange(40) + 0.5) / 40, iota=0.3 + 0.3 * (jnp.arange(40) + 0.5) / 40)
    r = classify_modes(geo, jnp.array([[1.0, 1.0]]), alfvex.mass_density(1e19, 2.0), nodes=40, count=6, ntheta=8, nzeta=4)
    assert not r.isolated.any() and r.margin.max() < 0.01
    assert r.shift.max() < 0.01 and r.overlap.min() > 0.95  # refinement alone does not tell them apart at this resolution


def test_classification_takes_a_density_profile_and_the_parity_of_its_solve(monkeypatch):
    """A density profile on geo.s raised (it was passed to the node grids unchanged), and the continuum check ignored ``parity``,
    so a sector mode was measured against the branches of both sectors."""
    geo = alfvex.circular_torus(s=(jnp.arange(40) + 0.5) / 40, iota=0.3 + 0.3 * (jnp.arange(40) + 0.5) / 40)
    h, rho, opts = jnp.array([[1.0, 1.0]]), alfvex.mass_density(1e19, 2.0), dict(nodes=40, count=6, ntheta=8, nzeta=4)
    flat = classify_modes(geo, h, rho * jnp.ones(40), **opts)
    np.testing.assert_allclose(flat.frequency_hz, classify_modes(geo, h, rho, **opts).frequency_hz, rtol=1e-12)
    # a varying profile reaches both node grids: f ~ rho^(-1/2), so the frequencies lie between those of its extremes
    lo, hi = (classify_modes(geo, h, r, **opts).frequency_hz for r in (4 * rho, rho))
    f = classify_modes(geo, h, rho * (1 + 3 * geo.s), **opts).frequency_hz
    assert np.all((lo < f) & (f < hi))
    with pytest.raises(ValueError, match="density"):
        classify_modes(geo, h, rho * jnp.ones(39), **opts)
    seen = []
    real = alfvex.objectives.continuum
    monkeypatch.setattr(alfvex.objectives, "continuum", lambda *a, **k: seen.append(k.get("parity")) or real(*a, **k))
    classify_modes(geo, h, rho, parity="single", **opts)
    assert seen == ["single"]


def test_dense_frequencies_of_every_mode_are_not_rejected():
    """Without a target, ``mode_count`` equal to the number of modes read ``lam[mode_count]`` clamped to the last value: a zero
    gap, so every frequency came back NaN."""
    geo = konies()
    d = Design("", (), (), HARMONICS[:1], RHO, 4, dict(ntheta=16, nzeta=4))
    f, status = alfvex.geometry_frequencies(geo, d, 4)
    assert np.isfinite(f).all() and np.isinf(status.gap)
    np.testing.assert_allclose(f[:3], alfvex.geometry_frequencies(geo, d, 3)[0], rtol=1e-12)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="mode_count"):
            alfvex.geometry_frequencies(geo, d, bad)
    tangent = jax.tree_util.tree_map(lambda a: 1e-3 * a, geo)  # the tangents were NaN too
    assert np.isfinite(jax.jvp(lambda g: alfvex.geometry_frequencies(g, d, 4)[0], (geo,), (tangent,))[1]).all()
    with pytest.raises(ValueError, match="mode_count"):  # with a target, the modes solved are count
        alfvex.geometry_frequencies(geo, Design("", (), (), HARMONICS, RHO, 24, {**OPTIONS, "count": 2}), 3)


def test_selected_frequencies_carry_status_and_unconverged_solves_are_rejected():
    geo = konies()
    f, status = alfvex.geometry_frequencies(geo, design(), 3)
    modes = alfvex.eigenmodes(geo.interpolate(jnp.arange(1, 25) / 25), HARMONICS, RHO, **OPTIONS)
    np.testing.assert_allclose(f, modes.frequencies_hz[:3], rtol=1e-10)
    assert status.converged and status.gap > 0 and status.residual < 1e-10
    dense, dstatus = alfvex.geometry_frequencies(geo, design(target_hz=None), 3)  # lowest modes from the dense solve
    np.testing.assert_allclose(
        dense, alfvex.eigenmodes(geo.interpolate(jnp.arange(1, 25) / 25), HARMONICS, RHO, ntheta=16, nzeta=4).frequencies_hz[:3], rtol=1e-10
    )
    assert dstatus.converged and dstatus.gap > 0 and dstatus.iterations == 0
    f, status = alfvex.geometry_frequencies(geo, design(tol=1e-30), 3)
    assert not status.converged and jnp.isnan(f).all()
    tangent = jax.tree_util.tree_map(jnp.ones_like, geo.iota)
    assert jnp.isnan(
        jax.jvp(lambda i: alfvex.geometry_frequencies(replace(geo, iota=i), design(tol=1e-30), 1)[0], (geo.iota,), (tangent,))[1]
    ).all()
    ok = alfvex.eigen.Status(*(jnp.asarray(v) for v in (0.0, 0.0, 1, True, 1.0, False)))
    assert _reject(jnp.ones(2), ok, jnp.ones(2)).tolist() == [1.0, 1.0]
    assert jnp.isnan(_reject(jnp.ones(2), ok._replace(gap=jnp.asarray(1e-12)), jnp.ones(2))).all()  # a selection that splits a tied set
    ions = alfvex.FastIons(density=1e15 * (1 - jnp.arange(1, 25) / 25) ** 2, temperature_ev=150e3)
    rates = lambda tol: alfvex.geometry_growth_rates(geo, design(tol=tol), ions, 2, ntheta=16, nzeta=4)  # noqa: E731
    assert jnp.isfinite(rates(1e-10)).all() and jnp.isnan(rates(1e-30)).all()


def test_cluster_drive_risk_has_the_finite_difference_derivative_near_the_exceptional_point():
    """nfp = 2 torus with a (1, 2) harmonic of |B| (30% of the (1, 0) one): family n = 1 splits into cosine and sine sectors,
    the nearest pair 60.6 Hz apart. The fast-ion density scale c moves the coupling across half the splitting at
    c* = delta omega / (2 sqrt(dGamma^2 / 4 + |Gamma_ab|^2)) (every ingredient linear in c). With ``cluster=True`` the rates are
    the eigenvalues of the projected power matrix, linear in c, so ``jax.grad`` of ``drive_risk`` at 1.001 c* equals a central
    difference over [c*, 1.002 c*] to 1e-8 (measured 5e-13); the 2 x 2 rates miss it by 4.7% there (regression, this run)."""
    s = (jnp.arange(24) + 0.5) / 24
    g = alfvex.circular_torus(s=s, major_radius=10.0, B0=3.0, iota=1 / (1.45 + 0.1 * s), epsilon_B=0.1, nfp=2)
    pad = lambda a, col: jnp.concatenate([a, col[:, None]], 1)  # noqa: E731
    geo = alfvex.Geometry.from_arrays(
        2,
        s=s,
        iota=g.iota,
        G=g.G,
        I=g.I,
        xm=jnp.append(g.xm, 1.0),
        xn=jnp.append(g.xn, 2.0),
        bmnc=pad(g.bmnc, 0.3 * g.bmnc[:, 1]),
        **{k: pad(getattr(g, k), 0 * s) for k in ("rmnc", "zmns", "gmnc")},
    )
    d = Design("", (), (), alfvex.mode_family(1, 6, 0), RHO, 16, dict(ntheta=32, nzeta=8, target_hz=65e3, count=2))
    ions = lambda c: alfvex.FastIons(density=c * 1e17 * jnp.exp(-8 * jnp.arange(1, 17) / 17), temperature_ev=200e3)  # noqa: E731
    rates = lambda c, **k: alfvex.geometry_growth_rates(geo, d, ions(c), 2, nodes=16, ntheta=32, nzeta=8, **k)  # noqa: E731
    f, one = alfvex.geometry_frequencies(geo, d, 2)[0], rates(1.0, cluster=True)
    np.testing.assert_allclose(one.sum(), rates(1.0).sum(), rtol=1e-12)  # sets of the same pair: equal traces
    c = 2 * np.pi * abs(float(f[1] - f[0])) / float(one[0] - one[1])  # c*
    risk = lambda x: alfvex.drive_risk(rates(x, cluster=True), scale=1.0)  # noqa: E731
    fd = (risk(1.002 * c) - risk(c)) / (0.002 * c)
    assert float(jax.grad(risk)(1.001 * c)) == pytest.approx(float(fd), rel=1e-8)


def test_gap_closure_is_smooth_where_the_widest_gap_changes():
    """Two gaps of width 50 -/+ x kHz trade places at x = 0: the hard widest gap has a gradient jump, the softmax one none."""
    branch = lambda x: jnp.array([0.0, 1.0e4, 6.0e4 + x, 11.0e4])  # noqa: E731 - widths 1e4, 5e4 + x, 5e4 - x
    hard = lambda x: jnp.mean(jax.nn.softplus(-alfvex.gaps(branch(x))[1] / 1e4))  # noqa: E731
    soft = lambda x: alfvex.gap_closure(branch(x), 1e4)  # noqa: E731
    jump = lambda f: abs(jax.grad(f)(1e-3) - jax.grad(f)(-1e-3))  # noqa: E731
    assert jump(hard) > 0.1 * abs(jax.grad(hard)(2e4))
    assert jump(soft) < 1e-6 * abs(jax.grad(soft)(2e4)) + 1e-9
    for x in (-3e4, -1e3, 0.0, 1e3, 3e4):  # AD against FD on both sides of the switch
        fd = (soft(x + 1.0) - soft(x - 1.0)) / 2.0
        assert jax.grad(soft)(x) == pytest.approx(float(fd), rel=1e-5, abs=1e-14)
    w = jnp.diff(branch(0.0))
    widest = float(jnp.sum(jax.nn.softmax(w / 1e4) * w))
    assert 5e4 - 1e4 * np.log(3) < widest < 5e4  # within scale log(K) below the hard maximum


def test_continuum_cost_is_continuous_across_the_helicity_cut():
    """Helicity (0, 1) of an elliptic torus: the (2, 0) harmonic enters the cost when ``2 iota`` crosses ``|0 iota - 1| = 1``."""
    base = alfvex.circular_torus(s=jnp.linspace(0.2, 0.8, 7), iota=0.4)
    cost = lambda iota, softness=0.05: alfvex.continuum_cost(  # noqa: E731
        replace(base, iota=iota * jnp.ones(7), zmns=base.zmns.at[:, 1].multiply(1.5)), (0, 1), 16, 8, softness
    )
    hard = cost(0.5 + 0.025, 1e-9)  # the (2, 0) term fully inside the old mask
    jump = cost(0.5 + 1e-6, 1e-9) - cost(0.5 - 1e-6, 1e-9)  # the hard mask adds the whole term when 2 iota passes 1
    assert jump > 0.9 * hard and abs(cost(0.5 + 1e-6) - cost(0.5 - 1e-6)) < 1e-7 * jump  # the smooth one does not
    assert cost(0.5 + 0.025) == pytest.approx(hard, rel=1e-12) and 0.0 < cost(0.5 + 0.0125) < hard  # the smoothstep ramp
    grad = jax.grad(cost)
    assert abs(grad(0.5 + 1e-7) - grad(0.5 - 1e-7)) < 1e-4 * abs(grad(0.5 + 0.0125))  # C1 at the knot (FD there is only O(h))
    for iota in (0.49, 0.5 + 1e-3, 0.5 + 0.0125, 0.5 + 0.024, 0.526, 0.55):
        fd = (cost(iota + 1e-6) - cost(iota - 1e-6)) / 2e-6
        assert grad(iota) == pytest.approx(float(fd), rel=1e-5, abs=1e-12), iota


def _fd_sweep(f, x, tangent, steps):
    """Central FD of ``f`` along ``tangent`` at every step; ``x`` and ``tangent`` are pytrees."""
    shift = lambda h: jax.tree_util.tree_map(lambda a, d: a + h * d, x, tangent)  # noqa: E731
    return np.array([(f(shift(h)) - f(shift(-h))) / (2 * h) for h in steps])


@pytest.mark.parametrize("target", [None, 3.0e5])
def test_fixed_geometry_derivative_has_a_step_size_plateau(target):
    """AD (Hellmann-Feynman through ``geometry_frequencies``) against a decade sweep of central FD in the geometry leaves,
    dense and shift-invert, along a tangent that moves every asymmetric harmonic: ``h^2`` truncation, then a floor below 1e-6
    over at least four decades-steps (about 1e-9 at the minimum), then the ``eps / h`` growth."""
    geo, tangent = asymmetric()
    harmonics = jnp.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    d = Design("", (), (), harmonics, 3.4e-8, 8, dict(ntheta=16, nzeta=8, target_hz=target, count=4))
    f = lambda g: alfvex.geometry_frequencies(g, d, 2)[0][1]  # noqa: E731
    value, ad = jax.jvp(f, (geo,), (tangent,))
    assert jnp.isfinite(value) and abs(ad) > 1e-3 * abs(value)
    err = np.abs(_fd_sweep(f, geo, tangent, 10.0 ** -np.arange(1, 10)) / ad - 1)
    assert err[0] / err[1] > 30 and err.min() < 1e-8 and (err < 1e-6).sum() >= 4 and err[-1] > 100 * err.min()


# summary and plot_summary


def _tae_case():
    N, R0, B0, n_i, amu = 32, 10.0, 3.0, 2e19, 1.00727647
    s = (jnp.arange(N) + 0.5) / N
    geo = alfvex.circular_torus(s=s, major_radius=R0, minor_radius=1.0, B0=B0, iota=0.5 + 0.35 * s, epsilon_B=0.15)
    return geo, alfvex.mode_family(1, 4, 0), alfvex.mass_density(n_i, amu), (n_i, amu), R0, B0


def test_summary_tae_gap_and_mode(tmp_path):
    """The (1,1)-(2,1) TAE gap of a circular torus opens at the cylindrical crossing with the cylindrical frequency, over a
    radial range around it, and the gap mode inside it stays clear of the continuum over its support."""
    geo, h, rho, ions, R0, B0 = _tae_case()
    out = alfvex.summary(geo, h, rho, ions=ions, count=3, ntheta=16, nzeta=4)
    iota_c, w_hat = alfvex.gap_location(1, 1, 1)
    f_c = w_hat * B0 / np.sqrt(4e-7 * np.pi * float(rho)) / (2 * np.pi * R0) / 1e3
    assert abs(out["alfven_khz"] / (f_c / w_hat) - 1) < 0.01 and not out["sound"]
    gap = next(g for g in out["gaps"] if sorted(g["harmonics"]) == [[1, 1], [2, 1]])
    assert gap["type"] == "TAE" and gap["low_khz"] < gap["center_khz"] < gap["high_khz"]
    assert abs(gap["center_khz"] / f_c - 1) < 0.05 and abs(gap["iota"] - iota_c) < 0.05
    assert gap["s_range"][0] < gap["s"] < gap["s_range"][1]
    assert all(4 not in (abs(a[0]), abs(b[0])) for a, b in (g["harmonics"] for g in out["gaps"]))  # m_max is truncation
    mode = out["mode"]
    g = out["gaps"][mode["gap"]]
    assert mode["converged"] and g["low_khz"] < mode["frequency_khz"] < g["high_khz"] and 0.05 < mode["peak_s"] < 0.95
    assert mode["support"][0] <= mode["peak_s"] <= mode["support"][1] and mode["structure"].shape == (32, 5)
    assert np.isrealobj(mode["structure"]) and mode["cross_section"]["phi"].shape == mode["cross_section"]["R"].shape
    assert (out["density_m3"], out["ion_mass_amu"], out["density_kg_m3"]) == (*ions, float(rho))
    png = alfvex.plot_summary(out, tmp_path / "summary.png")
    assert png.stat().st_size > 5000


def test_mode_families_split_uncoupled_harmonics():
    """A real potential couples n to -n' when n + n' is a multiple of nfp: in a tokamak the groups are |n|, in a stellarator
    the pairs {N, -N} of N = n mod nfp."""
    geo = alfvex.circular_torus(epsilon_B=0.2, nfp=3)
    h = alfvex.mode_family((-1, 0, 1, 2, 3), 2, 0)
    assert [np.unique(np.asarray(h)[r, 1]).tolist() for r in alfvex.mode_families(geo, h)] == [[0], [-1, 1], [2], [3]]
    stell = replace(geo, xn=geo.xn.at[2].set(3.0))  # a helical harmonic of the boundary shift
    assert [np.unique(np.asarray(h)[r, 1]).tolist() for r in alfvex.mode_families(stell, h)] == [[0, 3], [-1, 1, 2]]


def test_alfven_harmonics_follow_the_sign_of_iota_and_conjugate_families_agree():
    """Resonant branches need n of the sign of iota (k_par ~ n - m iota); in a stellarator every family N = 0 .. nfp - 1
    enters with m >= 0, and the conjugate harmonics (-m, -n) of a family give exactly its continuum."""
    tok = alfvex.circular_torus(iota=0.6, epsilon_B=0.2)
    assert set(alfvex.alfven_harmonics(tok, 4)[:, 1]) == {1, 2}
    assert set(alfvex.alfven_harmonics(replace(tok, iota=-tok.iota), 4)[:, 1]) == {-1, -2}
    geo = alfvex.circular_torus(iota=-0.7 - 0.2 * jnp.linspace(0, 1, 24), epsilon_B=0.2, nfp=3)
    geo = replace(geo, xn=geo.xn.at[2].set(3.0))  # a helical harmonic of the boundary shift
    h = alfvex.alfven_harmonics(geo, 6)
    assert sorted({int(n) % 3 for n in h[:, 1]}) == [0, 1, 2] and h[:, 1].min() < -6 and not (h == 0).all(1).any()
    one = h[np.mod(h[:, 1], 3) == 1]
    rho = alfvex.mass_density(1e19, 2.0)
    f1, f2 = (np.asarray(alfvex.continuum(geo, x, rho, ntheta=32, nzeta=64)) for x in (one, -one))
    np.testing.assert_allclose(f1, f2, rtol=1e-9, atol=1e-6 * f1.max())


def test_gap_names_follow_spong_table_one():
    """TAE, EAE and NAE for dm = 1, 2, >= 3 at dn = 0; MAE for dm = 0; HAE with both; BAE with a sound branch."""
    from alfvex.objectives import _gap_type

    assert [_gap_type(dm, dn) for dm, dn in ((1, 0), (2, 0), (3, 0), (0, 1), (2, 1))] == ["TAE", "EAE", "NAE", "MAE", "HAE"]
    assert _gap_type(1, 0, sound=True) == "BAE"


def test_summary_rejections_and_sound(tmp_path, monkeypatch):
    """An empty window and modes outside the band, on one surface, in one harmonic, pinned to the edge or crossing the
    continuum each give a reason;
    with pressure the sound branches open BAE gaps that are reported but never searched for a shear-Alfven mode."""
    geo, h, rho, ions, *_ = _tae_case()
    opts = dict(ntheta=16, nzeta=4, count=1)
    out = alfvex.summary(geo, h, rho, window=(1e6, 2e6), **opts)
    assert out["gaps"] == [] and out["mode"] is None and out["mode_reason"] == "no gap in the window"
    assert alfvex.plot_summary(out, tmp_path / "none.png").exists()
    solve = alfvex.objectives.eigenmodes

    def patched(scale=1.0, shape=None):
        def run(*a, **k):
            m = solve(*a, **k)
            return m._replace(frequencies_hz=scale * m.frequencies_hz, structures=shape(m) if shape else m.structures)

        return run

    def bump(center, width, floor=0.0):
        return lambda m: jnp.ones_like(m.structures) * (floor + jnp.exp(-(((m.s - center) / width) ** 2)))[None, :, None]

    sheared = alfvex.circular_torus(s=geo.s, major_radius=10.0, B0=3.0, iota=0.3 + 1.2 * geo.s, epsilon_B=0.15)  # local gaps
    for g, kw, why in (
        (geo, dict(scale=3.0), "outside the band"),
        (geo, dict(shape=lambda m: jnp.zeros_like(m.structures).at[:, 16].set(1.0)), "fewer than three"),
        (geo, dict(shape=lambda m: m.structures.at[..., 2:].set(0.0)), "both harmonics"),  # (1,1) alone
        (geo, dict(shape=lambda m: m.structures * (-1.0) ** jnp.arange(32)[None, :, None]), "oscillating"),
        (geo, dict(shape=lambda m: jnp.ones_like(m.structures) * jnp.exp(10 * (m.s - 1))[None, :, None]), "pinned"),
        (sheared, dict(shape=bump(0.3, 0.15, floor=1.0)), "crossing"),  # peaked in the gap, tails everywhere
        (sheared, dict(shape=bump(0.85, 0.08)), "away"),
    ):
        monkeypatch.setattr(alfvex.objectives, "eigenmodes", patched(**kw))
        out = alfvex.summary(g, h, rho, **opts)
        assert out["gaps"] and out["mode"] is None and why in out["mode_reason"]
    assert alfvex.plot_summary(out, tmp_path / "nomode.png").exists()
    monkeypatch.setattr(alfvex.objectives, "eigenmodes", solve)
    h2 = alfvex.mode_family(1, 4, -4)
    out = alfvex.summary(geo, h2, rho, pressure=jnp.full(32, 3e5), ions=(ions[0] * jnp.ones(32), ions[1]), **{**opts, "ntheta": 32})
    assert out["sound"] and any(g["type"] == "BAE" for g in out["gaps"])
    assert out["mode"] is None or out["gaps"][out["mode"]["gap"]]["type"] != "BAE"
    assert alfvex.plot_summary(out, tmp_path / "sound.png").exists()


def test_summary_finds_a_gap_listed_through_a_conjugate_row():
    """The TAE of (1, 1) and (0, 1) at iota = 2, listed once as (0, 1) and once as its conjugate (0, -1): the listed branches then
    have k_par of the same sign, and the gap was dropped. Both listings now give the same TAE."""
    s = (jnp.arange(48) + 0.5) / 48
    geo = alfvex.circular_torus(s=s, iota=1.8 + 0.4 * s, epsilon_B=0.1)
    rho = alfvex.mass_density(1e19, 2.0)
    found = []
    for rows in ([[1, 1], [2, 1], [0, 1]], [[1, 1], [2, 1], [0, -1]]):
        tae = [g for g in alfvex.summary(geo, np.array(rows, float), rho, ntheta=16, nzeta=4)["gaps"] if g["type"] == "TAE"]
        assert len(tae) == 1
        found.append(tae[0])
    direct, mirrored = found
    assert not direct["conjugate"] and mirrored["conjugate"] and mirrored["harmonics"] == [[1, 1], [0, -1]]
    assert mirrored["center_khz"] == pytest.approx(direct["center_khz"], rel=1e-9) and mirrored["s"] == direct["s"]


def helical(c, asym=0.0, N=24):
    """``nfp = 2`` circular torus with a ``(1, 2)`` field harmonic ``c`` (and ``asym`` in ``bmns``): it couples the ``n = 1`` family
    to ``-1`` (cosine and sine sectors, or one complex pencil on both signs if asymmetric); ``c = 0`` is axisymmetric."""
    g = alfvex.circular_torus(s=(jnp.arange(N) + 0.5) / N, iota=0.4, epsilon_B=0.1, major_radius=10.0, B0=3.0, nfp=2)
    pad = lambda a, v=0.0: jnp.concatenate([a, jnp.zeros_like(a[:, :1]) + v], 1)  # noqa: E731
    arrays = {k: pad(getattr(g, k)) for k in ("bmnc", "bmns", "rmnc", "rmns", "zmns", "zmnc", "pmns", "pmnc", "gmnc", "gmns")}
    arrays["bmnc"], arrays["bmns"] = pad(g.bmnc[:, :3], c * g.bmnc[:, 1:2]), pad(g.bmns[:, :3], asym * g.bmnc[:, 1:2])
    return alfvex.Geometry.from_arrays(2, s=g.s, iota=g.iota, G=g.G, I=g.I, xm=jnp.append(g.xm, 1.0), xn=jnp.append(g.xn, 2.0), **arrays)


def _tracked_grad(move, d, ref):
    """AD and central differences (steps 1e-4, 1e-5) of the first tracked frequency along ``move(e)``."""
    f = lambda e: alfvex.geometry_frequencies(move(e), d, reference=ref)[0][0]  # noqa: E731
    return float(jax.grad(f)(0.0)), [(float(f(h)) - float(f(-h))) / (2 * h) for h in (1e-4, 1e-5)]


def test_tracked_frequencies_carry_the_derivative_of_the_matched_mode():
    """``reference=`` on fixed geometries (targeted and dense, the Konies torus; the n = 1 sectors of a helical torus): the base
    geometry matches itself, the derivative equals the untracked one and central differences. Through the sector crossing at
    ``c = 0`` the two modes trade places in the sorted list and the match follows each; at ``c = 0`` itself the geometry is
    axisymmetric, the sectors become travelling waves, both references take one candidate and the step is rejected (NaN)."""
    geo = konies()
    move = lambda e: replace(geo, iota=geo.iota * (1 + 0.01 * e))  # noqa: E731
    grid = dict(ntheta=54, nzeta=26)  # the overlaps hold n = 6 on both signs: |dm| <= 26, |dn| <= 12 must not alias
    for d in (design(**grid), design(target_hz=None, **grid)):
        ref = alfvex.mode_reference(geo, d, 2)
        m = alfvex.match_modes(geo, d, ref)
        assert m.matched and np.allclose(m.overlap, 1, atol=1e-12) and np.allclose(m.lead, 1, atol=1e-9)
        ad, fd = _tracked_grad(move, d, ref)
        plain = jax.grad(lambda e, d=d: alfvex.geometry_frequencies(move(e), d, 2)[0][0])(0.0)
        np.testing.assert_allclose([ad, *fd], plain, rtol=1e-6)
    d = Design("", (), (), alfvex.mode_family((1, -1), 3), 1e-7, 16, dict(ntheta=16, nzeta=16))
    ref = alfvex.mode_reference(helical(-0.05), d, 2)
    assert [list(alfvex.match_modes(helical(c), d, ref).index) for c in (-0.01, 0.01)] == [[0, 1], [1, 0]]
    assert np.isnan(alfvex.geometry_frequencies(helical(0.0), d, reference=ref)[0]).all()
    g = helical(0.05)
    ad, fd = _tracked_grad(lambda e: replace(g, bmnc=g.bmnc.at[:, 3].add(e * g.bmnc[:, 1])), d, ref)
    np.testing.assert_allclose(fd, ad, rtol=1e-6)


def test_tracking_asks_for_a_grid_that_resolves_both_signs():
    """The Konies n = 6 family (m = 9..13) solves on 16 x 4, but the overlaps hold it on both signs (|dm| <= 26, |dn| <= 12):
    the refusal names that family and the smallest grid."""
    d = design()
    ref = alfvex.mode_reference(konies(), d, 2)
    with pytest.raises(ValueError, match=r"both signs .*ntheta=16 aliases them; give ntheta >= 53"):
        alfvex.match_modes(konies(), d, ref)
    with pytest.raises(ValueError, match=r"nzeta=4 aliases them; give nzeta >= 25"):
        alfvex.match_modes(konies(), design(ntheta=54), ref)


@pytest.mark.parametrize("case", ["helical", "tokamak"])
def test_mode_overlaps_of_self_conjugate_complex_pencils(case):
    """An asymmetric geometry solves a self-conjugate family (n = 1 at nfp = 2 with a (1, 2) field; n = 0 in a tokamak) as one
    complex pencil on both signs, whose modes are standing waves: lifted as real potentials their inertia-norm Gram matrix is
    the identity and the base geometry matches itself (as complex fields, cosine-like and sine-like partners overlapped 1.0)."""
    from alfvex.objectives import _design_solve, _overlaps

    if case == "helical":
        geo, h, grid = helical(0.3, 0.25), alfvex.mode_family((1, -1), 3), dict(ntheta=16, nzeta=16)
    else:
        geo, h, grid = asymmetric(24)[0], alfvex.mode_family(0, 3, 1), dict(ntheta=16, nzeta=4)
    d = Design("", (), (), h, 1e-7, 16, grid)
    x = _design_solve(geo, d, True)[1][:6]
    np.testing.assert_allclose(_overlaps(geo, d, x, x)[0], np.eye(6), atol=1e-9)
    m = alfvex.match_modes(geo, d, alfvex.mode_reference(geo, d, 2))
    assert m.matched and np.all(m.lead > 1 - 1e-9)


def test_mode_reference_refuses_missing_or_unconverged_modes():
    geo, d = konies(), design(count=2)
    for k in (0, 3):  # none, or more than the design's solve holds
        with pytest.raises(ValueError, match="mode_count"):
            alfvex.mode_reference(geo, d, k)
    with pytest.raises(ValueError, match="did not converge"):
        alfvex.mode_reference(geo, design(count=2, tol=1e-30), 1)
