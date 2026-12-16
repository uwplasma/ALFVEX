"""Drive screen, objectives, TOML runs, CLI and plotting."""

import importlib
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import alfvex
from alfvex.continuum import MU0
from alfvex.io import main

CTOK = str(Path(__file__).parent / "data" / "boozmn_ctok.nc")


def test_objectives_are_smooth():
    f = jnp.array([10e3, 125e3, 400e3])
    assert alfvex.window_risk(f, (50e3, 200e3), 5e3) == pytest.approx(0.5 / 3, rel=1e-3)
    assert alfvex.soft_max(f / 1e3) >= 400.0
    branches = jnp.array([[1e3, 2e3, 50e3], [1e3, 1.5e3, 2e3]])
    assert jnp.isfinite(jax.grad(lambda b: alfvex.gap_closure(b))(branches)).all()


def test_continuum_cost_of_an_elliptic_torus():
    """``|grad s|^2`` of ellipses ``(r cos, kappa r sin)`` is ``1 + (k^2 - 1)/(k^2 + 1) cos 2 theta`` times its mean."""
    base = alfvex.circular_torus(s=jnp.linspace(0.2, 0.8, 31), iota=0.4)
    geo = lambda k: replace(base, zmns=base.zmns.at[:, 1].multiply(k))  # noqa: E731
    cost = lambda k: alfvex.continuum_cost(geo(k), (1, 0), 16, 8)  # noqa: E731
    c, dm, n = alfvex.compression_harmonics(geo(1.5), 16, 8)
    e = (1.5**2 - 1) / (2 * (1.5**2 + 1))
    np.testing.assert_allclose(c[:, [2, -2], 0], e, atol=1e-12)
    assert (dm[2], n[0]) == (2, 0) and jnp.abs(c).sum() == pytest.approx(2 * e * 31)
    assert cost(1.5) == pytest.approx(31 * 2 * e**2 * (2 * 0.4) ** 2) and alfvex.continuum_cost(geo(1.5), (2, 0), 16, 8) < 1e-20
    assert jax.grad(cost)(1.5) == pytest.approx((cost(1.5 + 1e-5) - cost(1.5 - 1e-5)) / 2e-5, rel=1e-7)


def test_boundary_parameters_accept_tuples_and_reject_ambiguous_strings():
    slot = lambda p: alfvex.objectives._slot(p, 3)  # noqa: E731
    assert slot("rc01") == ("rbc", 4, 0) and slot("zs1-2") == ("zbs", 1, 1) and slot(("zs", 12, -2)) == ("zbs", 1, 12)
    assert slot(("rc", 10, 11)) == ("rbc", 14, 10)
    for bad in ("rc101", "rc1-12", "rc1", "xc01"):
        with pytest.raises(ValueError, match="cannot read"):
            slot(bad)


def test_load_rejects_unknown_keys():
    with pytest.raises(ValueError):
        alfvex.load({"run": {"tsk": "continuum"}})
    with pytest.raises(ValueError, match="unknown table"):
        alfvex.load({"run": 3})
    assert alfvex.load({})["modes"]["n"] == [1]


@pytest.mark.parametrize("task", ["continuum", "eigenmodes"])
def test_run_cases_and_cli(tmp_path, task):
    case = tmp_path / "case.toml"
    case.write_text(
        f'[geometry]\nsource = "boozmn"\npath = "{CTOK}"\n[modes]\nn = [2]\nm_max = 4\n'
        f'[plasma]\nion_mass = 2.0\n[run]\ntask = "{task}"\noutput = "out"\nntheta = 16\nnzeta = 16\n'
    )
    assert main(["run", str(case), "--plot"]) == 0
    data = np.load(tmp_path / "out" / "results.npz")
    assert data["frequencies_hz"].shape[-1] == (5 if task == "continuum" else 8)
    assert (tmp_path / "out" / "continuum.png").exists()
    assert main(["plot", str(tmp_path / "out")]) == 0


def test_circular_geometry_run():
    out = alfvex.run({"run": {"ntheta": 32, "nzeta": 4}}, save=False)
    k = np.abs(1.0 - np.arange(9) * 0.4) / 5.5  # uniform field: f = |n - m iota| B0 / (R sqrt(mu0 rho)) / 2 pi
    exact = np.sort(k * 2.7 / np.sqrt(MU0 * alfvex.mass_density(1e19)) / (2 * np.pi))
    np.testing.assert_allclose(out["frequencies_hz"], np.broadcast_to(exact, (24, 9)), rtol=1e-9)
    s = (np.arange(24) + 0.5) / 24  # a density profile 1 - s/2 raises f as 1 / sqrt(1 - s/2) on each surface
    peaked = alfvex.run({"plasma": {"density_profile": [1.0, -0.5]}, "run": {"ntheta": 32, "nzeta": 4}}, save=False)
    np.testing.assert_allclose(peaked["frequencies_hz"], out["frequencies_hz"] / np.sqrt(1 - s / 2)[:, None], rtol=1e-9)
    with pytest.raises(ValueError, match="aliases"):
        alfvex.run({"run": {"ntheta": 8, "nzeta": 4}}, save=False)
    with pytest.raises(ValueError):
        alfvex.run({"run": {"task": "nope"}}, save=False)


def test_cli_run_without_plot_writes_results_only(tmp_path, capsys):
    case = tmp_path / "case.toml"
    case.write_text('[run]\noutput = "out"\nntheta = 32\nnzeta = 4\n')
    assert main(["run", str(case)]) == 0
    assert "(24, 9) frequencies" in capsys.readouterr().out
    assert (tmp_path / "out" / "results.npz").exists() and (tmp_path / "out" / "case.json").exists()
    assert not list((tmp_path / "out").glob("*.png"))


@pytest.fixture(autouse=True)
def cache_state(tmp_path, monkeypatch):
    """Isolate the process-wide compilation-cache config (and ``~``) from the test."""
    monkeypatch.setenv("HOME", str(tmp_path))
    from jax._src import compilation_cache

    before = jax.config.jax_compilation_cache_dir
    yield
    jax.config.update("jax_compilation_cache_dir", before)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    compilation_cache.reset_cache()  # else the worker keeps writing every later compile into the deleted temp directory


def test_cli_caches_compilations_by_default_and_on_request(tmp_path, cache_state):
    case = tmp_path / "case.toml"
    case.write_text('[run]\noutput = "out"\nntheta = 32\nnzeta = 4\n')
    jax.config.update("jax_compilation_cache_dir", None)
    assert main(["run", str(case), "--no-cache"]) == 0
    assert jax.config.jax_compilation_cache_dir is None
    assert main(["run", str(case)]) == 0
    assert jax.config.jax_compilation_cache_dir == str(tmp_path / ".cache" / "alfvex" / "jax")
    assert main(["run", str(case), "--cache", str(tmp_path / "jit")]) == 0
    assert jax.config.jax_compilation_cache_dir == str(tmp_path / "jit")


def test_enable_cache_respects_a_user_set_directory(tmp_path, cache_state):
    jax.config.update("jax_compilation_cache_dir", str(tmp_path / "mine"))
    assert alfvex.enable_cache() == str(tmp_path / "mine")
    assert alfvex.enable_cache(tmp_path / "other") == str(tmp_path / "other")


def test_geometry_source_is_validated():
    with pytest.raises(ValueError, match="geometry.source must be one of"):
        alfvex.io.geometry(alfvex.load({"geometry": {"source": "gs2"}}))


def test_toml_reader_falls_back_to_tomli(monkeypatch):
    fallback = types.ModuleType("tomli")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tomllib", None)  # ``import tomllib`` now raises ImportError
        patch.setitem(sys.modules, "tomli", fallback)
        assert importlib.reload(alfvex.io).tomllib is fallback
    assert importlib.reload(alfvex.io).tomllib is not fallback
    assert alfvex.load({})["modes"]["n"] == [1]


def test_reverse_mode_compiles_in_a_fresh_process():
    """Gradients of the assembled operator and of a one-harmonic continuum, in a subprocess since a compiler crash
    (XLA:CPU in jaxlib 0.6.x on macOS segfaulted on real per-surface factors converted to complex) kills the interpreter."""
    code = (
        "import jax, alfvex; geo = lambda b: alfvex.circular_torus(B0=b); rho = alfvex.mass_density(2e19, 1.0)\n"
        "f = lambda r: alfvex.frequency_hz(geo(3.0), alfvex.mode_family(1, 3), r, ntheta=8, nzeta=4)\n"
        "c = lambda b: alfvex.continuum(geo(b), [[1.0, 1.0]], rho).sum()\n"
        "print(f(rho), jax.grad(f)(rho) * rho, c(3.0), jax.grad(c)(3.0) * 3.0)"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    f, rho_df, c, b_dc = map(float, run.stdout.split())
    assert f > 0 and rho_df == pytest.approx(-f / 2, rel=1e-6)  # f ~ rho^-1/2
    assert c > 0 and b_dc == pytest.approx(c, rel=1e-10)  # f ~ B0


def test_documented_transforms_and_failure_behaviour():
    """The derivative contract of ``docs/api.md``: jit, vmap, NaN on an unconverged solve, NaN propagation and ``kind`` validation."""
    s = (jnp.arange(24) + 0.5) / 24
    geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
    h, rho = alfvex.mode_family(6, 12, 7), alfvex.mass_density(2e19, 1.00727647)
    grid, solve = dict(ntheta=16, nzeta=4), dict(target_hz=6.46e4, count=3)
    f = lambda r, **kw: alfvex.frequency_hz(geo, h, r, 2, 3, **solve, **grid, **kw)  # noqa: E731
    grad = jax.vmap(jax.grad(f))(rho * jnp.array([1.0, 2.0]))  # d f / d rho = -f / 2 rho for f ~ rho^-1/2
    np.testing.assert_allclose(grad, -jax.vmap(f)(rho * jnp.array([1.0, 2.0])) / (2 * rho * jnp.array([1.0, 2.0])), rtol=1e-6)
    assert jnp.isnan(f(rho, tol=1e-30)) and jnp.isnan(jax.grad(lambda r: f(r, tol=1e-30))(rho))  # unconverged: value and tangent rejected
    omega2 = jax.jit(lambda g, r: alfvex.eigenmodes(g, h, r, **solve, **grid).omega2)(geo, rho)
    assert omega2.shape == (3,) and (omega2 > 0).all()
    ions, drive = alfvex.FastIons(1e17, 2e5), dict(helical=0, nzeta=1, ntheta=16, nodes=8)
    gamma = lambda phi: alfvex.growth_rate(4e5, phi, geo, ((10, 6), (11, 6)), ions, rho, **drive)  # noqa: E731
    assert jnp.isfinite(gamma(jnp.ones((24, 2)))) and jnp.isnan(gamma(jnp.full((24, 2), jnp.nan)))
    with pytest.raises(ValueError, match="unknown FastIons kind"):
        alfvex.FastIons(kind="beam")
    for bad in (dict(temperature_ev=0), dict(birth_ev=-1.0), dict(critical_ev=np.nan), dict(mass_amu=jnp.inf)):
        with pytest.raises(ValueError, match="positive and finite"):
            alfvex.FastIons(**bad)
    assert jax.tree_util.tree_map(lambda _: None, ions).mass_amu is None  # pytree rebuilds skip the check
    assert jax.grad(lambda T: alfvex.FastIons(temperature_ev=T).temperature_ev)(1.0) == 1.0
    with pytest.raises(ValueError, match="target_hz"):
        alfvex.eigenmodes(geo, h, rho, target_hz=np.nan, **grid)
    with pytest.raises(ValueError, match="target_hz"):
        alfvex.eigenmodes(geo, h, rho, target_hz=0.0, **grid)
    assert alfvex.mode_family(np.int64(2), 4).shape == (5, 2)
    with pytest.raises(ValueError, match="m_max"):
        alfvex.mode_family(1, 2, 3)


@pytest.mark.parametrize(
    "text, message",
    [
        ("[run\n", "Expected ']'"),
        ("[run]\nbogus = 1\n", "valid keys: count, ntheta"),
        ('[modes]\nm_max = "x"\n', "[modes] m_max must be int"),
        ('[geometry]\nsource = "boozmn"\n', "geometry.path is required for source = 'boozmn'"),
        ("[run]\nntheta = 8\nnzeta = 4\n", "aliases the harmonics"),
        (None, "No such file"),
        ("[modes]\nm_max = true\n", "[modes] m_max must be int"),
        ("[run]\nparity = 2\n", '[run] parity must be "auto", "single", 1 or -1'),
    ],
)
def test_cli_input_errors_print_one_line_and_exit_2(tmp_path, capsys, text, message):
    case = tmp_path / "case.toml"
    if text is not None:
        case.write_text(text)
    with pytest.raises(SystemExit) as exit_info:
        main(["run", str(case), "--no-cache"])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.startswith("alfvex: error: ") and message in err and "Traceback" not in err


def test_toml_scalars_become_lists_and_the_grid_follows_the_api_default(monkeypatch):
    assert alfvex.load({"modes": {"n": 2}, "plasma": {"density_profile": 1.0}})["modes"]["n"] == [2]
    seen = {}
    monkeypatch.setattr(alfvex.io, "continuum", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs) or np.ones((9, 2)))
    alfvex.run({"modes": {"n": 2, "m_max": 1}}, save=False)
    assert len(seen["args"]) == 3 and seen["kwargs"] == {}  # no grid passed: the API chooses it
    alfvex.run({"modes": {"n": 2, "m_max": 1}, "run": {"parity": -1}}, save=False)
    assert seen["kwargs"] == {"parity": -1}
    alfvex.run({"modes": {"n": 2, "m_max": 1}, "run": {"parity": "auto"}}, save=False)
    assert seen["kwargs"] == {}


def test_every_default_is_documented_in_the_docstring_and_the_reference():
    import re

    page = (Path(__file__).parents[1] / "docs" / "getting-started.md").read_text()
    for table, keys in alfvex.io.DEFAULTS.items():
        entry = next(part for part in re.split(r"\n\s*(?=\[)", alfvex.io.__doc__) if part.startswith(f"[{table}]"))
        assert set(re.findall(r"(\w+) =", entry.split("\n\n")[0])) == set(keys), table
        section = page.split(f"### `[{table}]`")[1].split("###")[0]
        rows = re.findall(r"^\| ((?:`\w+`(?:, )?)+) \|", section, re.M)
        assert {key for row in rows for key in re.findall(r"\w+", row)} == set(keys), table


def test_python_dash_m_alfvex_runs_the_command_line():
    import subprocess

    done = subprocess.run([sys.executable, "-m", "alfvex", "run", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "TOML" in done.stdout and "getting-started" in done.stdout


def test_traceback_flag_works_after_the_subcommand(tmp_path):
    case = tmp_path / "case.toml"
    case.write_text("[run]\nbogus = 1\n")
    with pytest.raises(ValueError, match="valid keys"):
        main(["run", str(case), "--traceback"])


def test_a_mapping_case_may_give_a_tuple_where_a_list_is_expected():
    assert alfvex.load({"geometry": {"surfaces": (0.9,)}})["geometry"]["surfaces"] == [0.9]


def test_mode_record_round_trip_and_time_sign(tmp_path):
    """A record written and read back gives the potential of the modes, read in the +omega t convention of an orbit code by either
    exact map (harmonic (-m, -n) with conj(x), or (m, n) with -omega), with the phase velocity of the ALFVEX mode."""
    s = (jnp.arange(60) + 0.5) / 60
    geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
    h, rho, grid = alfvex.mode_family(6, 13, 9), alfvex.mass_density(2e19, 1.00727647), dict(ntheta=16, nzeta=4)
    modes = alfvex.eigenmodes(geo, h, rho, target_hz=6.46e4, count=3, **grid)
    alfvex.mode_record(geo, h, rho, modes, tmp_path / "modes.npz", **grid)
    r = dict(np.load(tmp_path / "modes.npz"))
    assert str(r["convention"]) == alfvex.io.CONVENTION and str(r["kind"]) == "travelling"
    y = np.asarray(modes.structures)
    rng = np.random.default_rng(0)
    k, th, ze, t = rng.integers(0, 60, 8), *rng.uniform(0, 2 * np.pi, (2, 8)), rng.uniform(0, 1e-4, 8)
    for i in range(3):
        w, x = r["omega"][i], r["x"][i][k]  # (points, harmonics)
        phase = lambda m, n, sign, w=w: np.exp(1j * (m * th[:, None] - n * ze[:, None] + sign * w * t[:, None]))  # noqa: E731
        ours = np.real(np.sum(x * phase(r["m"], r["n"], -1), 1))
        mirrored = np.imag(np.sum(1j * np.conj(x) * phase(-r["m"], -r["n"], 1), 1))
        signed = np.imag(np.sum(1j * x * np.exp(1j * (r["m"] * th[:, None] - r["n"] * ze[:, None] - w * t[:, None])), 1))
        np.testing.assert_allclose([mirrored, signed], [ours, ours], atol=1e-12)
        # alpha (delta A = alpha B, E_par = 0) and delta B^s ~ G d_theta alpha - I d_zeta alpha, from ALFVEX's -i omega and the
        # orbit code's +i omega with map (-m, -n), i conj(x): alpha_h = (m iota - n) phi_h / (omega (G + iota I)) here
        iota, G, I = (np.asarray(getattr(geo, a))[k][:, None] for a in ("iota", "G", "I"))  # noqa: E741
        for d in (0, 1, 2):  # alpha, d_theta alpha, d_zeta alpha
            dm = lambda m, n, d=d: (1, 1j * m, -1j * n)[d]  # noqa: E731
            a_ours = np.real(np.sum(dm(r["m"], r["n"]) * (r["m"] * iota - r["n"]) * x * phase(r["m"], r["n"], -1), 1))
            m_e, n_e = -r["m"], -r["n"]
            a_code = np.imag(np.sum(dm(m_e, n_e) * (n_e - m_e * iota) * 1j * np.conj(x) * phase(m_e, n_e, 1), 1))
            np.testing.assert_allclose(a_code / (w * (G + iota * I))[:, 0], a_ours / (w * (G + iota * I))[:, 0], atol=1e-12)
        ratio = np.sum(y[i][k] * phase(r["m"], r["n"], -1), 1) / np.sum(x * phase(r["m"], r["n"], -1), 1)
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-10)  # the same mode up to one complex factor
    # an n = 0 family of a symmetric torus solves in cosine and sine sectors (standing waves): refused for now
    standing = alfvex.eigenmodes(geo, alfvex.mode_family(0, 3, 1), rho, target_hz=2e4, count=2, **grid)
    with pytest.raises(ValueError, match="travelling modes only"):
        alfvex.mode_record(geo, alfvex.mode_family(0, 3, 1), rho, standing, **grid)
    for bad, match in ((modes._replace(omega2=-modes.omega2), "omega"), (modes._replace(structures=0 * modes.structures), "nonzero")):
        with pytest.raises(ValueError, match=match):
            alfvex.mode_record(geo, h, rho, bad, **grid)


def _itpa_record():
    s = (jnp.arange(60) + 0.5) / 60
    geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
    h, rho, grid = alfvex.mode_family(6, 13, 9), alfvex.mass_density(2e19, 1.00727647), dict(ntheta=16, nzeta=4)
    modes = alfvex.eigenmodes(geo, h, rho, target_hz=6.46e4, count=3, **grid)
    return geo, modes, alfvex.mode_record(geo, h, rho, modes, **grid)


def test_mode_record_energy_is_the_time_averaged_flow_energy_at_one_volt():
    """``energy = (1/4) int rho |grad phi_c|^2 / B^2 dV`` at max |x| = 1 V. ALFVEX's structures y satisfy ``y^H G y = 1`` with
    ``G = mu0 <rho |grad phi|^2 / B^2>`` (angle mean, so the volume integral is (2 pi)^2 times it), hence ``energy * max|y|^2 =
    pi^2 / mu0``."""
    _, modes, r = _itpa_record()
    big = np.abs(np.asarray(modes.structures)).reshape(3, -1).max(1)
    np.testing.assert_allclose(r["energy"] * big**2, np.pi**2 / MU0, rtol=1e-10)


def test_mode_record_alpha_makes_e_parallel_vanish():
    """With ``phi`` and ``alpha`` of the record, ``E_par B (G + iota I) / B^2 = -(iota d_theta + d_zeta) phi - (G + iota I) d_t alpha``
    vanishes, checked by central differences in the angles and in time (so alpha is in phase with phi harmonic by harmonic)."""
    geo, _, r = _itpa_record()
    iota, D = (np.asarray(a)[20] for a in (geo.iota, geo.G + geo.iota * geo.I))
    x, w, m, n = r["x"][0][20], r["omega"][0], r["m"], r["n"]
    phi = lambda th, ze, t: np.real(np.sum(x * np.exp(1j * (m * th - n * ze - w * t))))  # noqa: E731
    alpha = lambda th, ze, t: np.real(np.sum((m * iota - n) * x / (w * D) * np.exp(1j * (m * th - n * ze - w * t))))  # noqa: E731
    d, dt = 1e-5, 1e-5 / w
    for th, ze, t in ((0.3, 1.1, 0.0), (2.0, 4.0, 3e-6), (5.5, 0.2, 7e-6)):
        bend = iota * (phi(th + d, ze, t) - phi(th - d, ze, t)) / (2 * d) + (phi(th, ze + d, t) - phi(th, ze - d, t)) / (2 * d)
        ind = D * (alpha(th, ze, t + dt) - alpha(th, ze, t - dt)) / (2 * dt)
        assert abs(bend + ind) < 1e-8 * np.abs(x).sum() * np.abs(m * iota - n).max()
        assert abs(bend) > 1e-3 * np.abs(x).sum()  # not trivially zero


def test_inputs_rejected_by_frequency_hz_fast_ions_and_the_toml_target():
    """Accepted before: a negative or NaN target_hz in frequency_hz (squared into a positive target), a negative fast-ion density,
    a birth width that turns the Gauss-Hermite normalisation NaN, and a negative target_khz (read as "every mode")."""
    geo, h, rho = alfvex.circular_torus(), alfvex.mode_family(1, 3), 3.4e-8
    for bad in (-1e5, 0.0, float("nan")):
        with pytest.raises(ValueError, match="target_hz"):
            alfvex.frequency_hz(geo, h, rho, target_hz=bad, count=2)
    bad_ions = [dict(density=-1e17), dict(density=float("nan")), *(dict(birth_width=w) for w in (0.0, 0.1665, 0.2, float("nan")))]
    for kw, match in ((kw, next(iter(kw))) for kw in bad_ions):
        with pytest.raises(ValueError, match=match):
            alfvex.FastIons(**kw)
    assert alfvex.FastIons(birth_width=0.16).birth_width == 0.16
    for bad in (-100.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target_khz"):
            alfvex.run({"run": {"task": "eigenmodes", "target_khz": bad}}, save=False)
