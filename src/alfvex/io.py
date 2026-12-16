"""TOML cases, the :func:`run` driver, and the ``alfvex`` command line.

A case file has four tables; every key is optional and takes the default shown (``path`` is required for files)::

    [geometry]  source = "circular" | "boozmn" | "wout" | "vmec", path = none, mboz = 8, nboz = 8,
                surfaces = [0.1, ..., 0.9], ns = none, ftol = 1e-12, max_iter = 5000
    [modes]     n = [1], m_max = 8, m_min = 0
    [plasma]    density = 1e19 (ions/m^3), ion_mass = 1.0 (amu), density_profile = [1.0] (polynomial in s)
    [run]       task = "continuum" | "eigenmodes", output = "outputs", ntheta = none, nzeta = none (none: the API
                default grid), target_khz = 0 (0: all modes), count = 8, parity = none
                (none or "auto": both signs of every harmonic) | "single" (the list as given) | 1 | -1

A scalar is accepted where a list is expected. The full reference: docs/getting-started.md, "TOML reference".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from .continuum import MU0, continuum, gaps, mass_density, mode_family, spectral_blocks
from .eigen import _quad, eigenmodes, global_matrices, travelling
from .geometry import Geometry, check, circular_torus, from_vmec_input, from_wout, read_boozmn

DEFAULTS: dict[str, dict[str, Any]] = {
    "geometry": {
        "source": "circular",
        "path": None,
        "mboz": 8,
        "nboz": 8,
        "surfaces": [0.1 * i for i in range(1, 10)],
        "ns": None,
        "ftol": 1e-12,
        "max_iter": 5000,
    },
    "modes": {"n": [1], "m_max": 8, "m_min": 0},
    "plasma": {"density": 1.0e19, "ion_mass": 1.0, "density_profile": [1.0]},
    "run": {"task": "continuum", "output": "outputs", "ntheta": None, "nzeta": None, "target_khz": 0.0, "count": 8, "parity": None},
}


def load(case: str | Path | dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge a TOML file (or mapping) over :data:`DEFAULTS`, rejecting unknown keys.

    Relative ``geometry.path`` and ``run.output`` are resolved against the case file.
    """
    root = Path.cwd()
    if not isinstance(case, dict):
        root = Path(case).expanduser().resolve().parent
        case = tomllib.loads(Path(case).expanduser().read_text())
    config = {table: dict(values) for table, values in DEFAULTS.items()}
    for table, values in case.items():
        bad = sorted(set(values) - set(config.get(table, {}))) if isinstance(values, dict) else [table]
        if bad or table not in config:
            raise ValueError(f"unknown table or key in [{table}]: {bad}; valid keys: {', '.join(sorted(config.get(table, config)))}")
        for key, value in values.items():
            default = DEFAULTS[table][key]
            if isinstance(default, list):
                value = list(value) if isinstance(value, (list, tuple)) else [value]
            kind = (int, float) if isinstance(default, float) else type(default)
            if default is not None and (not isinstance(value, kind) or isinstance(value, bool) != isinstance(default, bool)):
                raise ValueError(f"[{table}] {key} must be {type(default).__name__}, got {value!r}")
            config[table][key] = value
    parity = config["run"]["parity"] = None if config["run"]["parity"] == "auto" else config["run"]["parity"]
    if parity not in (None, "single") and (type(parity) is not int or parity not in (1, -1)):
        raise ValueError(f'[run] parity must be "auto", "single", 1 or -1, got {parity!r}')
    for table, key in (("geometry", "path"), ("run", "output")):
        if config[table][key] is not None:
            config[table][key] = str((root / Path(config[table][key]).expanduser()).resolve())
    return config


def geometry(config: dict[str, dict[str, Any]]) -> Geometry:
    """Build the geometry described by ``config["geometry"]``."""
    g = config["geometry"]
    booz = {"mboz": g["mboz"], "nboz": g["nboz"], "surfaces": tuple(g["surfaces"])}
    sources = {
        "boozmn": lambda: read_boozmn(g["path"]),
        "wout": lambda: from_wout(g["path"], **booz),
        "vmec": lambda: from_vmec_input(g["path"], ns=g["ns"], ftol=g["ftol"], max_iter=g["max_iter"], **booz),
        "circular": circular_torus,
    }
    if g["source"] not in sources:
        raise ValueError(f"geometry.source must be one of {sorted(sources)}")
    if g["source"] != "circular" and g["path"] is None:
        raise ValueError(f"geometry.path is required for source = {g['source']!r}")
    return sources[g["source"]]()


def run(case: str | Path | dict[str, Any], *, save: bool = True) -> dict[str, Any]:
    """Run a case and return its results as NumPy arrays (also written to ``run.output``)."""
    config = load(case)
    r, m = config["run"], config["modes"]
    geo = geometry(config)
    harmonics = mode_family(tuple(m["n"]), m["m_max"], m["m_min"])
    p = config["plasma"]
    grid = {key: r[key] for key in ("ntheta", "nzeta", "parity") if r[key] is not None}
    rho = mass_density(p["density"] * np.polyval(p["density_profile"][::-1], np.asarray(geo.s)), p["ion_mass"])
    out: dict[str, Any] = {"s": geo.s, "iota": geo.iota, "harmonics": harmonics}
    if r["task"] == "continuum":
        f = continuum(geo, harmonics, rho, **grid)
        center, width = gaps(f)
        out.update(frequencies_hz=f, gap_center_hz=center, gap_width_hz=width)
    elif r["task"] == "eigenmodes":
        if not (np.isfinite(r["target_khz"]) and r["target_khz"] >= 0):  # nan and inf compare False with 0
            raise ValueError(f"[run] target_khz must be finite and positive, or 0 for every mode; got {r['target_khz']}")
        target = 1e3 * r["target_khz"] if r["target_khz"] > 0 else None
        modes = eigenmodes(geo, harmonics, rho, target_hz=target, count=r["count"], **grid)
        out.update(
            mode_s=modes.s,
            frequencies_hz=modes.frequencies_hz[: r["count"]],
            structures=modes.structures[: r["count"]],
            continuum_hz=continuum(geo, harmonics, rho, **grid),
        )
    else:
        raise ValueError("run.task must be 'continuum' or 'eigenmodes'")
    out = {key: np.asarray(value) for key, value in out.items()}
    if save:
        folder = Path(r["output"])
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "results.npz", **out)
        (folder / "case.json").write_text(json.dumps(config, indent=2))
    return out


CONVENTION = "phi = Re sum_j x_j(s) exp(i(m_j theta - n_j zeta - omega t)), Boozer angles, n over the full torus, omega > 0"


def mode_record(geo: Geometry, harmonics: Any, density: Any, modes: Any, path: str | Path | None = None, **grid: Any) -> dict[str, Any]:
    """The travelling modes of :func:`alfvex.eigenmodes` as a record for orbit codes, on the default (both-sign) basis.

    :data:`CONVENTION` holds on the returned harmonics: rows that a block folded from ``(-m, -n)`` are unfolded
    (:func:`alfvex.eigen.travelling`), so ``m`` and ``n`` may be negative. Cosine and sine sector modes (standing waves of a
    stellarator-symmetric self-conjugate family) are refused with ``ValueError`` for now, as are modes with ``omega^2 <= 0``
    or an all-zero structure. Each mode is scaled to ``max |x| = 1`` (volts per unit amplitude) with its largest coefficient
    real and positive, which fixes the origin of ``t``. ``energy`` (J at 1 V) is ``(1/4) int rho |grad phi_c|^2 / B^2 dV`` of
    ``phi_c = sum x exp(i(m theta - n zeta))``, the time-averaged E x B kinetic energy, which sets the amplitude from a target
    energy. A code that writes ``Re sum a exp(i(m theta - n zeta + omega t))`` with ``omega > 0`` takes harmonic ``(-m, -n)``
    with ``a = conj(x)``, or keeps ``(m, n)`` and ``a = x`` with ``-omega`` (for ``Im sum``, multiply ``a`` by ``i``). Ideal
    ``E_par = 0`` with ``delta A = alpha B`` gives ``alpha_h = (m iota - n) x_h / (omega (G + iota I))`` here, the same field as
    the other convention's formula after the map. ``grid`` (``ntheta``, ``nzeta``) must be that of the solve. With ``path``
    the record is also written with :func:`numpy.savez`.
    """
    blocks = spectral_blocks(geo, np.asarray(harmonics, dtype=float))
    check(not any(b.parity in (1, -1) for b in blocks), "mode_record takes travelling modes only: sector modes are not supported yet")
    w2 = np.asarray(modes.omega2)
    check(np.all(np.isfinite(w2) & (w2 > 0)), "mode_record needs omega^2 > 0 for every mode")
    h, x = travelling(geo, harmonics, modes.structures)
    big = jnp.take_along_axis(x.reshape(len(x), -1), jnp.argmax(jnp.abs(x).reshape(len(x), -1), 1)[:, None], 1)[:, 0]
    check(np.all(np.isfinite(np.asarray(big)) & (np.abs(np.asarray(big)) > 0)), "every mode structure must be finite and nonzero")
    x = x * (jnp.conj(big) / jnp.abs(big) ** 2)[:, None, None]
    inertia = global_matrices(geo, h, density, **grid)[1]
    energy = jnp.pi**2 / MU0 * jax.vmap(lambda y: _quad(y[..., None], inertia)[0])(x)
    record = dict(convention=CONVENTION, s=geo.s, m=h[:, 0].astype(int), n=h[:, 1].astype(int), x=x, omega=jnp.sqrt(w2))
    record.update(kind="travelling", energy=energy, converged=modes.status.converged)
    record = {key: np.asarray(value) for key, value in record.items()}
    if path is not None:
        np.savez(path, **record)
    return record


def enable_cache(path: str | Path | None = None) -> str:
    """Persist JAX compilations on disk (``~/.cache/alfvex/jax`` by default) so a later process skips them; returns the directory.

    A cache directory the user already set (``jax_compilation_cache_dir`` or ``JAX_COMPILATION_CACHE_DIR``) is kept unless ``path``
    is given. Not called at import: ``alfvex run`` calls it unless ``--no-cache`` is given.
    """
    current = jax.config.jax_compilation_cache_dir
    if path is None and current:
        return str(current)
    folder = str(Path(path or "~/.cache/alfvex/jax").expanduser())
    jax.config.update("jax_compilation_cache_dir", folder)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)  # the many small op-by-op compiles dominate
    return folder


def main(argv: list[str] | None = None) -> int:
    """``alfvex run case.toml [--plot]`` and ``alfvex plot outputs/case``."""
    parser = argparse.ArgumentParser(prog="alfvex", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traceback", action="store_true", help="show the Python traceback of an input error")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="run a TOML case", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_parser.add_argument("case")
    run_parser.add_argument("--traceback", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    run_parser.add_argument("--plot", action="store_true", help="also write figures")
    run_parser.add_argument("--cache", nargs="?", metavar="DIR", help="persist JAX compilations in DIR (default ~/.cache/alfvex/jax, on)")
    run_parser.add_argument("--no-cache", action="store_true", help="do not persist JAX compilations")
    sub.add_parser("plot", help="plot a results folder").add_argument("folder")
    args = parser.parse_args(argv)
    try:
        return _main(args)
    except (ValueError, OSError) as error:  # bad TOML, key, type, value or grid; missing file
        if args.traceback:
            raise
        parser.exit(2, f"alfvex: error: {error} (--traceback shows where)\n")


def _main(args: argparse.Namespace) -> int:
    if args.command == "run":
        if not args.no_cache:
            enable_cache(args.cache)
        out = run(args.case)
        folder = load(args.case)["run"]["output"]
        print(f"{Path(args.case).name}: {out['frequencies_hz'].shape} frequencies -> {folder}")
    if args.command == "plot" or getattr(args, "plot", False):
        from .plot import plot_results

        for path in plot_results(args.folder if args.command == "plot" else folder):
            print(path)
    return 0
