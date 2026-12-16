"""Boozer-coordinate geometry: readers, the vmex/booz_xform_jax path, and grids.

Harmonics use ``cos(m theta - n zeta)`` / ``sin(m theta - n zeta)`` with arrays
shaped ``(surfaces, modes)``. Stellarator-asymmetric arrays are stored as
zeros when absent, so every geometry has the same pytree structure.
The conventions (flux normalization, handedness, ``n`` versus ``nfp``, units, phase) are
tabulated in ``docs/theory.md``, section 1.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_MODES = ("bmnc", "bmns", "rmnc", "rmns", "zmns", "zmnc", "pmns", "pmnc", "gmnc", "gmns")


@dataclass(frozen=True)
class Geometry:
    """Boozer harmonics on a set of flux surfaces ``s`` (normalized toroidal flux).

    ``G`` and ``I`` are the Boozer covariant components, ``B = G grad(zeta) +
    I grad(theta) + K grad(psi)``, so the Boozer Jacobian is ``(G + iota I) / B^2``
    and the embedding Jacobian ``psi' (G + iota I) / B^2`` (see :func:`jacobian_check`).

    ``stellsym`` (every asymmetric harmonic below ``FACT_TOL = 1e-9`` of the largest harmonic of its symmetric table),
    ``axisymmetric`` (every ``xn != 0`` harmonic of ``|B|``, ``R``, ``Z`` below ``FACT_TOL`` of the largest, the rule of main,
    which tolerates the round-off of a Boozer transform of a tokamak) and
    ``nfp_periodic`` (every ``xn`` a multiple of ``nfp``) are static fields, not arguments. Each construction computes them
    from the arrays it is given when they are concrete, ``from_arrays`` from its inputs before conversion, so also under
    ``jax.jit``; a fact whose arrays are traced is ``None`` (unknown: complex path, every family coupled, full turn) unless
    a constructor states it (``from_arrays(..., axisymmetric=True)``). ``dataclasses.replace`` recomputes them, so traced
    arrays never inherit facts they may break. Under ``jax.jit``, ``grad`` and ``vmap`` they choose the real path, the
    coupled families and the one-period average. ``jax.tree_util.tree_map`` keeps the facts of its first argument: after a
    map that changes the asymmetric harmonics or ``xn``, rebuild with ``dataclasses.replace(geo)`` on the host.
    """

    s: jax.Array
    xm: jax.Array
    xn: jax.Array
    bmnc: jax.Array
    bmns: jax.Array
    rmnc: jax.Array
    rmns: jax.Array
    zmns: jax.Array
    zmnc: jax.Array
    pmns: jax.Array
    pmnc: jax.Array
    gmnc: jax.Array
    gmns: jax.Array
    iota: jax.Array
    G: jax.Array
    I: jax.Array  # noqa: E741 - standard Boozer notation
    nfp: int = 1
    stellsym: bool | None = field(default=None, init=False)
    axisymmetric: bool | None = field(default=None, init=False)
    nfp_periodic: bool | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        _set_facts(self, _facts(lambda name: getattr(self, name), self.nfp))

    @classmethod
    def from_arrays(cls, nfp: int, **arrays: Any) -> Geometry:
        """Build a geometry (traceable), filling missing asymmetric harmonics with zeros. The facts come from the inputs
        before conversion (an absent array is zero); a fact given by keyword (``axisymmetric=True``, ...) holds where they
        are traced and raises ``ValueError`` where concrete arrays contradict it, by the rules of :class:`Geometry`
        (``stellsym=True`` with ``bmns = 1e-16 bmnc`` holds; with ``1e-6 bmnc`` it raises). Where it is trusted under trace,
        :func:`fact_guard` turns the results that depend on it into NaN when the traced arrays break it."""
        stated = {name: bool(arrays.pop(name)) for name in _STATIC[1:] if name in arrays}
        zeros = jnp.zeros_like(jnp.asarray(arrays["bmnc"], dtype=float))
        geo = cls(**{name: jnp.asarray(arrays.get(name, zeros), dtype=float) for name in _ARRAYS}, nfp=int(nfp))
        computed = _facts(arrays.get, int(nfp))
        for name in stated.keys() & computed.keys():
            check(stated[name] == computed[name], f"{name}={stated[name]} contradicts the arrays, which give {computed[name]}")
        return _set_facts(geo, {**stated, **computed})

    def surfaces(self, index: Any) -> Geometry:
        """Return the geometry restricted to the given surface indices."""
        sliced = {name: getattr(self, name)[index] for name in ("s", "iota", "G", "I", *_MODES)}
        return _set_facts(replace(self, **sliced), _known(self))  # slicing keeps every symmetry

    def interpolate(self, s: Any) -> Geometry:
        """Piecewise-linear interpolation in ``s`` onto new surfaces, extrapolated linearly to ``s = 0`` and ``1``.

        Below the first surface, harmonics with ``m > 0`` follow the regular axis behaviour
        ``(s / s_0)^(m/2)`` (``r^m`` with ``r ~ sqrt(s)``) instead of a straight line.
        """
        s = jnp.asarray(s, dtype=float)
        x = jnp.concatenate([jnp.zeros(1), self.s, jnp.ones(1)])
        axis = (s < self.s[0])[:, None] & (self.xm > 0)

        def line(a: jax.Array) -> jax.Array:
            end = lambda i, j, to: a[i] + (to - self.s[i]) * (a[i] - a[j]) / (self.s[i] - self.s[j])  # noqa: E731
            b = jnp.concatenate([end(0, 1, 0.0)[None], a, end(-1, -2, 1.0)[None]])
            if a.ndim == 1:
                return jnp.interp(s, x, b)
            regular = a[0] * (s[:, None] / self.s[0]) ** (0.5 * self.xm)
            return jnp.where(axis, regular, jax.vmap(lambda c: jnp.interp(s, x, c), 1, 1)(b))

        new = replace(self, s=s, **{name: line(getattr(self, name)) for name in ("iota", "G", "I", *_MODES)})
        return _set_facts(new, _known(self))  # interpolation maps zero harmonics to zero and keeps xn

    def full_mesh(self) -> Geometry:
        """Average neighbouring half-mesh surfaces onto the VMEC full mesh, as STELLGAP and AE3D do."""
        return jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), self.surfaces(slice(None, -1)), self.surfaces(slice(1, None)))


def check(ok: Any, message: str) -> None:
    """Raise ``ValueError`` when a host (concrete) condition fails; traced values are not checked."""
    if not isinstance(ok, jax.core.Tracer) and not bool(np.all(ok)):
        raise ValueError(message)


def symmetric(geo: Geometry) -> bool:
    """Whether ``geo`` is stellarator symmetric: every asymmetric harmonic is zero (on the host), or ``geo.stellsym`` (traced).

    Then ``(theta, zeta) -> (-theta, -zeta)`` commutes with the operators, so their matrices in ``exp(i(m theta - n zeta))``
    are real and the eigenproblems are solved in real arithmetic.
    """
    return bool(_fact(geo, "stellsym"))


def axisymmetric(geo: Geometry) -> bool:
    """Whether no harmonic of ``|B|``, ``R`` or ``Z`` depends on the toroidal angle: from the arrays on the host, else
    ``geo.axisymmetric`` (``None``, unknown, counts as not axisymmetric)."""
    return bool(_fact(geo, "axisymmetric"))


def _fact(geo: Geometry, name: str) -> bool | None:
    """A symmetry fact of ``geo``: from its arrays when they are concrete, else the static field (``None`` when unknown)."""
    return _facts(lambda key: getattr(geo, key), geo.nfp).get(name, getattr(geo, name))


def _facts(get: Any, nfp: int) -> dict[str, bool]:
    """The symmetry facts that concrete arrays decide; ``get(name)`` is ``None`` for an absent (zero) array, and a fact
    whose arrays are traced is left out."""

    def host(*names: str) -> list[np.ndarray] | None:
        values = [get(name) for name in names]
        return None if any(isinstance(v, jax.core.Tracer) for v in values) else [np.asarray(v) for v in values if v is not None]

    facts = {}
    tracer = lambda a: isinstance(a, jax.core.Tracer)  # noqa: E731
    zero = lambda a: a is None or (not tracer(a) and not np.any(np.asarray(a)))  # noqa: E731
    if all(zero(get(a)) or not (tracer(get(a)) or tracer(get(b))) for a, b in _PAIRS):  # an absent or zero table needs no partner
        facts["stellsym"] = bool(_breaks("stellsym", lambda k: None if k in dict(_PAIRS) and zero(get(k)) else get(k), np) <= 0)
    if (xn := host("xn")) is not None:
        facts["nfp_periodic"] = not np.any(xn[0] % nfp)
    if xn is not None and host("bmnc", "bmns", "rmnc", "rmns", "zmns", "zmnc") is not None:
        facts["axisymmetric"] = bool(_breaks("axisymmetric", get, np) <= 0)
    return facts


FACT_TOL = 1e-9
_PAIRS = (("bmns", "bmnc"), ("rmns", "rmnc"), ("zmnc", "zmns"), ("pmnc", "pmns"), ("gmns", "gmnc"))  # (asymmetric, symmetric)


def _breaks(name: str, get: Any, xp: Any) -> Any:
    """Positive when the arrays break the fact ``name`` by more than ``FACT_TOL`` (``xp`` is ``np`` or ``jnp``). A table whose
    symmetric part is tiny or absent (``pmns`` absent, say) makes any rounding in its asymmetric part break the fact: a false
    rejection (NaN under :func:`fact_guard`), never a silent wrong number."""
    top = lambda a: xp.max(xp.abs(xp.asarray(a, dtype=float)), initial=0.0)  # noqa: E731
    pairs = [(get(a), get(b)) for a, b in _PAIRS] if name == "stellsym" else None
    if pairs is not None:
        return xp.max(xp.stack([top(a) - FACT_TOL * top(0.0 if b is None else b) for a, b in pairs if a is not None] or [-1.0]))
    spectra = [a for a in (get(k) for k in ("bmnc", "bmns", "rmnc", "rmns", "zmns", "zmnc")) if a is not None]
    toroidal = xp.asarray(get("xn"), dtype=float) != 0
    worst = lambda f: xp.max(xp.stack([top(f(a)) for a in spectra]))  # noqa: E731
    return worst(lambda a: xp.where(toroidal, a, 0.0)) - FACT_TOL * worst(lambda a: a)


def fact_guard(geo: Geometry) -> jax.Array | None:
    """``None`` when every fact of ``geo`` that is ``True`` was computed from concrete arrays; else a scalar, 1 where the
    traced arrays satisfy the stated facts within ``FACT_TOL`` and NaN where they do not, by which the results that used the
    facts are multiplied: a wrongly stated fact gives a rejected (NaN) evaluation, value and derivative, not a silent error."""
    get = lambda key: getattr(geo, key)  # noqa: E731
    stated = [n for n in ("stellsym", "axisymmetric") if getattr(geo, n) and n not in _facts(get, geo.nfp)]
    if not stated:
        return None
    return jnp.where(jnp.max(jnp.stack([_breaks(n, get, jnp) for n in stated])) <= 0, 1.0, jnp.nan)


def _known(geo: Geometry) -> dict[str, bool]:
    """The facts of ``geo`` that are not ``None``."""
    return {name: getattr(geo, name) for name in _STATIC[1:] if getattr(geo, name) is not None}


def _set_facts(geo: Geometry, facts: dict[str, bool]) -> Geometry:
    """Fill the facts of ``geo`` that its own arrays left unknown."""
    for name, value in facts.items():
        if getattr(geo, name) is None:
            object.__setattr__(geo, name, bool(value))
    return geo


def _unflatten(static: tuple, arrays: tuple) -> Geometry:
    # leaves may be tracers, cotangents or placeholders: keep the facts of the tree structure, skip __post_init__
    geo = object.__new__(Geometry)
    for name, value in zip((*_ARRAYS, *_STATIC), (*arrays, *static), strict=True):
        object.__setattr__(geo, name, value)
    return geo


_ARRAYS = ("s", "xm", "xn", *_MODES, "iota", "G", "I")
_STATIC = ("nfp", "stellsym", "axisymmetric", "nfp_periodic")
jax.tree_util.register_pytree_with_keys(
    Geometry,
    lambda g: ([(jax.tree_util.GetAttrKey(k), getattr(g, k)) for k in _ARRAYS], tuple(getattr(g, k) for k in _STATIC)),
    _unflatten,
    lambda g: ([getattr(g, k) for k in _ARRAYS], tuple(getattr(g, k) for k in _STATIC)),
)


class SurfaceGrid(NamedTuple):
    """Field and metric sampled on a tensor Boozer grid, shape ``(surfaces, theta, zeta)``.

    ``dB`` stacks ``(d_s, d_theta, d_zeta) |B|`` on a last axis, ``sqrt_g`` is the
    embedding Jacobian of ``(s, theta, zeta)`` and ``metric`` the contravariant
    tensor ``g^ij = grad(u^i) . grad(u^j)``, shape ``(..., 3, 3)``.
    """

    theta: jax.Array
    zeta: jax.Array
    B: jax.Array
    jacobian: jax.Array
    grad_s2: jax.Array
    dB: jax.Array
    sqrt_g: jax.Array
    metric: jax.Array


def read_boozmn(path: str | Path) -> Geometry:
    """Read a BOOZ_XFORM ``boozmn`` netCDF file.

    Warns when the coefficients end before the outer half surface (``jlist`` stops below ``ns_b``): a code that averages
    neighbouring half surfaces onto the full mesh then has no data for the edge (STELLGAP's metric builder averages with zeros).
    """
    from netCDF4 import Dataset

    with Dataset(Path(path).expanduser(), "r") as ds:
        var = ds.variables
        arrays = {name: _surface_major(var[f"{name}_b"]) for name in _MODES if f"{name}_b" in var}
        if "gmn_b" in var:
            arrays["gmnc"] = _surface_major(var["gmn_b"])
        rows = arrays["bmnc"].shape[0]  # without jlist, every half surface 2..ns, booz_xform numbering
        jlist = np.asarray(var["jlist"][:], dtype=int) if "jlist" in var else np.arange(2, rows + 2)
        ns = float(np.asarray(var["ns_b"][...])) if "ns_b" in var else float(jlist.max())
        if jlist.max() < ns:
            warnings.warn(
                f"{Path(path).name}: the outer half surface {ns:g} is not in the file (its coefficients stop at {jlist.max()}),"
                " so quantities there are not available from it",
                stacklevel=2,
            )
        profile = lambda name: np.asarray(var[name][:], dtype=float)[jlist - 1]  # noqa: E731
        nfp = int(np.asarray(var["nfp_b"][...])) if "nfp_b" in var else 1
        return Geometry.from_arrays(
            nfp,
            s=(jlist - 1.5) / (ns - 1.0),  # half-mesh row j; booz_xform writes jlist = surface index + 2
            xm=np.asarray(var["ixm_b"][:], dtype=float),
            xn=np.asarray(var["ixn_b"][:], dtype=float),
            iota=profile("iota_b"),
            G=profile("bvco_b"),
            I=profile("buco_b"),
            **arrays,
        )


def _surface_major(variable: Any) -> np.ndarray:
    """``(surfaces, modes)`` from a netCDF variable, using its named dimensions rather than its shape."""
    array = np.asarray(variable[:], dtype=float)
    return array.T if variable.dimensions[0] == "mn_modes" else array


def from_booz_xform(output: dict[str, Any], s: Any, nfp: int, **facts: bool) -> Geometry:
    """Convert a ``booz_xform_jax`` output or a ``vmex.core.omnigenity.boozer_spectrum_state`` dictionary (traceable).

    ``facts`` (``stellsym``, ``axisymmetric``, ``nfp_periodic``) state what traced arrays cannot show, for example
    ``stellsym=True`` for the all-zero traced ``bmns_b`` of a symmetric vmex state; see :class:`Geometry`."""
    arrays = {name: output[f"{name}_b"] for name in _MODES if f"{name}_b" in output}
    if "gmnc" not in arrays and "gmn_b" in output:
        arrays["gmnc"] = output["gmn_b"]
    return Geometry.from_arrays(
        nfp,
        s=s,
        xm=output.get("ixm_b", output.get("xm_b")),
        xn=output.get("ixn_b", output.get("xn_b")),
        iota=output["iota_b"],
        G=output["bvco_b"] if "bvco_b" in output else output["G_b"],
        I=output["buco_b"] if "buco_b" in output else output["I_b"],
        **arrays,
        **facts,
    )


def from_wout(wout: Any, *, mboz: int = 8, nboz: int = 8, surfaces: tuple[float, ...] = (0.25, 0.5, 0.75)) -> Geometry:
    """Run ``booz_xform_jax`` on a VMEC ``wout`` path or in-memory ``wout`` object."""
    from booz_xform_jax import Booz_xform

    transform = Booz_xform()
    if isinstance(wout, (str, Path)):
        transform.read_wout(str(Path(wout).expanduser()))
    else:
        transform.read_wout_data(wout)
    transform.mboz, transform.nboz = int(mboz), int(nboz)
    transform.compute_surfs = []
    transform.register_surfaces([float(x) for x in surfaces])
    output = transform.run_jax(jit=False)
    s = np.asarray(transform.s_in)[transform.compute_surfs]
    return from_booz_xform(output, s, int(transform.nfp))


def from_vmec_input(path: str | Path, *, ns: int | None = None, ftol: float = 1e-12, max_iter: int = 5000, **booz: Any) -> Geometry:
    """Solve a fixed-boundary VMEC input with ``vmex`` and transform it.

    ``ns=None`` runs the input's own ``NS_ARRAY`` ladder; an integer runs one stage
    at ``ns`` surfaces to ``ftol`` within ``max_iter`` iterations.
    """
    import vmex

    inp = vmex.VmecInput.from_file(str(Path(path).expanduser()))
    result = vmex.solve_multigrid(inp) if ns is None else vmex.solve_multigrid(inp, [ns], [ftol], [max_iter])
    return from_wout(vmex.wout_from_result(inp, result), **booz)


def circular_torus(
    *,
    s: Any = None,
    major_radius: float = 5.5,
    minor_radius: float = 1.0,
    B0: float = 2.7,
    iota: Any = 0.4,
    epsilon_B: float = 0.0,
    nfp: int = 1,
    pressure: Any = None,
    current: bool = False,
) -> Geometry:
    """Concentric circular tokamak in Boozer form, to first order in ``eps = epsilon_B sqrt(s)``.

    ``|B| = B0 (1 - eps cos(theta))`` and the surfaces are circles of radius
    ``r = a sqrt(s)`` in the geometric angle ``theta + eps sin(theta)``, which makes
    ``sqrt(g) ~ 1/B^2``. ``epsilon_B = a/R0`` is the ad hoc equilibrium of
    Könies et al. (2018, appendix); ``epsilon_B = 0`` gives a uniform field, for
    which the continuum is ``k_par v_A`` exactly. Surfaces default to the
    midpoints of 24 equal intervals of ``s``.

    ``current=True`` adds the toroidal current of the ``iota`` profile, ``I = iota s a^2 B0 / R0``
    (leading order in ``a/R0``); ``pressure`` (polynomial coefficients in ``s``, Pa) also sets it and
    lowers ``G`` so that ``G' + iota I' = -mu0 p' R0 / B0`` (Boozer radial force balance).
    """
    s = (jnp.arange(24) + 0.5) / 24 if s is None else jnp.asarray(s, dtype=float)
    xm, xn = jnp.array([0.0, 1.0, 2.0]), jnp.zeros(3)
    root = jnp.sqrt(s)
    zero = jnp.zeros_like(s)
    G = jnp.full_like(s, B0 * major_radius)
    iota = jnp.broadcast_to(jnp.asarray(iota, dtype=float), s.shape)
    I = zero  # noqa: E741
    if current or pressure is not None:
        c = jnp.asarray([0.0] if pressure is None else pressure, dtype=float)
        I = iota * s * minor_radius**2 * B0 / major_radius  # noqa: E741
        x, i = jnp.concatenate([jnp.zeros(1), s * iota]), jnp.concatenate([iota[:1], iota])
        G = G - jnp.cumsum(0.5 * (i[1:] + i[:-1]) * jnp.diff(x)) * minor_radius**2 * B0 / major_radius
        G = G - 4e-7 * jnp.pi * major_radius * (jnp.polyval(c[::-1], s) - c[0]) / B0
    bmnc = jnp.stack([jnp.full_like(s, B0), -B0 * epsilon_B * root, zero], axis=1)
    # Boozer Jacobian (G + iota I)/B^2, expanded to first order in epsilon_B (I = 0 unless current or pressure set it).
    D = G + iota * I
    gmnc = jnp.stack([D / B0**2, 2.0 * D * epsilon_B * root / B0**2, zero], axis=1)
    shift = 0.5 * minor_radius * epsilon_B * s  # r cos(theta + eps sin) ~ r cos - r eps (1 - cos 2 theta) / 2
    return Geometry.from_arrays(
        nfp,
        axisymmetric=True,
        nfp_periodic=True,
        s=s,
        xm=xm,
        xn=xn,
        bmnc=bmnc,
        gmnc=gmnc,
        rmnc=jnp.stack([major_radius - shift, minor_radius * root, shift], axis=1),
        zmns=jnp.stack([zero, minor_radius * root, shift], axis=1),
        iota=iota,
        G=G,
        I=I,
    )


def synthesize(cos: Any, sin: Any, xm: Any, xn: Any, theta: Any, zeta: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate ``sum c cos(m t - n z) + s sin(m t - n z)`` and its exact angle derivatives."""
    phase = theta[..., None] * xm - zeta[..., None] * xn
    c, s_ = jnp.cos(phase), jnp.sin(phase)
    f = jnp.einsum("...m,tzm->...tz", cos, c) + jnp.einsum("...m,tzm->...tz", sin, s_)
    ft = jnp.einsum("...m,tzm->...tz", sin * xm, c) - jnp.einsum("...m,tzm->...tz", cos * xm, s_)
    fz = jnp.einsum("...m,tzm->...tz", cos * xn, s_) - jnp.einsum("...m,tzm->...tz", sin * xn, c)
    return f, ft, fz


def surface_grid(geo: Geometry, ntheta: int = 32, nzeta: int = 32, period: int = 1) -> SurfaceGrid:
    """Sample ``|B|``, its derivatives, the Boozer Jacobian and the metric on every surface.

    The covariant basis ``r_s, r_theta, r_zeta`` comes from the cylindrical
    embedding ``(R, phi = zeta + p, Z)``; ``g^ij`` is the inverse of
    ``g_ij = r_i . r_j``. Radial derivatives of the harmonics use second-order
    finite differences in ``s``. Compiled once per geometry shape and grid size.
    ``zeta`` covers one toroidal turn with ``nzeta`` points, or with ``period`` (a divisor of ``nzeta``) only its first
    ``nzeta / period`` points: the same averages for integrands of period ``2 pi / period`` (``field_period``).
    """
    check(jnp.all(jnp.diff(geo.s) > 0) & (geo.s.shape[0] >= 3), "geometry.s must be increasing with at least 3 surfaces")
    grid = _surface_grid(geo, ntheta, nzeta, period)
    check(jnp.all(grid.B > 0), "|B| must be positive on every surface")
    return grid


def field_period(geo: Geometry, nzeta: int) -> int:
    """``nfp`` when ``nzeta`` points over a turn are ``nfp`` copies of one field period, else 1.

    Every ``xn`` must be a multiple of ``nfp``, else ``ValueError``: read from the arrays on the host and from the static
    ``geo.nfp_periodic`` when ``xn`` is traced; a traced geometry whose fact is unknown (``None``) gets the full turn (1).
    """
    periodic = _fact(geo, "nfp_periodic")
    check(periodic is not False, f"every toroidal number xn must be a multiple of nfp={geo.nfp}")
    return geo.nfp if periodic and nzeta % geo.nfp == 0 else 1


@partial(jax.jit, static_argnums=(1, 2, 3))
def _surface_grid(geo: Geometry, ntheta: int, nzeta: int, period: int) -> SurfaceGrid:
    # uniform periodic grid; zeta covers one full toroidal turn, or its first sector of 2 pi / period
    theta, zeta = jnp.meshgrid(2 * jnp.pi * jnp.arange(ntheta) / ntheta, 2 * jnp.pi * jnp.arange(nzeta // period) / nzeta, indexing="ij")
    ds = lambda a: _d_ds(a, geo.s)
    B, Bt, Bz = synthesize(geo.bmnc, geo.bmns, geo.xm, geo.xn, theta, zeta)
    Bs = synthesize(ds(geo.bmnc), ds(geo.bmns), geo.xm, geo.xn, theta, zeta)[0]
    jac = synthesize(geo.gmnc, geo.gmns, geo.xm, geo.xn, theta, zeta)[0]
    R, Rt, Rz = synthesize(geo.rmnc, geo.rmns, geo.xm, geo.xn, theta, zeta)
    _, Zt, Zz = synthesize(geo.zmnc, geo.zmns, geo.xm, geo.xn, theta, zeta)
    p, pt, pz = synthesize(geo.pmnc, geo.pmns, geo.xm, geo.xn, theta, zeta)
    Rs = synthesize(ds(geo.rmnc), ds(geo.rmns), geo.xm, geo.xn, theta, zeta)[0]
    Zs = synthesize(ds(geo.zmnc), ds(geo.zmns), geo.xm, geo.xn, theta, zeta)[0]
    ps = synthesize(ds(geo.pmnc), ds(geo.pmns), geo.xm, geo.xn, theta, zeta)[0]
    phi = zeta + p
    cp, sp = jnp.cos(phi), jnp.sin(phi)

    def cart(dR: jax.Array, dphi: jax.Array, dZ: jax.Array) -> jax.Array:
        return jnp.stack([dR * cp - R * sp * dphi, dR * sp + R * cp * dphi, dZ], axis=-1)

    basis = jnp.stack([cart(Rs, ps, Zs), cart(Rt, pt, Zt), cart(Rz, 1.0 + pz, Zz)], axis=-2)
    sqrt_g = jnp.linalg.det(basis)
    metric = jnp.linalg.inv(basis @ jnp.swapaxes(basis, -1, -2))
    dB = jnp.stack([Bs, Bt, Bz], axis=-1)
    return SurfaceGrid(theta=theta, zeta=zeta, B=B, jacobian=jac, grad_s2=metric[..., 0, 0], dB=dB, sqrt_g=sqrt_g, metric=metric)


def jacobian_check(geo: Geometry, ntheta: int = 32, nzeta: int = 32) -> tuple[jax.Array, jax.Array]:
    """Embedding Jacobian against the Boozer identity ``|sqrt g| = psi' (G + iota I) / B^2``, per surface.

    ``psi' = Phi_edge / 2 pi`` is the toroidal flux over ``2 pi`` per unit ``s``. Returns its surface mean (from the
    embedding ``r(s, theta, zeta)``) and the relative angular standard deviation, which is 0 when the embedding and the
    identity agree; compare the mean with the flux normalization of the equilibrium (``PHIEDGE / 2 pi`` for VMEC).
    """
    g = surface_grid(geo, ntheta, nzeta)
    psi = jnp.abs(g.sqrt_g) * g.B**2 / (geo.G + geo.iota * geo.I)[:, None, None]
    mean = psi.mean((1, 2))
    return mean, psi.std((1, 2)) / mean


def _d_ds(a: jax.Array, s: jax.Array) -> jax.Array:
    """Radial derivative along axis 0 on a nonuniform grid: three-point Lagrange weights, second order including the ends."""

    def d(x: jax.Array, i: jax.Array) -> jax.Array:  # derivative at x of the parabola through nodes i, i+1, i+2
        x0, x1, x2 = s[i], s[i + 1], s[i + 2]
        w = (
            (2 * x - x1 - x2) / ((x0 - x1) * (x0 - x2)),
            (2 * x - x0 - x2) / ((x1 - x0) * (x1 - x2)),
            (2 * x - x0 - x1) / ((x2 - x0) * (x2 - x1)),
        )
        return sum(wk.reshape(-1, *[1] * (a.ndim - 1)) * a[i + k] for k, wk in enumerate(w))

    inner = jnp.arange(s.shape[0] - 2)
    return jnp.concatenate([d(s[:1], inner[:1]), d(s[1:-1], inner), d(s[-1:], inner[-1:])])
