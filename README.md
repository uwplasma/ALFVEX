# ALFVEX

[![PyPI](https://img.shields.io/pypi/v/alfvex.svg)](https://pypi.org/project/alfvex/)
[![Tests](https://github.com/uwplasma/ALFVEX/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/uwplasma/ALFVEX/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/alfvex/badge/?version=latest)](https://alfvex.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/uwplasma/ALFVEX/blob/main/LICENSE)

ALFVEX computes the shear-Alfvén continuum and the global Alfvén eigenmodes of stellarators and tokamaks, the linear drive of
those modes by energetic ions, and the derivatives of all three. It is written in JAX for two uses: a checked Alfvén spectrum
from a VMEC or BOOZ_XFORM equilibrium in a few seconds, and an Alfvén-eigenmode term inside a stellarator optimization, where
[VMEX](https://github.com/uwplasma/VMEX) carries the gradient back to the plasma boundary. The continuum follows STELLGAP
([Spong et al. 2003](https://doi.org/10.1063/1.1590316)), the global modes the reduced ideal-MHD weak form of AE3D
([Spong et al. 2010](https://doi.org/10.1063/1.3313818)), and both are compared with those codes below.

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_tae.webp" width="830" alt="Continuum of the n = 6 family with the TAE gap and the global TAE at 64.6 kHz, the radial harmonics of the mode, and the mode in the poloidal plane">
</p>

*The ITPA TAE of [Könies et al. (2018)](https://doi.org/10.1088/1741-4326/aae4e6), drawn by the quick start below: the n = 6
continuum coloured by the dominant poloidal number with the TAE gap shaded, the global TAE at 64.6 kHz and its (10, 6) and
(11, 6) harmonics, and the mode in the poloidal plane.*

## Install

```console
pip install alfvex
pip install "alfvex[vmex]"   # VMEC solves and boundary gradients (Python 3.11 or newer)
pip install "alfvex[plot]"   # matplotlib, for figures
```

ALFVEX needs Python 3.10 or newer, JAX 0.4.38 or newer and [SOLVAX](https://github.com/uwplasma/SOLVAX) 0.36 or newer, and
switches JAX to float64 on import. Versions up to 1.2.1 were published as `fax`; from 2.0.0 the package and the import are
`alfvex` (the PyPI package `fax` is unrelated). From a clone, `pip install -e ".[dev,vmex]"` installs the development version.

## Quick start

From Python, with no data file:

```python
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200  # radial nodes in normalized toroidal flux
geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
harmonics = alfvex.mode_family(6, 16, 5)  # n = 6, m = 5..16
rho = alfvex.mass_density(2e19, 1.00727647)  # hydrogen at 2e19 m^-3, in kg/m^3
out = alfvex.summary(geo, harmonics, rho, ions=(2e19, 1.00727647), ntheta=32, nzeta=4)
print(out["gaps"][0]["type"], out["mode"]["frequency_khz"])  # TAE 64.63
alfvex.plot_summary(out, "summary.png")  # the figure above
```

From the command line, in a clone of the repository:

```console
alfvex run examples/ctok_eigenmodes.toml --plot
```

The TOML case reads the STELLGAP/AE3D CTOK test tokamak from `tests/data/boozmn_ctok.nc` and writes `results.npz`,
`case.json`, `continuum.png` and `modes.png` to `outputs/ctok_eigenmodes`: the n = 2 continuum and the six global modes nearest
384 kHz (379.0 to 392.4 kHz). `alfvex plot outputs/ctok_eigenmodes` redraws an existing folder. The case format is in the
[TOML reference](https://alfvex.readthedocs.io/en/latest/getting-started.html#toml-reference).

## Shear-Alfvén continuum

On each flux surface the continuum is the generalized eigenvalue problem of the surface-averaged field-line bending and inertia
matrices of a set of Fourier harmonics (m, n) in Boozer coordinates. The Boozer spectrum of |B| couples the harmonics and opens
the toroidicity (TAE), ellipticity (EAE), mirror (MAE) and helical (HAE) gaps
([Kolesnichenko et al. 2001](https://doi.org/10.1063/1.1339228)); `pressure=` adds the coupling to sound waves and the BAE gaps.

```python
import alfvex

geo = alfvex.read_boozmn("tests/data/boozmn_ctok.nc")  # a BOOZ_XFORM file
f_hz = alfvex.continuum(geo, alfvex.mode_family(2, 12), alfvex.mass_density(1e19, 2.0))  # (surfaces, branches), sorted
print(f_hz.shape)  # (99, 13): 99 surfaces, 13 branches
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_continuum.webp" width="830" alt="ALFVEX continuum points over STELLGAP circles for the CTOK tokamak and for the precise-QA stellarator of Knyazev et al.">
</p>

ALFVEX (dots) and STELLGAP (circles). Left: CTOK, 13 branches on 97 surfaces, relative difference 4.2e-3 on average and 7.0e-3
at most. Right: the precise quasi-axisymmetric stellarator of [Knyazev et al. (2026)](https://doi.org/10.48550/arXiv.2603.03118),
162 branches on 98 surfaces, 1.6e-3 on average in STELLGAP's cosine basis.

## Global eigenmodes

The global modes solve the AE3D weak form on radial finite elements: a block-tridiagonal pencil F y = ω² G y with one block per
radial node. With `target_hz`, a shift-invert iteration from SOLVAX returns the `count` modes nearest the target, with a `Status`
(converged, residual, separation); without it, a dense solve returns every mode. The operator is low-β reduced ideal MHD without
sound, so it holds TAE, EAE, MAE and HAE gap modes and continuum modes, but no BAE. `alfvex.classify_modes` tells isolated gap
modes from continuum-like ones by refining the radial grid.

```python
import alfvex

geo = alfvex.read_boozmn("tests/data/boozmn_ctok.nc")
modes = alfvex.eigenmodes(geo, alfvex.mode_family(2, 12), alfvex.mass_density(1e19, 2.0), target_hz=384e3, count=6, ntheta=32, nzeta=4)
print(modes.frequencies_hz / 1e3, bool(modes.status.converged))  # 379.0 ... 392.4 True
print(modes.structures.shape)  # (modes, radial nodes, harmonics)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_eigenmodes.webp" width="830" alt="CTOK continuum with the ALFVEX global modes matched to the seven AE3D modes, and the harmonics of the 388 kHz mode against AE3D's 384 kHz eigenvector">
</p>

Left: the ALFVEX modes that best match AE3D's seven CTOK modes (bars over the radii where each mode holds its energy) and the
AE3D frequencies (triangles), on AE3D's 99-point grid. Six agree within 0.19 to 1.35%; AE3D's TAE at 337.9 kHz is not
reproduced (see [Benchmarks](#benchmarks-and-validation)). Right: the dominant harmonics of the 388.2 kHz mode (solid) and of
AE3D's 384.1 kHz eigenvector (dashed).

## Equilibria

`read_boozmn` reads a BOOZ_XFORM file, `from_wout` transforms a VMEC `wout` file with
[booz_xform_jax](https://github.com/uwplasma/booz_xform_jax), `from_vmec_input` solves a VMEC input with VMEX first, and
`circular_torus` builds the analytic large-aspect-ratio torus used for the Könies benchmark. All return the same `Geometry`,
a JAX pytree that `Geometry.interpolate` moves to other radial nodes.

```python
import numpy as np
import alfvex

geo = alfvex.from_vmec_input("examples/data/input.LandremanPaul2021_QA_lowres", ns=16, surfaces=tuple(np.linspace(0.1, 0.9, 9)))
f_hz = alfvex.continuum(geo, alfvex.mode_family((1, -1, 3), 6), 3.4e-8)  # the n = 1 family of a two-period device
print(geo.nfp, float(geo.iota[0]), f_hz.shape)  # 2 0.4217 (9, 40)
```

This needs the `vmex` extra. `alfvex run examples/qa_continuum.toml` runs the same chain from a TOML case, for the
precise-QA boundary of [Landreman and Paul (2022)](https://doi.org/10.1103/PhysRevLett.128.035001).

## Plots

`alfvex run case.toml --plot` and `alfvex plot <folder>` draw the continuum and, for eigenmode runs, the radial harmonics of
the first four modes. `alfvex.summary` finds the local gaps of each coupled mode family (type, frequency band and radial range)
and the gap mode inside one, if any, and `alfvex.plot_summary` draws it as the three panels at the top of this page. The same
summary is what `vmex --alfven` prints and plots.

## Energetic-ion drive

`alfvex.growth_rate` returns the linear growth rate of a fixed mode driven by passing energetic ions, in the zero-orbit-width
limit, for a Maxwellian or a slowing-down distribution; `alfvex.ion_landau_damping` returns the bulk-ion Landau damping. The
drive is perturbative: it holds while γ/ω is small, which in the Könies case is up to about 200 keV.

```python
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200
r = jnp.sqrt(s)
geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
mode = jnp.exp(-(((r - 0.5) / 0.0425) ** 2) / 2)  # model TAE at q = 1.75, harmonics (10, 6) and (11, 6)
c0, c1, c2, c3 = 0.49123, 0.298228, 0.198739, 0.521298
ions = alfvex.FastIons(1.44131e17 * c3 * jnp.exp(-(c2 / c1) * jnp.tanh((r - c0) / c2)), temperature_ev=200e3)  # eq. 1 of the paper
rho = alfvex.mass_density(2e19, 1.00727647)
gamma = alfvex.growth_rate(4.0e5, jnp.stack([mode, mode], 1), geo, ((10, 6), (11, 6)), ions, rho, helical=0, nzeta=1)
print(gamma)  # 1.639e4 1/s, gamma/omega = 4%
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_drive.webp" width="600" alt="Growth rate of the Könies TAE against fast-ion temperature, ALFVEX against the CAS3D-K zero-orbit-width points">
</p>

The ALFVEX curve is about 0.6 of the CAS3D-K zero-orbit-width points of Könies et al. (2018) at 82 to 191 keV. ALFVEX counts
passing ions only, the paper does not say whether that curve includes trapped ones, and the ratio is unexplained, so the
comparison is not a validation. `examples/koenies_tae_drive.py` draws this figure.

## Derivatives and optimization

The continuum, eigenmode and drive functions are JAX functions; `summary` and the plots run on the host. Eigenvalues are
differentiated by the Hellmann–Feynman rule through the SOLVAX solve, the drive by automatic differentiation, and the VMEC
boundary through the implicit adjoint of VMEX. Frequencies and their derivatives are NaN when the solve did not converge or the
selection splits a degenerate set, so an optimizer cannot follow a wrong gradient.

```python
import jax
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200
geo = alfvex.circular_torus(s=s, major_radius=10.0, minor_radius=1.0, B0=3.0, iota=1 / (1.71 + 0.16 * s), epsilon_B=0.1)
harmonics, rho = alfvex.mode_family(6, 16, 5), alfvex.mass_density(2e19, 1.00727647)
tae_hz = lambda rho: alfvex.frequency_hz(geo, harmonics, rho, 2, 3, target_hz=6.46e4, count=3, ntheta=32, nzeta=4)
print(jax.grad(tae_hz)(rho), -tae_hz(rho) / (2 * rho))  # equal: f scales as rho^(-1/2)
```

With the `vmex` extra, `prepare_design` sets up the chain from VMEC boundary coefficients to frequencies:

```python
import jax
import jax.numpy as jnp
import alfvex

deck = "examples/data/input.LandremanPaul2021_QA_lowres"
options = dict(mboz=6, nboz=6, ntheta=24, nzeta=24, target_hz=103e3, count=2)  # Boozer and angle grids, the two modes nearest 103 kHz
design = alfvex.prepare_design(deck, harmonics=alfvex.mode_family((1, -1, 3), 5), density=3.4e-8, parameters=("rc11", "zs11"), **options)
lowest = lambda p: alfvex.design_frequencies(p, design, 2)[0][0]  # lowest of the two n = 1 gap modes, Hz
print(lowest(jnp.zeros(2)), jax.grad(lowest)(jnp.zeros(2)))  # 1.0313e5 Hz, [3.12e6 -2.93e6] Hz/m
```

The objectives `window_risk` (modes out of a frequency window), `continuum_cost` (the gap-width cost of
[Paul et al. 2025](https://doi.org/10.1017/S0022377825100524)), `gap_closure` and `drive_risk` are smooth and can sit next to
quasisymmetry in a least-squares problem. `examples/optimize_alfven.py` pushes the two n = 1 modes of the precise QA nearest
103 kHz out of a frequency window at fixed quasisymmetry and aspect ratio, with SciPy's `least_squares` and the exact Jacobian.
Its default three-evaluation run lowers the two modes by 0.864 and 0.976 kHz; the first-order prediction of the adjoint, J δp,
is 0.861 and 0.974 kHz.

## GPU

ALFVEX runs on any JAX backend without code changes. Install the JAX wheel for the accelerator after ALFVEX, for example
`pip install -U "jax[cuda12]"`, and set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on a shared GPU. A CUDA 12 job runs
`pytest -m gpu` on main and nightly. GPU timings have not been measured.

## Benchmarks and validation

| Comparison | Reference | ALFVEX | Test |
|---|---|---|---|
| CTOK continuum, 13 branches on 97 surfaces | STELLGAP ([Spong et al. 2003](https://doi.org/10.1063/1.1590316)) | relative difference 4.2e-3 mean, 7.0e-3 max | `test_stellgap_ctok_parity` |
| Precise-QA continuum, 162 branches on 98 surfaces | STELLGAP run of [Knyazev et al. (2026)](https://doi.org/10.48550/arXiv.2603.03118) | 1.6e-3 mean (cosine basis), 3.0e-3 (single-sign basis) | `test_regression_stellgap_continuum_on_all_surfaces` |
| CTOK global modes | AE3D ([Spong et al. 2010](https://doi.org/10.1063/1.3313818)), 7 modes | 6 within 0.19–1.35% in frequency, 4 of them also in shape; the 337.9 kHz TAE not reproduced | `test_ae3d_ctok_parity` |
| ITPA TAE, n = 6 | CAS3D 4.01e5 rad/s, GYGLES 4.13e5 rad/s ([Könies et al. 2018](https://doi.org/10.1088/1741-4326/aae4e6)) | 4.061e5 rad/s, changing by 1e-4 from 100 to 400 radial nodes | `test_konies_tae_frequency_and_convergence` |
| ITPA TAE drive, 100/200/300/400 keV | regression of this code | 4.29/16.39/32.72/64.50 ×10³ s⁻¹ | `test_koenies_2018_tae_growth_rates` |
| Drive at 82–191 keV | CAS3D-K zero-orbit-width curve (Könies et al. 2018) | ratio 0.585–0.605, unexplained | `test_zow_curve_is_bracketed_by_the_passing_only_drive` |
| Uniform field | ω = \|n − mι\| v_A / R | 1e-9 | `test_uniform_field_continuum_is_k_parallel_v_alfven` |
| Maxwellian drive at weak toroidicity | closed-form Fu–Van Dam scaling ([Fu and Van Dam 1989](https://doi.org/10.1063/1.859057)) | 1e-3 | `test_fu_van_dam_maxwellian_scaling` |
| Eigenvalue gradients, shift-invert and dense | central finite differences | 1e-5 | `test_shift_invert_matches_dense_and_gradients_match_finite_differences` |
| Drive gradients | central finite differences | 1e-5 | `test_gradients_match_finite_differences` |

The AE3D CTOK TAE and the precise-QA global mode at 30.3 kHz are open: on identical input, three ι′ terms of AE3D's bending
blocks differ from the energy functional that ALFVEX assembles, and a real-space quadrature of that energy agrees with ALFVEX to
0.13–0.30% and with AE3D to 1.8–37%. The [validation page](https://alfvex.readthedocs.io/en/latest/validation.html) has every gate,
the block-by-block comparison and the list of what is not done.

## Performance

`examples/benchmark.py` solves one assembled pencil three ways and checks every answer before timing it: the targeted
shift-invert solve, ALFVEX's dense solve of every mode, and `scipy.linalg.eigh` as the reference. Warm times are medians of three
calls; the gradient is `jax.grad` of the mean frequency of the requested modes with respect to every geometry array.

| Case (radial nodes, harmonics, modes) | `scipy.linalg.eigh` | dense, all modes | targeted | targeted gradient |
|---|---|---|---|---|
| CTOK, n = 2 (98, 13, 6) | 0.19 s | 0.25 s | 0.026 s | 0.044 s |
| Könies TAE (200, 12, 3) | 1.73 s | 1.54 s | 0.039 s | 0.060 s |

Measured on an Apple M3 Max laptop (14 cores), CPU only, float64, one BLAS thread, JAX 0.12.1 and SOLVAX 0.36.2. The machine
was shared (one-minute load 6.6 to 13.7 during the runs), so differences below about 40% are not significant. Compilation adds
2.4 to 4.5 s to the first call. Every method reaches a relative residual of 1e-10 or less, and the targeted eigenvalues agree
with `scipy.linalg.eigh` to 1e-14. The dense cost grows as (NH)³; the
[validation page](https://alfvex.readthedocs.io/en/latest/validation.html#performance) has the scaling sweeps.

## Running the examples

Each example is a flat script with its settings at the top and a `RESEARCH = False` switch: the default is a fast run, `True`
selects finer settings and extra analysis. Run them from the repository root; the times are those of the laptop above,
compilation included.

| Script | Needs | Shows | Time |
|---|---|---|---|
| `examples/quickstart.py` | nothing | continuum, gaps, the ITPA TAE with its solver status, and a gradient | 15 s |
| `examples/ctok_boozmn.py` | clone (`tests/data`) | the CTOK TOML cases through `alfvex.run` and through the Python API | 10 s |
| `examples/qa_vmex.py` | `vmex` | VMEC input to global modes, and their gradient with respect to boundary coefficients | 1 min |
| `examples/koenies_tae_drive.py` | `plot` | fast-ion drive against temperature; slowing-down ions and Landau damping with `RESEARCH` | 10 s |
| `examples/optimize_alfven.py` | `vmex`, `plot` | gap modes moved out of a window at fixed quasisymmetry; the QH continuum cost with `RESEARCH` | 2 min |
| `examples/knyazev_qa.py` | clone, `plot` | the STELLGAP and AE3D comparison on the precise QA | 20 s |
| `examples/benchmark.py` | clone | eigensolver timings at equal accuracy | a few minutes |

## Documentation, development and citing

The [documentation](https://alfvex.readthedocs.io) has the physics background, the TOML reference, tutorials, the derivations,
the validation, a comparison with other Alfvén codes and the API with its derivative contract.

```console
pip install -e ".[dev,vmex]"
python -m pytest -q
ruff check . && ruff format --check .
sphinx-build -W -b html docs docs/_build/html
```

`python docs/make_figures.py` regenerates the figures of this page and of the documentation. To cite ALFVEX, use
[`CITATION.cff`](https://github.com/uwplasma/ALFVEX/blob/main/CITATION.cff) and the papers whose models it implements
([references](https://alfvex.readthedocs.io/en/latest/references.html)). ALFVEX uses SOLVAX for its eigensolvers, VMEX for
equilibria and their adjoint, and booz_xform_jax for Boozer coordinates. MIT license.
