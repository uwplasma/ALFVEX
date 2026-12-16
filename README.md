# ALFVEX

[![PyPI](https://img.shields.io/pypi/v/alfvex.svg)](https://pypi.org/project/alfvex/)
[![Tests](https://github.com/uwplasma/ALFVEX/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/uwplasma/ALFVEX/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/alfvex/badge/?version=latest)](https://alfvex.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/uwplasma/ALFVEX/blob/main/LICENSE)

ALFVEX computes the shear-Alfvén continuum and the global Alfvén eigenmodes of stellarators and tokamaks, the linear drive of
those modes by energetic ions, and the derivatives of all three. It is written in JAX for two jobs: the Alfvén spectrum of a
VMEC or BOOZ_XFORM equilibrium in seconds, and Alfvén-eigenmode terms in a stellarator optimization, where
[VMEX](https://github.com/uwplasma/VMEX) carries the gradient back to the plasma boundary. The continuum follows STELLGAP
([Spong et al. 2003](https://doi.org/10.1063/1.1590316)), the global modes the reduced ideal-MHD weak form of AE3D
([Spong et al. 2010](https://doi.org/10.1063/1.3313818)), and both are compared with those codes below.

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_tae.webp" width="830" alt="Continuum of the n = 6 family with the TAE gap and the global TAE at 64.6 kHz, the radial harmonics of the mode, and the mode in the poloidal plane">
</p>

*The ITPA TAE of [Könies et al. (2018)](https://doi.org/10.1088/1741-4326/aae4e6), drawn by the quick start below: the n = 6
continuum coloured by the dominant poloidal number, with the TAE gap in grey and the global TAE at 64.6 kHz as a red bar over
its radial extent; the (10, 6) and (11, 6) harmonics of the mode; and the mode in the poloidal plane.*

## Install

```console
pip install alfvex
pip install "alfvex[vmex]"   # VMEC solves and boundary gradients (Python 3.11 or newer)
pip install "alfvex[plot]"   # matplotlib, for figures
```

ALFVEX needs Python 3.10 or newer, JAX 0.4.38 or newer and [SOLVAX](https://github.com/uwplasma/SOLVAX) 0.36 or newer, and
switches JAX to float64 on import. Versions up to 1.2.1 import as `fax`, from 2.0.0 as `alfvex`. Do not `pip install fax`:
that is an unrelated package. From a clone, `pip install -e ".[dev,vmex]"` installs the development version.

## Quick start

From Python, with no data file:

```python
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200  # radial nodes in normalized toroidal flux
itpa = dict(major_radius=10.0, minor_radius=1.0, B0=3.0, epsilon_B=0.1)  # ITPA TAE case: m, T
geo = alfvex.circular_torus(s=s, iota=1 / (1.71 + 0.16 * s), **itpa)  # q = 1.71 + 0.16 s
harmonics = alfvex.mode_family(6, 16, 5)  # n = 6, m = 5..16
rho = alfvex.mass_density(2e19, 1.00727647)  # hydrogen at 2e19 m^-3, in kg/m^3
out = alfvex.summary(geo, harmonics, rho, ions=(2e19, 1.00727647), ntheta=32, nzeta=4)
print(out["gaps"][0]["type"], out["mode"]["frequency_khz"])  # TAE 64.63
alfvex.plot_summary(out, "summary.png")  # the figure above
```

`alfvex.summary` splits the harmonics into the families the equilibrium couples, finds the local gaps of each (type,
frequency band, radial range) and a gap mode inside one, if any; `alfvex.plot_summary` draws the three panels above.
`vmex --alfven` prints and plots the same summary.

From the command line, in a clone of the repository:

```console
alfvex run examples/ctok_eigenmodes.toml --plot
```

The TOML case reads the STELLGAP/AE3D CTOK test tokamak from `tests/data/boozmn_ctok.nc` and writes `results.npz`,
`case.json`, `continuum.png` and `modes.png` to `outputs/ctok_eigenmodes`: the n = 2 continuum and the six global modes nearest
384 kHz (379.0 to 392.4 kHz). `alfvex plot outputs/ctok_eigenmodes` redraws an existing folder. The case format is in the
[TOML reference](https://alfvex.readthedocs.io/en/latest/getting-started.html#toml-reference).

Conventions: radial positions are `s`, the toroidal flux normalized to its edge value (plots use r/a = √s). A harmonic is a
pair (m, n) of Boozer poloidal and toroidal numbers with φ ∝ exp[i(mθ − nζ)], n counted over the whole torus;
`mode_family(n, m_max, m_min)` lists them. In a device with N_fp field periods, n couples to n ± N_fp, so
`mode_family((1, -1, 3), 6)` is the n = 1 family of a two-period device. `density` is the ion mass density in kg/m³
(`mass_density(n_i, mass_in_u)`). Frequencies are in Hz; `summary` reports kHz.

## Shear-Alfvén continuum

On each flux surface the continuum is the generalized eigenvalue problem of the surface-averaged field-line bending and inertia
matrices of a set of Fourier harmonics (m, n) in Boozer coordinates. The Boozer harmonics (μ, ν) of the equilibrium couple
(m, n) to (m + μ, n + νN_fp) and open gaps ([Kolesnichenko et al. 2001](https://doi.org/10.1063/1.1339228)): (1, 0) the
toroidicity gap (TAE), (2, 0) the ellipticity gap (EAE), (0, ν ≠ 0) the mirror gap (MAE), and μ, ν ≠ 0 the helical gaps (HAE).
`pressure=` adds the sound coupling, which opens the BAE and BAAE gaps (continuum only).

```python
import alfvex

geo = alfvex.read_boozmn("tests/data/boozmn_ctok.nc")  # a BOOZ_XFORM file
harmonics = alfvex.mode_family(2, 12)  # n = 2, m = 0..12
rho = alfvex.mass_density(1e19, 2.0)  # deuterium at 1e19 m^-3
f_hz = alfvex.continuum(geo, harmonics, rho)  # Hz, (surfaces, branches), sorted on each surface
print(f_hz.shape)  # (99, 13): 99 surfaces, 13 branches
```

`read_boozmn` warns that this test file lacks its outer half surface.

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_continuum.webp" width="830" alt="ALFVEX continuum points over STELLGAP circles for the CTOK tokamak and for the precise-QA equilibrium archived by Knyazev et al.">
</p>

ALFVEX (dots) and STELLGAP (circles, every third surface on the left, every second on the right). Left: CTOK, 13 branches on
97 surfaces, relative difference 4.2e-3 on average and 7.0e-3 at most. Right: the precise-QA equilibrium archived by
[Knyazev et al. (2026)](https://doi.org/10.48550/arXiv.2603.03118), 162 branches on 98 surfaces, 1.6e-3 on average in
STELLGAP's cosine basis.

## Global eigenmodes

The global modes solve the AE3D weak form on radial finite elements: a block-tridiagonal pencil F y = ω² G y with one block per
radial node. With `target_hz`, a shift-invert iteration from SOLVAX returns the `count` modes nearest the target, with a `Status`
(`converged`, `residual`, `gap` to the nearest excluded eigenvalue); without it, a dense solve returns every mode. The operator
is low-β reduced ideal MHD without sound, so it holds TAE, EAE, MAE and HAE gap modes and continuum modes, but no BAE or BAAE
modes. `alfvex.classify_modes` tells isolated gap modes from continuum-like ones by refining the radial grid.

```python
import alfvex

geo = alfvex.read_boozmn("tests/data/boozmn_ctok.nc")
harmonics, rho = alfvex.mode_family(2, 12), alfvex.mass_density(1e19, 2.0)
modes = alfvex.eigenmodes(geo, harmonics, rho, target_hz=384e3, count=6, ntheta=32, nzeta=4)
print(modes.frequencies_hz / 1e3, bool(modes.status.converged))  # 379.0 ... 392.4 True
print(modes.structures.shape)  # (modes, radial nodes, harmonics)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_eigenmodes.webp" width="830" alt="CTOK continuum with the six ALFVEX global modes that match AE3D's, AE3D's unreproduced TAE, and the harmonics of the 388 kHz mode against AE3D's 384 kHz eigenvector">
</p>

Left: the six ALFVEX modes that match AE3D's (blue) and the AE3D frequencies (orange), each drawn over the radii where the
mode holds more than half its peak power, on AE3D's 99-point grid and ion mass. They agree within 0.19 to 1.35%; AE3D's TAE at
337.9 kHz is not reproduced (see [Benchmarks](#benchmarks-and-validation)). Right: the dominant harmonics of the 388.2 kHz mode
(solid) and of AE3D's 384.1 kHz eigenvector (dashed).

## Equilibria

`read_boozmn` reads a BOOZ_XFORM file, `from_wout` transforms a VMEC `wout` file with
[booz_xform_jax](https://github.com/uwplasma/booz_xform_jax), `from_vmec_input` solves a VMEC input with VMEX first, and
`circular_torus` builds the analytic large-aspect-ratio torus used for the Könies benchmark. All return the same `Geometry`,
a JAX pytree that `Geometry.interpolate` moves to other radial nodes.

```python
import numpy as np
import alfvex

deck = "examples/data/input.LandremanPaul2021_QA_lowres"
geo = alfvex.from_vmec_input(deck, ns=16, surfaces=tuple(np.linspace(0.1, 0.9, 9)))
harmonics = alfvex.mode_family((1, -1, 3), 6)  # the n = 1 family of a two-period device
f_hz = alfvex.continuum(geo, harmonics, 3.4e-8)  # mass density in kg/m^3
print(geo.nfp, float(geo.iota[0]), f_hz.shape)  # 2 0.4217 (9, 40)
```

This needs the `vmex` extra and prints the progress of booz_xform_jax. `alfvex run examples/qa_continuum.toml` runs the same
chain from a TOML case, for the precise-QA boundary of [Landreman and Paul (2022)](https://doi.org/10.1103/PhysRevLett.128.035001).
The continuum returns every branch of a real potential: where the field couples (m, n) to (−m′, −n′), as in every family of a
two-period device, both signs enter, so 21 harmonics give 40 branches ((0, 1) and (0, −1) are one pair). In the CTOK block
above, with n = 2 in a tokamak, there is one branch per harmonic. `parity=1` selects the cosine sector, STELLGAP's basis.

## Energetic-ion drive

`alfvex.growth_rate` returns the linear growth rate of a fixed mode driven by passing energetic ions, in the zero-orbit-width
limit, for a Maxwellian or a slowing-down distribution; `alfvex.ion_landau_damping` returns the bulk-ion Landau damping. The
drive is perturbative: it holds while γ/ω is small, which in the Könies case is up to about 200 keV.

```python
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200
r = jnp.sqrt(s)  # r/a
itpa = dict(major_radius=10.0, minor_radius=1.0, B0=3.0, epsilon_B=0.1)
geo = alfvex.circular_torus(s=s, iota=1 / (1.71 + 0.16 * s), **itpa)
mode = jnp.exp(-(((r - 0.5) / 0.0425) ** 2) / 2)  # model TAE at q = 1.75
c0, c1, c2, c3 = 0.49123, 0.298228, 0.198739, 0.521298
n_fast = 1.44131e17 * c3 * jnp.exp(-(c2 / c1) * jnp.tanh((r - c0) / c2))  # Könies et al. (2018), eq. 1
ions = alfvex.FastIons(n_fast, temperature_ev=200e3)  # Maxwellian deuterons at 200 keV
rho = alfvex.mass_density(2e19, 1.00727647)
phi = jnp.stack([mode, mode], 1)  # (radial nodes, harmonics)
gamma = alfvex.growth_rate(4.0e5, phi, geo, ((10, 6), (11, 6)), ions, rho, helical=0, nzeta=1)
print(gamma)  # 1.639e4 1/s, gamma/omega = 4%
```

<p align="center">
  <img src="https://raw.githubusercontent.com/uwplasma/ALFVEX/main/docs/_static/readme_drive.webp" width="600" alt="Growth rate of the Könies TAE against fast-ion temperature, ALFVEX against the CAS3D-K zero-orbit-width points">
</p>

The ALFVEX curve is about 0.6 of the CAS3D-K zero-orbit-width points of Könies et al. (2018) at 82 to 191 keV. ALFVEX counts
passing ions only. The paper does not say whether that curve includes trapped ions, so the ratio is unexplained and this is not
a validation. `examples/koenies_tae_drive.py` computes this curve; `docs/make_figures.py` draws the figure.

## Derivatives and optimization

The continuum, eigenmode and drive functions are JAX functions; `summary` and the plots run on the host. Eigenvalue
derivatives use the Hellmann–Feynman rule δλ = y†(δF − λ δG) y on the converged SOLVAX eigenpairs, so no derivative passes
through the iteration; the drive is differentiated by automatic differentiation and the VMEC boundary through the implicit
adjoint of VMEX. A targeted frequency is NaN when its solve did not converge, and its derivative is NaN also when the selection
splits a degenerate set, so an optimizer cannot follow a wrong gradient.

```python
import jax
import jax.numpy as jnp
import alfvex

s = (jnp.arange(200) + 0.5) / 200
itpa = dict(major_radius=10.0, minor_radius=1.0, B0=3.0, epsilon_B=0.1)
geo = alfvex.circular_torus(s=s, iota=1 / (1.71 + 0.16 * s), **itpa)
harmonics, rho = alfvex.mode_family(6, 16, 5), alfvex.mass_density(2e19, 1.00727647)
nearest = dict(target_hz=6.46e4, count=3, ntheta=32, nzeta=4)  # the three modes nearest 64.6 kHz
tae_hz = lambda rho: alfvex.frequency_hz(geo, harmonics, rho, start=2, stop=3, **nearest)  # the TAE
print(jax.grad(tae_hz)(rho), -tae_hz(rho) / (2 * rho))  # equal: f scales as rho^(-1/2)
```

With the `vmex` extra, `prepare_design` sets up the chain from VMEC boundary coefficients to frequencies:

```python
import jax
import jax.numpy as jnp
import alfvex

design = alfvex.prepare_design(
    "examples/data/input.LandremanPaul2021_QA_lowres",
    harmonics=alfvex.mode_family((1, -1, 3), 5),
    density=3.4e-8,  # kg/m^3
    parameters=("rc11", "zs11"),  # boundary coefficients to differentiate
    target_hz=103e3,  # the two modes nearest 103 kHz
    count=2,
    mboz=6,  # Boozer resolution
    nboz=6,
    ntheta=24,  # angle grid
    nzeta=24,
)
lowest = lambda p: alfvex.design_frequencies(p, design, 2)[0][0]  # lower of the two modes, Hz
print(lowest(jnp.zeros(2)), jax.grad(lowest)(jnp.zeros(2)))  # 1.0276e5 Hz, [3.16e6 -2.99e6] Hz/m with vmex 0.18.1
```

Derivatives with respect to the VMEC boundary are reverse mode only (`jax.grad`, `jax.vjp`; `jax.jvp` from the boundary
raises `TypeError`), at one extra equilibrium solve per scalar. `mode_reference` and `match_modes`, or `reference=` in
`design_frequencies` and `geometry_frequencies`, follow the same modes from one design step to the next by inertia-norm
overlap, and give NaN when the match is ambiguous. `geometry_growth_rates` drives the cosine and sine sector modes of a
stellarator as 2 × 2 pairs, whose rates do not depend on the signs the eigensolver returns, and `growth_rate(...,
softness=s)` replaces the exact B_max of the passing boundary by a smooth soft maximum, so the drive has a derivative where two
maxima of |B| exchange. `mode_record` exports a mode for orbit codes with its phase and time-sign convention.

The objectives `window_risk` (modes out of a frequency window), `continuum_cost` (the gap-width cost of
[Paul et al. 2025](https://doi.org/10.1017/S0022377825100524)), `gap_closure` and `drive_risk` are smooth and can sit next to
quasisymmetry in a least-squares problem. `examples/optimize_alfven.py` pushes the two n = 1 modes of the precise QA nearest
103 kHz out of a frequency window at fixed quasisymmetry and aspect ratio, with SciPy's `least_squares` and the exact Jacobian.
It follows the two modes by overlap; its default three-evaluation run lowers them by 1.0803 and 1.1905 kHz, and the first-order
prediction of the adjoint, J δp, is 1.0746 and 1.1895 kHz.

## Benchmarks and validation

| Comparison | Reference | ALFVEX | Test |
|---|---|---|---|
| CTOK continuum, 13 branches on 97 surfaces | STELLGAP ([Spong et al. 2003](https://doi.org/10.1063/1.1590316)) | relative difference 4.2e-3 mean, 7.0e-3 max | `test_stellgap_ctok_parity` |
| Precise-QA continuum, 162 branches on 98 surfaces | STELLGAP run of [Knyazev et al. (2026)](https://doi.org/10.48550/arXiv.2603.03118) | 1.6e-3 mean (cosine basis), 3.0e-3 (single-sign basis) | `test_regression_stellgap_continuum_on_all_surfaces` |
| CTOK global modes | AE3D ([Spong et al. 2010](https://doi.org/10.1063/1.3313818)), 7 modes | 6 within 0.19–1.35% in frequency, 4 of them also in shape; the 337.9 kHz TAE not reproduced | `test_ae3d_ctok_parity` |
| ITPA TAE, n = 6 | CAS3D 4.01e5 rad/s; GYGLES 4.13e5 rad/s, same ad hoc equilibrium ([Könies et al. 2018](https://doi.org/10.1088/1741-4326/aae4e6)) | 4.061e5 rad/s (1.7% below GYGLES), changing by 8e-5 from 100 to 400 radial nodes | `test_konies_tae_frequency_and_convergence` |
| ITPA TAE drive, 100/200/300/400 keV | regression of this code | 4.29/16.39/32.72/64.50 ×10³ s⁻¹ | `test_koenies_2018_tae_growth_rates` |
| Drive at 82–191 keV | CAS3D-K zero-orbit-width curve (Könies et al. 2018) | ratio 0.585–0.605, unexplained | `test_zow_curve_is_bracketed_by_the_passing_only_drive` |
| Uniform field | ω = \|n − mι\| v_A / R | within 1e-9 (test tolerance) | `test_uniform_field_continuum_is_k_parallel_v_alfven` |
| Maxwellian drive at weak toroidicity | closed-form Fu–Van Dam scaling ([Fu and Van Dam 1989](https://doi.org/10.1063/1.859057)) | within 1e-3 (test tolerance) | `test_fu_van_dam_maxwellian_scaling` |
| Eigenvalue gradients, shift-invert and dense | central finite differences | within 1e-5 (test tolerance) | `test_shift_invert_matches_dense_and_gradients_match_finite_differences` |
| Drive gradients | central finite differences | within 1e-5 (test tolerance) | `test_gradients_match_finite_differences` |

Two comparisons are open: AE3D's CTOK TAE and the precise-QA global mode at 30.3 kHz. For CTOK, fed identical input, three ι′
terms of AE3D's bending blocks differ from the energy functional ALFVEX assembles, and a real-space quadrature of that energy
agrees with ALFVEX to 0.13–0.30% and with AE3D to 1.8–37% (`test_ae3d_v31_blocks_and_energy_on_identical_inputs`). The QA case
has not been run through the instrumented AE3D build, so its cause is not established. The
[validation page](https://alfvex.readthedocs.io/en/latest/validation.html) has every gate, the block-by-block comparison and
what is not done.

## Performance

`examples/benchmark.py` solves one assembled pencil three ways and checks every answer before timing it: the targeted
shift-invert solve, ALFVEX's dense solve of every mode, and `scipy.linalg.eigh` as the reference. Warm times are medians of three
calls; the gradient is `jax.grad` of the mean frequency of the requested modes with respect to every geometry array.

| Case (radial nodes, harmonics, modes) | `scipy.linalg.eigh` | dense, all modes | targeted | targeted gradient |
|---|---|---|---|---|
| CTOK, n = 2 (98, 13, 6) | 0.19 s | 0.25 s | 0.026 s | 0.044 s |
| Könies TAE (200, 12, 3) | 1.73 s | 1.54 s | 0.039 s | 0.060 s |

Measured on an Apple M3 Max laptop (14 cores), CPU only, float64, one BLAS thread, JAX 0.12.1 and SOLVAX 0.36.2. The machine
was shared (one-minute load 6.6 to 13.7 during the runs), so under that load differences below about 40% are not significant.
The first call, compilation included, takes 1.2 to 4.5 s. Every method reaches a relative residual of 1e-10 or less, and the
targeted eigenvalues agree with `scipy.linalg.eigh` to 1e-14. The dense cost grows as (NH)³; the
[validation page](https://alfvex.readthedocs.io/en/latest/validation.html#performance) has the scaling sweeps. Compilation
dominates a single call: each new number of radial nodes or harmonics compiles again (3 to 9 s on a loaded 4-CPU Linux machine,
against 0.02 to 2 s warm for 100 to 800 nodes). `alfvex.enable_cache()` keeps the compiled programs on disk for later
processes (`alfvex run` turns it on). A solve runs on one device; scans over equilibria run as separate processes.

## GPU

ALFVEX runs on any JAX backend without code changes. Install the JAX wheel for the accelerator after ALFVEX, for example
`pip install -U "jax[cuda12]"`, and set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on a shared GPU. A CUDA 12 job runs
`pytest -m gpu` on main and nightly. In one run each of the benchmark above on a loaded shared workstation, an RTX A4000 took
0.16 s (CTOK) and 0.31 s (Könies) for the targeted solve, no faster than that machine's CPU (0.14 and 0.19 s); the dense solve
of every mode was 3.4 to 3.7 times faster on the GPU.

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
