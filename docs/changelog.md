# Changelog

## Unreleased

Merged on main since 2.0.0; no version number yet.

- The `vmex` extra requires vmex 0.16 or newer (#106). vmex 0.16 corrected the $m = 1$ $R$ and $Z$ amplitudes of the first
  half surface, which were half their $\sqrt{s}$ value. The LP-QA gap modes pinned in `tests/test_vmex.py` moved by up to
  0.7%; $\iota$, $G$, $I$, $|B|$ and the Jacobian did not change. The LP-QA drive test compares its jvp with a forward
  difference on its own side of a switch of the $|B|$ maximum, which lies 4e-7 behind the base geometry under vmex 0.16.
- The README is organised by what ALFVEX computes (continuum, global eigenmodes, equilibria, plots, energetic-ion drive,
  derivatives, GPU, benchmarks and performance), each section with a runnable example and four compressed figures made by
  `docs/make_figures.py`, and a cleaner `plot_summary` (#97).
- The test suite clears JAX's compilation caches after each test module, which lowers peak worker memory from 8.4-10.6 GiB
  to 5.7-6.0 GiB at `-n 3`; CI installs use a per-runner uv cache (#98).
- Project URLs, the citation file, the badge and documentation links use the repository names uwplasma/ALFVEX and
  uwplasma/VMEX; package, import, command and Read the Docs names stay `alfvex` (#96).
- CI: `astral-sh/setup-uv` 10.3.3 to 10.4.0 (#94).

## 2.0.0 (2026-12-01)

The package is renamed ALFVEX. It is imported as `alfvex` (was `fax`) and the command is `alfvex` (was `fax`):
replace `import fax` with `import alfvex`, `from fax.drive import ...` with `from alfvex.drive import ...`, and
`fax run case.toml` with `alfvex run case.toml`. The PyPI distribution stays `alfvex`. There is no `fax` compatibility
package, since the name `fax` belongs to an unrelated distribution. The JAX compilation cache of `alfvex run` and the
examples is `~/.cache/alfvex/jax`; an existing `~/.cache/fax` is neither read nor removed, so the first run recompiles
and the old directory can be deleted by hand.

What changes for users of 1.2.1 (1.2.0 behaves as 1.2.1 in every item below):

- `continuum`, `eigenmodes` and `frequency_hz` solve each listed harmonic on both signs, $(m, n)$ and $(-m, -n)$, split into
  blocks that do not couple ({doc}`theory`, section 2). A self-conjugate family ($N = 0$, or $N = N_{fp}/2$, or $n = 0$ in a
  tokamak) now returns twice as many branches and modes as harmonics: its cosine and sine sectors. Other families are
  unchanged. `parity="single"` gives the 1.2.0 basis.
- `ntheta` and `nzeta` of `continuum`, `continuum_matrices`, `global_matrices` and `eigenmodes` default to `None`: the
  smallest even grid that does not alias the assembled harmonics, at least 32 ({func}`alfvex.continuum.grid_size`). Lists that
  fit 32 points keep the 1.2.0 grid; wider ones, which 1.2.0 refused by default, get a finer grid.
- The design path (`geometry_frequencies`, `design_frequencies`, `geometry_growth_rates`), `summary` and the case runner use
  the same default basis. A vmex state without `lasym` is stated stellarator symmetric, so the design path solves real
  sectors under `jax.jit`. The quasi-axisymmetric example `examples/qa_vmex.py` moves from 294.11, 294.44, 294.92 kHz to
  245.55, 245.76, 246.06 kHz. The case file key `run.parity` is unset or `"auto"` (default), `"single"`, `1` or `-1`, and
  unset `ntheta` and `nzeta` take the default grid.
- `geometry_growth_rates` drives the modes of cosine and sine sectors as pairs (`alfvex.drive.pair_rates`): a mode and its
  nearest partner of the other sector form the 2 x 2 ledger of plan 8.5 (frequencies on the diagonal, the drive matrix
  in one wave energy) and get its two rates. Far apart in frequency these are the standing-wave rates; for the LP-QA pair
  near 104.5 kHz, 1412 rad/s apart and coupled at 1.6e4 1/s, they are +15805 and -16173 1/s, the travelling waves.
- `alfvex.drive.pair_rates` returns `PairRates`: the two rates of a pair as a set (larger at the lower index, `partner` the
  other index), since with equal diagonal rates no rule assigns an eigenvalue to one mode, and per pair the largest
  eigenvalue of the projected power matrix (`top`) and its trace, smooth through the exceptional point where the rates
  have a square-root branch point; each pair is evaluated once, at its lower index. `geometry_growth_rates` gives the set
  (`rates`), so `[:mode_count]` can now cut a pair and keep its larger rate where it kept the cut mode's own, which changes
  `drive_risk` of such a selection (upward). `geometry_growth_rates(..., cluster=True)` gives each pair the eigenvalues of
  its projected power matrix (`top`, then `trace - top`), continuous through the exceptional point; `top` is Lipschitz with
  a zero subgradient where the matrix is degenerate. `examples/optimize_alfven.py` uses it.
  Travelling modes go through `alfvex.eigen.travelling`.
- `mode_families` groups a real potential: one group per $|n|$ in a tokamak and one per pair $\{N, -N\}$ of
  $N = n \bmod N_{fp}$ in a stellarator, instead of one per $n$ and one per $N$.
- `mode_family` returns a NumPy array instead of a JAX array: harmonics are static host data.
- `growth_rate(..., standing=True)` gives the drive of a cosine- or sine-sector mode, the standing wave of its two
  travelling components; without it the mode is read as a travelling wave, as in 1.2.0. The standing rate is the mode's
  rate only when its cosine/sine partner is further away in frequency than the drive couples the two; in an axisymmetric
  field the partners are degenerate and the travelling rates are the physical ones.
- `structures` of a block that holds the families $N$ and $-N$ store a $(-m, -n)$ unknown on the listed $(m, n)$ row as
  its conjugate (the potential at $t = 0$). `alfvex.eigen.travelling` gives the harmonics and coefficients that
  `growth_rate` reads as a travelling wave.

What stops working:

- An explicit angle grid that resolves the listed harmonics can be refused, since both signs double the span of $m$ and
  $n$: `continuum(geo, mode_family(0, 6, 1), rho, 16, 4)` raises "ntheta=16 aliases the harmonics" (it needs
  `ntheta > 24`, or `parity="single"`).
- A traced geometry with $N_{fp} = 1$ whose axisymmetry is unknown (for example one rebuilt by `dataclasses.replace`
  inside `jax.jit`) is refused by the default basis when the list holds more than one $|n|$: axisymmetry decides whether
  they couple, and the eager call, which knows it, would return a different number of branches (9 against 12 on the
  test field). Build the geometry on the host, or use `parity="single"`.
- A stated symmetry fact (`Geometry.from_arrays(..., stellsym=True)`) that the concrete arrays contradict raises.
- A basis that mixes sector modes with travelling modes is refused by `geometry_growth_rates`.
