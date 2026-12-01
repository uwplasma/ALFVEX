"""Installed-wheel smoke test: run from a directory without the checkout (``python install_smoke.py``).

Uses only analytic geometry shipped in the package: the uniform-field continuum, a global mode and an eigenvalue gradient.
"""

from importlib.metadata import version

import jax
import jax.numpy as jnp
import numpy as np

import alfvex
from alfvex.continuum import MU0

assert "site-packages" in alfvex.__file__, alfvex.__file__  # the wheel, not a checkout
assert version("alfvex") == alfvex.__version__
geo, h, rho = alfvex.circular_torus(iota=jnp.linspace(0.3, 0.6, 24)), alfvex.mode_family((1, 2), 4), alfvex.mass_density(1e19, 2.0)
k = (h[:, 1] - h[:, 0] * geo.iota[:, None]) / 5.5  # k_par = (n - iota m) / R
exact = jnp.sort(jnp.abs(k) * 2.7 / jnp.sqrt(MU0 * rho) / (2 * jnp.pi), axis=1)  # k_par v_A / 2 pi
np.testing.assert_allclose(alfvex.continuum(geo, h, rho), exact, rtol=1e-9)
modes = alfvex.eigenmodes(geo, h, rho, target_hz=float(exact.mean()), count=3)
assert bool(modes.status.converged) and bool(jnp.all(modes.frequencies_hz > 0))
f = lambda r: alfvex.frequency_hz(geo, h, r, 0, 1)  # noqa: E731
np.testing.assert_allclose(jax.grad(f)(rho), -f(rho) / (2 * rho), rtol=1e-6)  # f ~ rho^-1/2
print(f"alfvex {alfvex.__version__}: continuum, eigenmodes and gradient OK")
