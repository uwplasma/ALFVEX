"""Figures of the ALFVEX documentation. Run ``python docs/make_figures.py`` from the repository root.

It writes the ``physics_*``, ``theory_*`` and ``compare_*`` PNGs in ``docs/_static``, quantized to a small palette, and the
``readme_*`` WebP images of README.md. The physics and README figures are computed with ALFVEX from the fixtures in
``tests/data``; the comparison figures plot numbers quoted in ``docs/validation.md``.
"""

import io
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

import alfvex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import knyazev_ref  # noqa: E402

OUT = Path(__file__).parent / "_static"
DATA = ROOT / "tests" / "data"
BLUE, ORANGE, GREEN, PURPLE, GREY, RED, DARK = "#0f5c8c", "#d98b1f", "#2a9d6f", "#a0508f", "#8a8a8a", "#d55e00", "#555555"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "figure.dpi": 120})


def save(fig, name, colors=64, dpi=120):
    """Write ``fig`` in ``docs/_static``: a palette PNG, or a lossless palette WebP if ``name`` ends in ``.webp``."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    image.save(OUT / name, **({"lossless": True, "method": 6} if name.endswith(".webp") else {"optimize": True}))
    print(name, (OUT / name).stat().st_size // 1024, "KB")


# settings
R0, A, B0, DENSITY, MASS_AMU = 10.0, 1.0, 3.0, 2e19, 1.00727647  # the Koenies et al. (2018) torus
N_SURF = 400


def fig_tae_gap():
    """Two coupled harmonics (m, n) = (1, 1), (2, 1) on a circular torus against a uniform-field (cylinder) reference."""
    s = (jnp.arange(N_SURF) + 0.5) / N_SURF
    iota = 0.5 + 0.35 * s
    rho = alfvex.mass_density(DENSITY, MASS_AMU)
    vA = B0 / np.sqrt(4e-7 * np.pi * float(rho))
    unit = vA / (2 * np.pi * R0)  # f at omega R0 / v_A = 1
    h = alfvex.mode_family(1, 2, 1)
    out = {}
    for label, eps in (("cyl", 0.0), ("torus", 0.3)):
        geo = alfvex.circular_torus(s=s, major_radius=R0, minor_radius=A, B0=B0, iota=iota, epsilon_B=eps)
        out[label] = np.asarray(alfvex.continuum(geo, h, rho)) / unit
    x = np.asarray(iota)
    cross, w_cross = alfvex.gap_location(1, 1, 1)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k in range(2):
        ax.plot(x, out["cyl"][:, k], color=GREY, lw=1.2, ls="--", label="uniform field" if k == 0 else None)
    for k in range(2):
        ax.plot(x, out["torus"][:, k], color=BLUE, lw=2.0, label="torus, $\\epsilon_B=0.3$" if k == 0 else None)
    lo, hi = out["torus"][:, 0], out["torus"][:, 1]
    j = np.argmin(np.abs(x - cross))
    ax.annotate("", xy=(cross, lo[j]), xytext=(cross, hi[j]), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.4))
    ax.text(cross + 0.015, 0.5 * (lo[j] + hi[j]) + 0.012, "TAE gap", color=ORANGE, va="center")
    ax.axvline(cross, color=ORANGE, lw=0.8, ls=":")
    ax.set_xlabel("rotational transform $\\iota$ (radial coordinate: $s$ increases left to right)")
    ax.set_ylabel("$\\omega R_0 / v_A$")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "physics_tae_gap.png")
    return cross, w_cross, float(lo[j]), float(hi[j])


def fig_gap_families():
    """Cylindrical branches |n - m iota| of the family n = 1 + k N_fp (N_fp = 2) and the crossings each helicity opens."""
    nfp = 2
    iota = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for n in (-1, 1, 3):
        for m in range(1, 5):
            y = np.abs(n - m * iota)
            ax.plot(iota, y, color="#cfcfcf", lw=0.7, zorder=1)
    styles = {
        "TAE": (BLUE, "o", "TAE: $\\Delta m=1$, $\\Delta n=0$"),
        "EAE": (ORANGE, "s", "EAE: $\\Delta m=2$, $\\Delta n=0$"),
        "MAE": (GREEN, "^", "MAE: $\\Delta m=0$, $\\Delta n\\neq0$"),
        "HAE": (PURPLE, "D", "HAE: $\\Delta m,\\Delta n\\neq0$"),
    }
    seen = set()
    for n in (-1, 1, 3):
        for m in range(1, 5):
            for dm in (0, 1, 2):
                for dn in (-1, 0, 1):
                    if (dm == 0 and dn <= 0) or (dm == 0 and dn == 0):
                        continue
                    kind = "TAE" if (dm == 1 and dn == 0) else "EAE" if (dm == 2 and dn == 0) else "MAE" if dm == 0 else "HAE"
                    if (m + dm) < 0 or (2 * m + dm) == 0:
                        continue
                    io, wr = alfvex.gap_location(n, m, dm, dn, nfp)
                    if not (0.05 <= io <= 0.95 and 0.02 <= wr <= 1.45):
                        continue
                    col, mk, lab = styles[kind]
                    ax.scatter([io], [wr], color=col, marker=mk, s=26, zorder=3, label=None if kind in seen else lab)
                    seen.add(kind)
    ax.set_xlabel("rotational transform $\\iota$")
    ax.set_ylabel("$\\omega R / v_A$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.5)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.2))
    save(fig, "physics_gap_families.png")


def fig_schematic():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    # (a) a field line carrying a shear-Alfven wave: the line is displaced and the tension pulls it back
    z = np.linspace(0, 4 * np.pi, 300)
    for y0 in (-0.9, 0, 0.9):
        a.plot(z, y0 + 0.28 * np.sin(z), color=BLUE, lw=1.6)
        a.plot(z, np.full_like(z, y0), color="#cfcfcf", lw=0.8, ls="--")
        a.annotate("", xy=(4 * np.pi, -1.55), xytext=(0, -1.55), arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    a.text(2 * np.pi, -1.9, "along $\\mathbf{B}$ ($k_\\parallel$, wavelength $2\\pi/k_\\parallel$)", ha="center", fontsize=8.5)
    a.text(0.0, 1.45, "field lines displaced by the wave;\ntension straightens them", fontsize=8.5, va="center")
    a.set_ylim(-2.15, 1.75)
    a.axis("off")
    # (b) resonance with passing ions: where the parallel speed matches the wave phase speed
    v = np.linspace(0, 1.6, 400)
    F = np.exp(-(((v - 0.55) / 0.35) ** 2)) + 0.0
    b.plot(v, np.gradient(F, v) * 0 + F, color=GREY, lw=1.5)
    for x, lab in ((1.0, "$v_\\parallel = v_A$"), (1 / 3, "$v_A/3$")):
        b.axvline(x, color=ORANGE, lw=1.2, ls=":")
        b.text(x + 0.02, 1.0, lab, rotation=90, va="top", ha="left", fontsize=8.5, color=ORANGE)
    b.text(1.45, 0.55, "ions near these\nspeeds exchange\nenergy with the wave", ha="right", fontsize=8.5)
    b.set_xlabel("parallel ion speed $v_\\parallel$")
    b.set_ylabel("fast-ion distribution")
    b.set_yticks([])
    b.set_xticks([])
    b.set_ylim(0, 1.1)
    a.set_title("(a)", loc="left", fontsize=9)
    b.set_title("(b)", loc="left", fontsize=9)
    save(fig, "physics_schematic.png")


def fig_basis():
    """Hat functions on the nodes 0 < s_1 < ... < s_N < 1 and the block-tridiagonal pattern of F and G."""
    N = 6
    nodes = np.array([0.0, 0.12, 0.3, 0.46, 0.64, 0.8, 0.92, 1.0])  # axis, s_1..s_N, edge
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    for k in range(1, N + 1):
        a.plot(nodes[k - 1 : k + 2], [0, 1, 0], color=BLUE, lw=1.6)
    a.plot(nodes[:2], [1, 0], color=ORANGE, lw=1.6, ls="--")
    a.plot(nodes[-2:], [0, 0], color=GREY, lw=1.6, ls=":")
    a.plot(nodes[1:-1], np.zeros(N), "o", color=BLUE, ms=4)
    a.plot([0, 1], [0, 0], "s", color=GREY, ms=5)
    a.annotate(
        "axis node: dropped for $m \\neq 0$,\nflat to $s_1$ for $m = 0$",
        (0.0, 0.98),
        (0.1, 1.28),
        fontsize=8,
        color=ORANGE,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.8},
    )
    arrow = {"arrowstyle": "-", "color": GREY, "lw": 0.8}
    a.annotate("edge node:\n$\\phi = 0$", (1.0, 0.03), (0.74, 1.25), fontsize=8, color=GREY, arrowprops=arrow)
    a.set(xlabel="$s = \\Phi_t/\\Phi_{\\rm edge}$", ylabel="$f_k(s)$", ylim=(-0.12, 1.65), yticks=[0, 1], title="radial hat functions")
    for k in range(1, N + 1):
        a.text(nodes[k], -0.07, f"$s_{k}$", ha="center", va="top", fontsize=7, color=BLUE)
    b.set_aspect("equal")
    for i in range(N):
        for j in range(N):
            if abs(i - j) <= 1:
                b.add_patch(Rectangle((j, N - 1 - i), 1, 1, fc=BLUE if i == j else "#7fb2d4", ec="white", lw=1))
    b.add_patch(Rectangle((0, N - 1), 1, 1, fc="none", ec=ORANGE, lw=2))
    b.set(xlim=(0, N), ylim=(0, N), xticks=[], yticks=[], title=f"$F$ and $G$: $N = {N}$ blocks of $H \\times H$")
    note = "each block is $H \\times H$ ($H = 3$ here); orange: axis block\nwith the $m = 0$ flat condition"
    b.text(N / 2, -0.35, note, ha="center", va="top", fontsize=8)
    b.spines[:].set_visible(False)
    save(fig, "theory_basis.png")


def fig_axis():
    """Linear extrapolation of a harmonic below the first surface against the regular behaviour (s/s0)^(m/2)."""
    s0 = 0.05
    s = np.linspace(0, 0.3, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for a, m, colour in zip(ax, (1, 4), (BLUE, PURPLE), strict=True):
        truth = lambda x, m=m: (x / 0.2) ** (m / 2)  # a harmonic that is regular at the axis
        first, slope = truth(s0), (truth(0.2) - truth(s0)) / (0.2 - s0)  # value at s_0 and the slope of the line through two surfaces
        a.plot(s[s >= s0], truth(s[s >= s0]), color=colour, lw=1.8, label="resolved surfaces")
        a.plot(s[s <= s0], first + slope * (s[s <= s0] - s0), color=ORANGE, ls="--", lw=1.6, label="linear extrapolation")
        a.plot(s[s <= s0], first * (s[s <= s0] / s0) ** (m / 2), color=GREEN, lw=1.8, label="$(s/s_0)^{m/2}$")
        a.axvline(s0, color=GREY, lw=0.8, ls=":")
        a.set(title=f"$m = {m}$", xlabel="$s$", xlim=(0, 0.3), ylim=(-0.2, 1.3))
        a.text(s0 + 0.005, 1.2, "$s_0$", color=GREY, fontsize=8)
    ax[0].set_ylabel("harmonic amplitude (arb.)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    save(fig, "theory_axis.png")


def fig_ritz():
    """Why the Ritz pairs of the shift-invert operator are ranked by |mu|, with a ghost between two eigenvalues."""
    lam = np.array([-1.4, -0.9, -0.35, 0.3, 0.75, 1.3, 1.9])
    sigma, count = 0.0, 4
    mu = 1 / (lam - sigma)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.4, 3.3), gridspec_kw={"height_ratios": [1, 1.3]})
    near = np.argsort(np.abs(lam - sigma))[:count]
    a.axhline(0, color=GREY, lw=0.8)
    a.plot(lam, 0 * lam, "o", color=GREY, ms=7)
    a.plot(lam[near], 0 * lam[near], "o", color=BLUE, ms=9)
    a.axvline(sigma, color=ORANGE, lw=1.4)
    a.text(sigma + 0.04, 0.25, "$\\sigma$ (target)", color=ORANGE, fontsize=9)
    a.plot([0.0], [0.0], marker="x", color=PURPLE, ms=9, mew=2)
    ghost = "ghost: the Ritz value of a mix of two\neigenvectors on both sides of $\\sigma$"
    a.annotate(ghost, (0.0, 0.0), (0.6, 0.45), color=PURPLE, fontsize=8, arrowprops={"arrowstyle": "-", "color": PURPLE, "lw": 0.8})
    a.set(xlim=(-1.7, 2.2), ylim=(-0.5, 0.9), yticks=[], xlabel="$\\lambda = \\omega^2$ (arb.)")
    a.set_title(f"the {count} eigenvalues nearest $\\sigma$ (blue) are wanted")
    a.spines["left"].set_visible(False)
    b.bar(np.arange(len(lam)), np.abs(mu), color=[BLUE if i in near else GREY for i in range(len(lam))], width=0.6)
    b.set(
        xticks=np.arange(len(lam)),
        xticklabels=[f"{x:.2f}" for x in lam],
        xlabel="$\\lambda$ of the Ritz value",
        ylabel="$|\\mu| = 1/|\\lambda - \\sigma|$",
        title="Ritz values of the shift-invert operator, ranked by $|\\mu|$",
    )
    fig.tight_layout()
    save(fig, "theory_ritz.png")


# (label, relative difference, gate or None, status). Sources: validation.md Summary table and the
# sections Continuum, Global operator, Independent 3-D reference; the last two are open items.
AGREEMENT = [
    ("STELLGAP, CTOK continuum (mean)", 4.2e-3, 5e-3, "matched"),
    ("STELLGAP, precise-QA continuum (mean)", 3.0e-3, 4e-3, "matched"),
    ("AE3D, six CTOK global modes (worst)", 1.4e-2, 1.5e-2, "matched"),
    ("CAS3D, Könies TAE, no pressure (4.061 vs 4.01)", 4.061 / 4.01 - 1, None, "matched"),
    ("GYGLES, Könies TAE (4.061 vs 4.13)", 1 - 4.061 / 4.13, None, "matched"),
    ("CAS3D, Könies TAE, vmex + finite-$\\beta$ (3.948)", 1 - 3.9482 / 4.01, None, "matched"),
    ("AE3D, CTOK TAE Rayleigh quotient (324.2 vs 338.2 kHz)", 1 - 324.2 / 338.2, None, "open"),
    ("AE3D, QA global mode, energy at 162 harmonics", 5.1e-2, None, "open"),
    ("CAS3D-K, drive at 82-191 keV (ratio 0.585-0.605)", 0.41, None, "open"),
]


def agreement():
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    n = len(AGREEMENT)
    for i, (_, v, gate, st) in enumerate(AGREEMENT):
        y = n - 1 - i
        c = BLUE if st == "matched" else RED
        ax.plot([v], [y], "o", ms=8, mfc=c if st == "matched" else "white", mec=c, mew=2, zorder=3)
        if gate:
            ax.plot([gate, gate], [y - 0.28, y + 0.28], color=DARK, lw=2, zorder=2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([a[0] for a in AGREEMENT][::-1], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(1.5e-3, 1.0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("relative difference (dimensionless)")
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    ax.plot([], [], "o", mfc=BLUE, mec=BLUE, label="matched")
    ax.plot([], [], "o", mfc="white", mec=RED, mew=2, label="open")
    ax.plot([], [], "|", color=DARK, ms=10, mew=2, label="test gate")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "compare_agreement.png")


# validation.md, Performance at equal accuracy, Scaling table (0.32 solve, iterations) and the paragraph below it (0.36).
N = [200, 400, 800, 1600, 3200]
IT32 = [17, 33, 112, 310, 1000]  # 3200: stopped at the 1000-iteration cap, eta 2.8e-10
IT36 = [4, 5, 11, 34, 121]
T32 = [0.060, 0.167, 1.08, 5.97, 40.1]
T36 = [0.05, 0.11, 0.39, 2.3, 15]


def scaling():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, y32, y36, lab in ((a, IT32, IT36, "shift-invert iterations"), (b, T32, T36, "warm solve time (s)")):
        ax.loglog(N[:4], y32[:4], "o-", color=RED, label="SOLVAX 0.32")
        ax.loglog(N[3:], y32[3:], "--", color=RED)
        ax.loglog(N[4:], y32[4:], "o", color=RED, mfc="white", mew=1.5)
        ax.loglog(N, y36, "s-", color=BLUE, label="SOLVAX 0.36")
        ax.set_xlabel("radial nodes $N$")
        ax.set_ylabel(lab)
        ax.set_xticks(N)
        ax.set_xticklabels([str(x) for x in N], fontsize=8.5)
        ax.minorticks_off()
        ax.grid(color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    a.annotate(
        "stopped at the cap\n(eta 2.8e-10)",
        (3200, 1000),
        (200, 220),
        fontsize=7.5,
        color=RED,
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.8},
    )
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "compare_scaling.png")


# README figures: 8.3 in wide at 200 dpi, shown at 830 px.
KONIES = dict(major_radius=10.0, minor_radius=1.0, B0=3.0, epsilon_B=0.1)  # q = 1.71 + 0.16 s, hydrogen at 2e19 m^-3, n = 6
CTOK_RHO = alfvex.mass_density(1e19, 2 * 1.00727647)  # deuterium, as in tests/test_continuum.py


def readme_tae():
    """The quick start of README.md: alfvex.summary and alfvex.plot_summary on the Koenies et al. (2018) torus."""
    s = (jnp.arange(200) + 0.5) / 200
    geo = alfvex.circular_torus(s=s, iota=1 / (1.71 + 0.16 * s), **KONIES)
    rho = alfvex.mass_density(2e19, 1.00727647)
    out = alfvex.summary(geo, alfvex.mode_family(6, 16, 5), rho, ions=(2e19, 1.00727647), ntheta=32, nzeta=4)
    with plt.rc_context({"font.size": 12}):  # the 11 in figure is shown at half size
        png = alfvex.plot_summary(out, OUT / "readme_tae.png", colors=256, dpi=150)
    Image.open(png).save(OUT / "readme_tae.webp", lossless=True, method=6)
    png.unlink()
    print("readme_tae.webp", (OUT / "readme_tae.webp").stat().st_size // 1024, "KB")


def readme_continuum():
    """ALFVEX continua against STELLGAP: CTOK (tokamak, n = 2) and the precise QA of Knyazev et al. (2026, n = 1 family)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 3.6), layout="constrained")
    geo = alfvex.read_boozmn(DATA / "boozmn_ctok.nc")
    f = np.asarray(alfvex.continuum(geo, alfvex.mode_family(2, 12), CTOK_RHO)) / 1e3
    ref = np.load(DATA / "stellgap_ctok_edge_continuum.npz")
    s_ref = ref["s"] - 0.01  # STELLGAP labels its surfaces one cell outward (tests/test_continuum.py)
    fx = knyazev_ref.load()
    s_qa = fx["sg_s"] - 0.02
    s_qa = s_qa[(s_qa > fx["g_s"][0]) & (s_qa < fx["g_s"][-1])]
    f_qa = knyazev_ref.continuum_khz(fx, knyazev_ref.geometry_half(fx).interpolate(s_qa))
    sg_qa = fx["sg_khz"][np.isin(fx["sg_s"] - 0.02, s_qa)]
    for ax, s, khz, sr, kr, top, title in (
        (a, geo.s, f, s_ref[::3], ref["khz"][::3], 900, "CTOK tokamak, $n = 2$, $m \\leq 12$"),
        (b, s_qa, f_qa, s_qa[::2], sg_qa[::2], 80, "precise QA, $N_{fp} = 2$, 162 harmonics"),
    ):
        ax.plot(np.asarray(s), khz, ".", color=BLUE, ms=1.6)
        ax.plot(np.repeat(sr, kr.shape[1]), np.ravel(kr), "o", mfc="none", mec=ORANGE, ms=3.2, mew=0.7)
        ax.set(xlim=(0, 1), ylim=(0, top), xlabel="$s$ (normalized toroidal flux)", title=title)
    b.axhline(knyazev_ref.GLOBAL_KHZ, color=DARK, lw=0.8, ls="--")
    label = {"fontsize": 8, "color": DARK, "bbox": {"fc": "white", "ec": "none", "pad": 1}}
    b.text(0.03, knyazev_ref.GLOBAL_KHZ + 1.5, "AE3D global mode, 30.3 kHz", **label)
    a.set_ylabel("frequency (kHz)")
    a.plot([], [], ".", color=BLUE, label="ALFVEX")
    a.plot([], [], "o", mfc="none", mec=ORANGE, label="STELLGAP")
    fig.legend(frameon=False, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, "readme_continuum.webp", colors=48, dpi=200)


def readme_eigenmodes():
    """AE3D's CTOK modes and the ALFVEX modes that match them (tests/test_eigen.py::test_ae3d_ctok_parity), and one structure."""
    from alfvex.continuum import generalized_eigh
    from alfvex.eigen import dense, global_matrices

    geo = alfvex.read_boozmn(DATA / "boozmn_ctok.nc").full_mesh()  # AE3D's 99 surfaces, the last one extrapolated
    geo = jax.tree_util.tree_map(lambda x: jnp.concatenate([x, 2 * x[-1:] - x[-2:-1]]) if x.ndim and x.shape[0] == 98 else x, geo)
    h = alfvex.mode_family(2, 12)
    F, G = (np.asarray(dense(m)) for m in global_matrices(geo, h, CTOK_RHO, 32, 4))
    w, x = (np.asarray(v) for v in generalized_eigh(F, G))
    khz = np.sqrt(np.abs(w)) / 2e3 / np.pi
    ref = np.load(DATA / "ae3d_ctok_modes.npz")
    v = ref["vectors"].astype(float)  # (modes, surfaces, harmonics)
    y = x.T.reshape(len(w), len(geo.s), len(h))
    flat = v.reshape(len(v), -1)
    best = (np.abs(flat @ x) / np.linalg.norm(flat, axis=1)[:, None] / np.linalg.norm(x, axis=0)).argmax(1)
    cont = np.asarray(alfvex.continuum(geo, h, CTOK_RHO)) / 1e3
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 3.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]})
    a.plot(np.asarray(geo.s), cont, ".", color="#c4c4c4", ms=1.6)
    extent = lambda u: np.asarray(geo.s)[(u**2).sum(1) > 0.5 * (u**2).sum(1).max()][[0, -1]]  # noqa: E731  half-power radii
    for k, (f_ref, j) in enumerate(zip(ref["khz"], best, strict=True)):
        if k == 0:  # AE3D's TAE: its best nodal match (272.8 kHz) is not a match, so only AE3D's frequency is drawn
            a.plot(extent(v[0]), [f_ref] * 2, color=ORANGE, lw=2.2, solid_capstyle="butt")
            a.annotate("AE3D TAE, not reproduced", (extent(v[0])[0], f_ref), (0, 5), textcoords="offset points", fontsize=8, color=DARK)
            continue
        a.plot(extent(y[j]), [khz[j]] * 2, color=BLUE, lw=2.2, solid_capstyle="butt", label="ALFVEX" if k == 1 else None)
        a.plot(extent(y[j]), [f_ref] * 2, color=ORANGE, lw=2.2, solid_capstyle="butt", label="AE3D" if k == 1 else None)
    a.set(xlim=(0, 1), ylim=(0, 900), xlabel="$s$", ylabel="frequency (kHz)", title="CTOK, $n = 2$: global modes on the continuum")
    a.legend(frameon=False, loc="upper left", fontsize=8.5)
    k = 2  # AE3D 384.13 kHz
    mine, theirs = y[best[k]], v[k]
    mine = mine * np.sign(np.sum(mine * theirs))
    for j in np.argsort(-np.abs(theirs).max(0))[:3]:
        colour = (BLUE, GREEN, PURPLE)[list(np.argsort(-np.abs(theirs).max(0))[:3]).index(j)]
        a_m = int(h[j][0])
        b.plot(np.asarray(geo.s), mine[:, j] / np.abs(mine).max(), color=colour, lw=1.8, label=f"$m = {a_m}$")
        b.plot(np.asarray(geo.s), theirs[:, j] / np.abs(theirs).max(), color=colour, lw=1.2, ls="--")
    b.plot([], [], color=DARK, ls="--", lw=1.2, label="AE3D")
    b.axhline(0, color="#c4c4c4", lw=0.6)
    b.set(xlim=(0, 1), xlabel="$s$", ylabel="$\\phi_{m,2}$ (normalized)")
    b.set_title(f"ALFVEX {khz[best[k]]:.1f} kHz, AE3D {ref['khz'][k]:.1f} kHz", fontsize=10)
    b.legend(frameon=False, fontsize=8.5)
    save(fig, "readme_eigenmodes.webp", colors=48, dpi=200)


def readme_drive():
    """Passing fast-ion drive of the Koenies et al. (2018) TAE, as in examples/koenies_tae_drive.py."""
    s = (jnp.arange(200) + 0.5) / 200
    r = jnp.sqrt(s)
    c0, c1, c2, c3 = 0.49123, 0.298228, 0.198739, 0.521298
    density = 1.44131e17 * c3 * jnp.exp(-(c2 / c1) * jnp.tanh((r - c0) / c2))  # eq. 1 of the paper
    mode = jnp.exp(-(((r - 0.5) / 0.0425) ** 2) / 2)
    geo = alfvex.circular_torus(s=s, iota=1 / (1.71 + 0.16 * s), **KONIES)
    rho, omega = alfvex.mass_density(2e19, 1.00727647), 4.0e5
    t = np.linspace(25.0, 400.0, 31)
    phi = jnp.stack([mode, mode], axis=1)
    drive = lambda kev: alfvex.growth_rate(
        omega, phi, geo, ((10, 6), (11, 6)), alfvex.FastIons(density, kev * 1e3), rho, helical=0, nzeta=1
    )  # noqa: E731
    gamma = np.array([drive(k) for k in t])
    zow = {82: 4.26, 139: 14.60, 163: 19.98, 191: 25.17}  # CAS3D-K (ZOW), fig. 1a of Koenies et al. (2018)
    fig, ax = plt.subplots(figsize=(5.6, 3.3), constrained_layout=True)
    ax.axvspan(200, 400, color="#efefef", lw=0)
    ax.text(300, 3, "$\\gamma/\\omega > 4\\%$:\nfrozen-mode drive\nless reliable", ha="center", fontsize=8, color=DARK)
    ax.plot(t, gamma / 1e3, color=BLUE, lw=2, label="ALFVEX, zero orbit width, passing ions")
    ax.plot(list(zow), list(zow.values()), "o", color=ORANGE, ms=6, label="CAS3D-K, zero orbit width")
    ax.set(xlim=(0, 400), ylim=(0, None), xlabel="fast-ion temperature $T_f$ (keV)", ylabel="growth rate $\\gamma$ (10$^3$ s$^{-1}$)")
    percent = (lambda g: 1e3 * g / omega * 100, lambda p: p * omega / 100 / 1e3)  # 10^3 / s <-> gamma / omega in %
    ax.secondary_yaxis("right", functions=percent).set_ylabel("$\\gamma/\\omega$ (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    save(fig, "readme_drive.webp", colors=48, dpi=200)


README = (readme_tae, readme_continuum, readme_eigenmodes, readme_drive)


if __name__ == "__main__":
    for make in (fig_tae_gap, fig_gap_families, fig_schematic, fig_basis, fig_axis, fig_ritz, agreement, scaling, *README):
        make()
