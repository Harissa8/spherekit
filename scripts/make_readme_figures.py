"""Generate the figures used in README.md (saved to docs/figures/). Fixed seeds.

Run:  python scripts/make_readme_figures.py
"""

import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath  # noqa: E402
import numpy as np  # noqa: E402
import scipy.special as sp  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from spherekit import HypersphericalUniform, VonMisesFisher, bessel_ratio, log_iv  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- palette (validated reference palette, light mode) -------------------------------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # >= step 250 for discrete marks
FAIL = "#bdbdbd"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "lines.linewidth": 2,
    }
)
F64 = torch.float64


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def unit(v):
    v = torch.as_tensor(v, dtype=F64)
    return v / v.norm()


# ---- 3D helpers ----------------------------------------------------------------------------
def sphere_axes(ax, elev=18, azim=35):
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 20j]
    ax.plot_wireframe(
        np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=GRID, lw=0.4, alpha=0.7
    )
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_zlim(-1, 1)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)


def front(x, elev=18, azim=35):
    """Mask of points on the visible hemisphere (so the back side does not clutter)."""
    e, a = math.radians(elev), math.radians(azim)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return x @ view > -0.15


def arrow3d(ax, mu, color=TEXT, label=None):
    mu = 1.45 * np.asarray(mu)
    ax.quiver(0, 0, 0, *mu, color=color, lw=2.2, arrow_length_ratio=0.1)
    if label:
        ax.text(*(1.12 * mu), label, color=TEXT, fontsize=14, ha="center")


# ---- Figure 1: kappa controls the spread -----------------------------------------------------
def fig_sphere_kappa():
    torch.manual_seed(0)
    mu = unit([0.3, 0.5, 0.81])
    fig = plt.figure(figsize=(12, 3.9))
    panels = [
        ("κ = 0  (uniform: no idea)", None),
        ("κ = 5  (unsure)", 5.0),
        ("κ = 50  (confident)", 50.0),
    ]
    for i, (title, kappa) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        sphere_axes(ax)
        if kappa is None:
            x = HypersphericalUniform(3, dtype=F64).sample((900,)).numpy()
        else:
            x = VonMisesFisher(mu, torch.tensor(kappa, dtype=F64)).sample((900,)).numpy()
        m = front(x)
        ax.scatter(*x[m].T, s=7, color=BLUE, alpha=0.75, depthshade=False, linewidths=0)
        if kappa is not None:
            arrow3d(ax, mu.numpy(), label="μ")
        ax.set_title(title, pad=0)
    fig.suptitle(
        "von Mises–Fisher samples on the sphere S²: μ says where, κ says how sure",
        color=TEXT,
        y=0.98,
    )
    save(fig, "sphere_kappa.png")


# ---- Figure 2: deterministic vs probabilistic embeddings -----------------------------------
def fig_point_vs_distribution():
    torch.manual_seed(1)
    items = [
        ("clean scan", unit([0.9, 0.1, 0.45]), 300.0, BLUE),
        ("noisy scan", unit([-0.2, 0.75, 0.62]), 40.0, ORANGE),
        ("ambiguous / heavily corrupted", unit([0.35, -0.6, 0.72]), 6.0, AQUA),
    ]
    fig = plt.figure(figsize=(10.5, 4.8))
    for j, title in enumerate(
        ["Usual encoder: one point per input", "Probabilistic: (μ, κ) per input"]
    ):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        sphere_axes(ax, elev=22, azim=20)
        for name, mu, kappa, color in items:
            if j == 0:
                ax.scatter(*mu.numpy(), s=70, color=color, depthshade=False, edgecolor="white")
            else:
                x = VonMisesFisher(mu, torch.tensor(kappa, dtype=F64)).sample((500,)).numpy()
                x = x[front(x, 22, 20)]
                ax.scatter(
                    *x.T,
                    s=6,
                    color=color,
                    alpha=0.7,
                    depthshade=False,
                    linewidths=0,
                    label=f"{name}  (κ = {kappa:g})",
                )
        ax.set_title(title, pad=0)
        if j == 1:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), fontsize=10, markerscale=3)
    save(fig, "point_vs_distribution.png")


# ---- Figure 3: geometry of the exact sampler (Householder reflection) ----------------------
def fig_sampling_geometry():
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.grid(False)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color=GRID, lw=1.5)
    e1 = np.array([1.0, 0.0])
    a = math.radians(115)
    mu = np.array([math.cos(a), math.sin(a)])
    u = (e1 - mu) / np.linalg.norm(e1 - mu)
    mirror = np.array([-u[1], u[0]])
    ax.plot(*np.c_[-1.25 * mirror, 1.25 * mirror], color=TEXT2, lw=1, ls="--")
    ax.text(*(-1.3 * mirror), "mirror  (⊥ u = e₁ − μ)", color=TEXT2, fontsize=10, ha="center")

    b = math.radians(28)  # sample y around e1, angle acos(w)
    y = np.array([math.cos(b), math.sin(b)])
    hy = y - 2 * (y @ u) * u

    def arrow(p, color, lw=2):
        ax.annotate("", xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))

    arrow(e1, TEXT2, 1.5)
    arrow(mu, TEXT)
    arrow(y, BLUE)
    arrow(hy, ORANGE)
    ax.annotate(
        "",
        xy=hy,
        xytext=y,
        arrowprops=dict(
            arrowstyle="->", color=TEXT2, lw=1, ls=":", connectionstyle="arc3,rad=0.25"
        ),
    )
    ax.text(1.06, -0.08, "e₁", color=TEXT, fontsize=13)
    ax.text(*(1.1 * mu), "μ", color=TEXT, fontsize=14, ha="center")
    ax.text(*(1.12 * y), "y", color=BLUE, fontsize=13)
    ax.text(*(1.13 * hy), "x = H y", color=ORANGE, fontsize=13, ha="center")
    arc = np.linspace(0, b, 50)
    ax.plot(0.35 * np.cos(arc), 0.35 * np.sin(arc), color=BLUE, lw=1.2)
    ax.text(0.42, 0.08, "w = cos θ", color=BLUE, fontsize=11)
    ax.set_xlim(-1.45, 1.45), ax.set_ylim(-1.45, 1.4)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "Sampling around e₁, then reflecting e₁ → μ\n"
        "1) draw w = μᵀx   2) draw a direction ⊥ e₁   3) x = H y,  H = I − 2uuᵀ",
        fontsize=11,
    )
    save(fig, "sampling_geometry.png")


# ---- Figure 4: what changes in high dimension ----------------------------------------------
def fig_high_dim():
    dims = [3, 16, 128, 768]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"wspace": 0.28})
    w = np.linspace(-1, 1, 4001)[1:-1]
    for d, c in zip(dims, ORDINAL, strict=True):
        logp = 0.5 * (d - 3) * np.log1p(-w * w)
        p = np.exp(logp - logp.max())
        p /= np.trapezoid(p, w)
        a1.plot(w, p, color=c)
        if d == 3:
            a1.text(0.6, p.max() + 0.25, "d = 3 (flat)", color=TEXT, fontsize=10)
        else:
            i = np.argmax((w > 0) & (p < 0.5 * p.max()))
            a1.text(w[i] + 0.03, p[i], f"d = {d}", color=TEXT, fontsize=10, va="center")
    a1.set_xlabel("cosine similarity w = μᵀx of two random unit vectors")
    a1.set_ylabel("density")
    a1.set_title("Uniform: random directions are almost orthogonal")
    a1.set_xlim(-1, 1)

    k = torch.logspace(-1, 4, 300, dtype=F64)
    for d, c in zip(dims, ORDINAL, strict=True):
        a = bessel_ratio(d / 2 - 1, k).numpy()
        a2.plot(k.numpy(), a, color=c)
        j = np.searchsorted(a, 0.5)
        a2.text(
            k[j].item() / 1.15,
            0.5,
            f"d = {d}",
            color=TEXT,
            fontsize=10,
            ha="right",
            va="center",
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    a2.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    a2.set_xscale("log")
    a2.set_xlabel("concentration κ")
    a2.set_ylabel("E[μᵀx]  (mean resultant length)")
    a2.set_title("vMF: the κ needed for the same tightness grows with d")
    a2.set_ylim(0, 1)
    save(fig, "high_dim.png")


# ---- Figure 5: vMF vs Power Spherical ------------------------------------------------------
def fig_vmf_vs_ps():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    w = np.linspace(-1, 1, 20001)[1:-1]
    for ax, (d, kappa) in zip(axes, [(3, 10.0), (768, 1000.0)], strict=True):
        a = bessel_ratio(d / 2 - 1, torch.tensor(kappa, dtype=F64)).item()
        kappa_ps = a * (d - 1) / (1 - a)  # same E[mu^T x]
        base = 0.5 * (d - 3) * np.log1p(-w * w)
        for logp, c, name in [
            (kappa * w + base, BLUE, f"von Mises–Fisher, κ = {kappa:g}"),
            (kappa_ps * np.log1p(w) + base, ORANGE, f"Power Spherical, κ = {kappa_ps:.0f}"),
        ]:
            p = np.exp(logp - logp.max())
            p /= np.trapezoid(p, w)
            ax.plot(w, p, color=c, label=name)
        lo = 0 if d == 3 else a - 0.12
        ax.set_xlim(lo, 1 if d == 3 else a + 0.12)
        ax.set_title(f"d = {d}  (both with E[μᵀx] = {a:.3f})")
        ax.set_xlabel("w = μᵀx")
        ax.set_ylabel("density of w")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
        ax.legend(fontsize=10, loc="upper left")
    fig.suptitle(
        "Power Spherical ≈ vMF, with a normalizer that needs only lgamma", color=TEXT, y=1.02
    )
    save(fig, "vmf_vs_power_spherical.png")


# ---- Figure 6: numerical stability heatmap -------------------------------------------------
DIMS = [3, 16, 18, 24, 32, 64, 256, 512, 768, 1024, 2048]
KAPPAS = [1e-3, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]


def _stability_grids():
    mpmath.mp.dps = 50
    ref = np.array(
        [[float(mpmath.log(mpmath.besseli(d / 2 - 1, k))) for k in KAPPAS] for d in DIMS]
    )
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        naive = np.array([[np.log(sp.iv(d / 2 - 1, k)) for k in KAPPAS] for d in DIMS])
        scaled = np.array([[np.log(sp.ive(d / 2 - 1, k)) + k for k in KAPPAS] for d in DIMS])
    ours = np.stack([log_iv(d / 2 - 1, torch.tensor(KAPPAS, dtype=F64)).numpy() for d in DIMS])
    ours32 = np.stack(
        [
            log_iv(d / 2 - 1, torch.tensor(KAPPAS, dtype=torch.float32)).double().numpy()
            for d in DIMS
        ]
    )
    out = {}
    for name, val in [
        ("naive: log(scipy iv)", naive),
        ("scaled: log(scipy ive) + κ", scaled),
        ("spherekit float64", ours),
        ("spherekit float32", ours32),
    ]:
        err = np.abs(val - ref) / np.maximum(1.0, np.abs(ref))
        err[~np.isfinite(val)] = np.nan  # failure
        out[name] = err
    return out


def fig_stability():
    grids = _stability_grids()
    cmap = LinearSegmentedColormap.from_list("seq", RAMP)
    cmap.set_bad(FAIL)
    norm = LogNorm(1e-16, 1e-1)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.4), sharey=True)
    for ax, (name, err) in zip(axes, grids.items(), strict=True):
        ax.grid(False)
        shown = np.clip(np.where(np.isnan(err), np.nan, np.maximum(err, 1e-16)), 1e-16, 1e-1)
        im = ax.imshow(
            np.ma.masked_invalid(shown), cmap=cmap, norm=norm, origin="lower", aspect="auto"
        )
        for i in range(len(DIMS)):
            for j in range(len(KAPPAS)):
                if np.isnan(err[i, j]):
                    ax.text(j, i, "✕", ha="center", va="center", color=TEXT, fontsize=10)
        n_fail = int(np.isnan(err).sum())
        ax.set_title(f"{name}\n{n_fail}/{err.size} cells fail (inf / nan)", fontsize=11)
        ax.set_xticks(range(len(KAPPAS)), [f"{k:g}" for k in KAPPAS], rotation=45)
        ax.set_xlabel("κ")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(DIMS)), DIMS)
    axes[0].set_ylabel("dimension d")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("relative error of log I_v(κ), v = d/2 − 1   (grey ✕ = fails)")
    fig.suptitle(
        "Where log-Bessel computations break (reference: 50-digit mpmath)", color=TEXT, y=1.04
    )
    save(fig, "bessel_stability.png")


# ---- Figure 7: kappa-gradient bias of the rejection sampler ---------------------------------
def fig_gradient_bias():
    torch.manual_seed(0)
    dims = [3, 4, 6, 8, 12, 16, 32, 64, 128, 256]
    scales = [(0.25, "κ = d / 4  (loose)"), (1.0, "κ = d"), (4.0, "κ = 4d  (tight)")]
    colors = ["#84b9f3", "#338ced", "#0e3d7e"]  # ordinal: loose -> tight
    n = 300_000
    res = {}  # (weighted, scale) -> list of (bias %, 2 s.e. %)
    for d in dims:
        mu = torch.zeros(d, dtype=F64)
        mu[0] = 1
        for scale, _ in scales:
            kappa = scale * d
            k = torch.tensor(kappa, dtype=F64, requires_grad=True)
            exact = torch.autograd.grad(bessel_ratio(d / 2 - 1, k), k)[0].item()
            for weighted in (False, True):
                kv = torch.full((n,), kappa, dtype=F64, requires_grad=True)
                p = VonMisesFisher(mu, kv)
                if weighted:
                    w, wt = p.sample_w_with_weight()
                    (w * wt).sum().backward()
                else:
                    w, _, _ = p._sample_w(torch.Size())
                    w.sum().backward()
                g = kv.grad
                res.setdefault((weighted, scale), []).append(
                    (
                        100 * (g.mean().item() - exact) / exact,
                        200 * g.std().item() / math.sqrt(n) / exact,
                    )
                )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    titles = ["rsample: reparameterization term only", "rsample_with_weight: with correction"]
    for ax, weighted, title in zip(axes, (False, True), titles, strict=True):
        ax.axhline(0, color=TEXT2, lw=1)
        for (scale, label), c in zip(scales, colors, strict=True):
            m = np.array(res[(weighted, scale)])
            ax.errorbar(
                dims,
                m[:, 0],
                yerr=m[:, 1],
                color=c,
                marker="o",
                ms=6,
                capsize=3,
                label=label,
                markeredgecolor="white",
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, dims)
        ax.set_xlabel("dimension d")
        ax.set_title(title)
    axes[0].set_ylabel("bias of d/dκ E[μᵀx]  (%)")
    axes[0].legend(fontsize=10, loc="lower right")
    fig.suptitle(
        "κ-gradient through Wood's rejection sampler: the bias depends on d and κ  "
        "(±2 s.e., n = 300k each)",
        color=TEXT,
        y=1.02,
    )
    save(fig, "kappa_gradient_bias.png")


if __name__ == "__main__":
    fig_sphere_kappa()
    fig_point_vs_distribution()
    fig_sampling_geometry()
    fig_high_dim()
    fig_vmf_vs_ps()
    fig_stability()
    fig_gradient_bias()
