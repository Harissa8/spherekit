# spherekit

[![ci](https://github.com/Harissa8/spherekit/actions/workflows/ci.yml/badge.svg)](https://github.com/Harissa8/spherekit/actions/workflows/ci.yml)

**Numerically stable probability distributions on the hypersphere, for PyTorch, built for
uncertainty in foundation-model embeddings.**

`spherekit` gives you `HypersphericalUniform`, `VonMisesFisher` and `PowerSpherical` with a
`torch.distributions` API (`log_prob`, `rsample`, `entropy`, `kl_divergence`). They stay
correct at real embedding sizes (d = 384–2048) and extreme concentrations (κ up to 1e5), in
float32 and float64, with gradients. Everything is pure PyTorch and creates tensors on the
input's device, so it should run on GPU. A CUDA test suite exists (`tests/test_cuda.py`) but
has not yet run on a GPU: CI is CPU-only.

> **Status:** early prototype. The distributions are done and tested (146 CPU tests, plus 13 GPU tests).
> Benchmarks on real embeddings and brain MRI are next, see the [Roadmap](#roadmap).

<p align="center"><img src="docs/figures/point_vs_distribution.png" width="820"></p>

---

## Contents

1. [The idea: an embedding is a point on a sphere](#1-the-idea-an-embedding-is-a-point-on-a-sphere)
2. [Three distributions on the sphere](#2-three-distributions-on-the-sphere)
3. [Why high dimensions are hard](#3-why-high-dimensions-are-hard)
4. [How spherekit computes the Bessel function](#4-how-spherekit-computes-the-bessel-function)
5. [Sampling, geometrically](#5-sampling-geometrically)
6. [Gradients through a rejection sampler](#6-gradients-through-a-rejection-sampler)
7. [Install and usage](#7-install-and-usage)
8. [How it is tested](#8-how-it-is-tested)
9. [Roadmap](#roadmap) · [Limitations](#limitations) · [References](#references)

---

## 1. The idea: an embedding is a point on a sphere

Encoders like CLIP, DINOv2 or a brain-MRI model map each input to a vector. Almost every
pipeline then L2-normalizes it, which means every embedding lives on the **unit sphere**
$S^{d-1} = \lbrace x \in \mathbb{R}^d : \lVert x \rVert = 1 \rbrace$, and similarity is the
cosine $\mu^\top x$.

A normal encoder gives **one point** per input. It never says *"I'm not sure"*: a sharp scan and a
blurry, artefact-ridden one both get a single confident point (left in the figure above).

A **probabilistic embedding** gives a *distribution* on the sphere per input (right):

* a **mean direction** μ: *where* the input sits,
* a **concentration** κ ≥ 0: *how sure* the model is. High κ is a tight cloud, low κ a wide one.

The kind of uncertainty this targets is **aleatoric**: ambiguity in the input itself (noise,
blur, motion artefacts). More training data cannot remove it, so the model should report it.
A practical question this repo builds towards: **does κ drop when a brain scan gets worse?**

To do that you need distributions on the sphere that are correct, differentiable and stable
at d ≈ 768. That is what this library is.

## 2. Three distributions on the sphere

<p align="center"><img src="docs/figures/sphere_kappa.png" width="900"></p>

**Uniform.** Every direction equally likely. Its density is one over the sphere's area:

```math
p(x) = \frac{1}{|S^{d-1}|}, \qquad |S^{d-1}| = \frac{2\pi^{d/2}}{\Gamma(d/2)}
```

**von Mises–Fisher (vMF)**, the "Gaussian of the sphere":

```math
p(x \mid \mu, \kappa) = C_d(\kappa)\, e^{\kappa\, \mu^\top x},
\qquad
C_d(\kappa) = \frac{\kappa^{d/2-1}}{(2\pi)^{d/2}\, I_{d/2-1}(\kappa)}
```

The density only depends on the cosine $w = \mu^\top x$. κ = 0 gives back the uniform
distribution, and κ → ∞ gives a point mass at μ. $I_v$ is the **modified Bessel function of
the first kind**. It is the source of every numerical problem below.

**Power Spherical** (De Cao & Aziz, 2020), a vMF look-alike designed to avoid Bessel functions:

```math
p(x \mid \mu, \kappa) \propto (1 + \mu^\top x)^{\kappa},
\qquad
\log Z = (\alpha+\beta)\log 2 + \beta \log \pi + \log\Gamma(\alpha) - \log\Gamma(\alpha+\beta)
```

with $\alpha = \tfrac{d-1}{2} + \kappa$ and $\beta = \tfrac{d-1}{2}$. The normalizer needs only
`lgamma`, so it is stable for any d and κ, and its sampler is exact. At matched spread the two
are almost the same distribution:

<p align="center"><img src="docs/figures/vmf_vs_power_spherical.png" width="900"></p>

## 3. Why high dimensions are hard

**Random directions are almost orthogonal.** For two uniform random unit vectors in d
dimensions, the cosine $w$ has density $\propto (1-w^2)^{(d-3)/2}$. At d = 768 it sits in a
narrow spike around 0 (left). This is *concentration of measure*.

**So κ must scale with d.** For the same tightness E[μᵀx] = 0.5, a vMF needs κ ≈ 2 at d = 3 but
κ ≈ 500 at d = 768 (right). Realistic embedding uncertainty lives at **large order and large
argument** of the Bessel function at the same time.

<p align="center"><img src="docs/figures/high_dim.png" width="960"></p>

**That is where standard tools break.** At d = 768 the order is $v = d/2 - 1 = 383$. Then
$I_{383}(1) \approx 10^{-940}$ and $I_{383}(10^5) \approx 10^{43\,000}$, far outside float64
(about $10^{\pm 308}$). PyTorch only ships orders 0 and 1 (`i0e`, `i1e`). SciPy has any order
but no autograd and no GPU. And even its exponentially scaled `ive` underflows:

<p align="center"><img src="docs/figures/bessel_stability.png" width="1000"></p>

Each cell is one (d, κ). Grey ✕ means the method returned `inf` or `nan`. Colour is the relative
error of log I_v against 50-digit mpmath, and lighter is better.

* **Naive** `log(iv)`: fails in 51 of 88 cells, from overflow at large κ and underflow at large d.
* **Scaled** `log(ive) + κ`: fails in 20 of 88 cells. That is exactly the embedding regime (d ≥ 256, small-to-moderate κ).
* **spherekit**: fails in 0 cells. Error is at machine precision in float64 and ~1e-7 in float32, which is float32's own precision. Beyond this grid, a fine sweep over every d from 2 to 80 (plus d up to 2048) and 100 κ values from 1e-3 to 1e5 finds a worst float64 error of **3e-14**.

## 4. How spherekit computes the Bessel function

**Step 1: compute a quantity that cannot overflow.** spherekit never forms $I_v$ itself. It
works with

```math
f_v(\kappa) = \log I_v(\kappa) - v \log \kappa
```

This is finite at κ = 0, where $f_v(0) = -v\log 2 - \log\Gamma(v+1)$. The vMF normalizer is
simply $\log C_d(\kappa) = -\tfrac{d}{2}\log(2\pi) - f_v(\kappa)$, with no `inf − inf` when κ → 0.

**Step 2: pick the expansion that is accurate in each regime.**

| regime | method |
|---|---|
| v ≥ 32 (d ≥ 66, the embedding regime), any κ | **Debye uniform asymptotic expansion** (DLMF 10.41), 10 terms |
| v < 32, κ ≤ 60 | power series, summed in log space (`logsumexp`): all terms positive, no cancellation |
| 8 ≤ v < 32, κ > 60 | Debye (here z = κ/v ≥ 2, where the expansion is most accurate) |
| v < 8, κ > 60 | large-argument (Hankel) expansion |

Truncated Debye is weakest at moderate order with z = κ/v ≈ 1 (it reached 9e-10 at d = 18).
The power series covers exactly that zone. Raising the Debye threshold alone would not
work, because the Hankel expansion needs κ ≫ v² to be accurate.

The Debye expansion, with $z = \kappa / v$ and $t = 1/\sqrt{1+z^2}$:

```math
I_v(vz) \sim \frac{e^{v\eta}}{\sqrt{2\pi v}\,(1+z^2)^{1/4}} \sum_{k\ge 0} \frac{u_k(t)}{v^k},
\qquad
\eta = \sqrt{1+z^2} + \log\frac{z}{1+\sqrt{1+z^2}}
```

The correction polynomials $u_k(t)$ are generated *exactly*, with rational arithmetic, from
their recurrence. They are not copied by hand from a table.

**Step 3: gradients for free.** The derivative is the Bessel ratio

```math
\frac{d}{d\kappa} f_v(\kappa) = \frac{I_{v+1}(\kappa)}{I_v(\kappa)} = A_{2v+2}(\kappa)
```

This is also the vMF mean resultant length E[μᵀx]. spherekit implements a custom
`torch.autograd.Function` whose backward pass returns this ratio, computed stably as
$\kappa\, e^{f_{v+1} - f_v}$. All of this is computed in float64 internally, so float32 inputs
are safe.

A **continued fraction** for the ratio (Gauss/Perron) is included too, as an independent
cross-check (they agree to 1e-11). SciPy is kept only as a benchmark baseline.

## 5. Sampling, geometrically

Both samplers use the same three-step geometry: sample *around the north pole* $e_1$, then
move the result to μ.

<p align="center"><img src="docs/figures/sampling_geometry.png" width="520"></p>

1. **Draw the cosine** $w = \mu^\top x$ from its 1-D distribution.
   * Power Spherical: $t \sim \mathrm{Beta}(\alpha, \beta)$, $w = 2t - 1$. This is exact and reparameterizable.
   * vMF: Wood's (1994) rejection sampler with a Beta proposal.
2. **Draw a direction** $v$ uniformly in the $(d-2)$-sphere orthogonal to $e_1$, and set
   $y = (w,\ \sqrt{1-w^2}\, v)$.
3. **Reflect** $e_1 \to \mu$ with a Householder matrix $H = I - 2uu^\top$, where
   $u = (e_1 - \mu)/\lVert e_1 - \mu \rVert$. This costs O(d), never forms a d × d matrix, and
   preserves angles, so $\mu^\top (Hy) = e_1^\top y = w$.

## 6. Gradients through a rejection sampler

To *learn* κ with a sampled loss you need $\partial/\partial\kappa\ \mathbb{E}[f(x)]$. With a
rejection sampler, differentiating the accepted sample (the "reparameterization trick") is
**not enough**. Which proposals get accepted also depends on κ, and that adds a second
gradient term (Naesseth et al., 2017):

```math
\nabla_\kappa \mathbb{E}[f(x)]
= \underbrace{\mathbb{E}\big[\nabla_\kappa f(h(\varepsilon, \kappa))\big]}_{\text{reparameterization}}
+ \underbrace{\mathbb{E}\big[f(x)\, \nabla_\kappa \log \tfrac{q(h(\varepsilon,\kappa);\kappa)}{r(h(\varepsilon,\kappa);\kappa)}\big]}_{\text{correction}}
```

We measured how much the correction matters, against the exact derivative of E[μᵀx]:

<p align="center"><img src="docs/figures/kappa_gradient_bias.png" width="720"></p>

Without the correction, the κ-gradient is too small. The bias depends on both d and κ. It is
largest around κ ≈ d (**−30% at d = 3**, −5% at d = 16) and smaller for looser or tighter
distributions (−14% and −8% at d = 3 for κ = d/4 and 4d). It drops to about 1% or less from
d = 64 on and is negligible at d = 256. spherekit provides both:

* `rsample()` gives the reparameterization term only. It is cheap, exact for μ, and fine at embedding scale.
* `rsample_with_weight()` also returns a **weight whose value is exactly 1** and whose gradient is
  the correction term. Write your loss as `(f(x) * weight).mean()` and the gradients for both μ and κ are unbiased.

Power Spherical has no rejection step, so its `rsample()` is unbiased for both parameters. That
is a good reason to prefer it when you learn κ end-to-end.

## 7. Install and usage

```bash
git clone https://github.com/Harissa8/spherekit && cd spherekit
pip install -e ".[dev]"      # Python >= 3.11, PyTorch >= 2.1
pytest
```

```python
import torch
from torch.distributions import kl_divergence
from spherekit import HypersphericalUniform, PowerSpherical, VonMisesFisher, log_iv

d = 768
mu = torch.nn.functional.normalize(torch.randn(d), dim=0)

# Power Spherical: exact reparameterized sampler, lgamma-only normalizer
p = PowerSpherical(mu, torch.tensor(500.0))
x = p.rsample((1000,))  # (1000, 768)
p.log_prob(x), p.entropy(), kl_divergence(p, HypersphericalUniform(d))

# von Mises-Fisher: stable at any d and kappa, with gradients
kappa = torch.tensor(500.0, requires_grad=True)
q = VonMisesFisher(mu, kappa)
q.log_prob(x)  # stable log-normalizer
q.mean  # = A_d(kappa) * mu
kl_divergence(q, VonMisesFisher(-mu, torch.tensor(10.0)))

# unbiased gradients for mu AND kappa through the rejection sampler
x, weight = q.rsample_with_weight((1000,))
loss = ((x @ mu) * weight).mean()  # any per-sample loss f(x), times weight
loss.backward()  # kappa.grad is now unbiased

# the Bessel function on its own, differentiable
log_iv(383.0, torch.tensor([1e-3, 1.0, 1e5]))
```

| | `log_prob` | `rsample` | `mean` | `entropy` | KL |
|---|---|---|---|---|---|
| `HypersphericalUniform` | ✅ | sample only | ✅ | ✅ | — |
| `PowerSpherical` | ✅ | ✅ exact | ✅ | ✅ | vs. Uniform |
| `VonMisesFisher` | ✅ | ✅ Wood + correction | ✅ | ✅ | vs. Uniform, vs. vMF |

All classes support batch shapes, `expand`, and argument validation (points must be unit
vectors and κ ≥ 0).

## 8. How it is tested

146 tests (`pytest`, about 25 s on a laptop CPU; 13 more GPU tests run when CUDA is available) check correctness **against independent ground
truth**, not against the code's own formulas:

* **Bessel vs. 50-digit mpmath** on 21 dimensions from 2 to 2048 (dense around both method switches) and 15 κ values from 1e-3 to 1e5: relative error < 1e-12. The ratio matches the continued fraction, and `gradcheck` passes.
* **Densities integrate to 1.** This is checked by numerical integration on S² and by Monte Carlo importance sampling at d = 5, 16, 64.
* **vMF `log_prob` matches `scipy.stats.vonmises_fisher`**, and Power Spherical matches the reference `power-spherical` package.
* **Samples match theory.** Sample mean resultant length equals $A_d(\kappa)$, and Monte Carlo entropy and KL equal the closed forms.
* **Gradients.** κ-gradients through `rsample_with_weight` are unbiased within 5 standard errors, and the bias of plain `rsample` is pinned by a test.
* **Embedding scale.** float32 values and gradients stay finite at d = 1024 with κ = 1e4, and at d = 2048 with κ = 1e5.

All figures in this README come from real computations: `python scripts/make_readme_figures.py`
(fixed seeds).

## Roadmap

- [x] Uniform, Power Spherical, von Mises–Fisher with a `torch.distributions` API
- [x] Stable pure-torch log-Bessel with gradients; unbiased rejection-sampler gradients
- [ ] **E1. Stability benchmark:** the full heatmap above, plus gradient failures and speed, on CPU and GPU
- [ ] **E2. Fitting real embeddings:** maximum-likelihood vMF and Power Spherical fits to CLIP and DINOv2 embeddings, held-out log-likelihood
- [ ] **E3. Probabilistic head:** a small head on a frozen encoder predicts (μ, κ). Does κ track blur and noise?
- [ ] **E4. Brain MRI:** the same question for T1 scans with noise, blur, motion and bias-field artefacts
- [ ] Tutorial notebook

## Limitations

* `rsample()` for vMF is biased for κ in low dimensions (see §6). Use `rsample_with_weight()` or Power Spherical when you learn κ.
* Only closed-form KL pairs are registered (vMF–vMF, vMF–Uniform, Power Spherical–Uniform).
* Out of scope for now: mixtures, normalizing flows on spheres, and epistemic uncertainty.

## References

1. N. De Cao, W. Aziz. *The Power Spherical distribution.* arXiv:2006.04437, 2020.
2. A. T. A. Wood. *Simulation of the von Mises Fisher distribution.* Communications in Statistics – Simulation and Computation, 1994.
3. C. Naesseth, F. Ruiz, S. Linderman, D. Blei. *Reparameterization Gradients through Acceptance-Rejection Sampling Algorithms.* AISTATS 2017.
4. T. R. Davidson, L. Falorsi, N. De Cao, T. Kipf, J. M. Tomczak. *Hyperspherical Variational Auto-Encoders.* UAI 2018.
5. M. Kirchhof, E. Kasneci, S. J. Oh. *Probabilistic Contrastive Learning Recovers the Correct Aleatoric Uncertainty of Ambiguous Inputs.* ICML 2023.
6. M. Kirchhof, B. Mucsányi, S. J. Oh, E. Kasneci. *A Representation Learning Benchmark for Transferable Uncertainty Estimates.* NeurIPS 2023 Datasets & Benchmarks.
7. A. Banerjee, I. Dhillon, J. Ghosh, S. Sra. *Clustering on the Unit Hypersphere using von Mises-Fisher Distributions.* JMLR 2005.
8. NIST Digital Library of Mathematical Functions, §10.40–10.41 (asymptotic expansions of $I_v$).

## License

MIT
