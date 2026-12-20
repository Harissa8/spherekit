# spherekit

Numerically stable hyperspherical distributions for PyTorch, plus a benchmark of how well
they capture uncertainty in foundation-model embeddings.

> Status: early prototype. Benchmarks and experiments are next.

## Idea

After L2 normalization, an embedding from CLIP, DINOv2 or an MRI encoder is a point on a
high-dimensional sphere (d = 384–1024). A probabilistic embedding replaces that point with a
distribution on the sphere: a mean direction `mu` (where) and a concentration `kappa` (how sure).
`spherekit` implements these distributions with a `torch.distributions` API, keeps them
numerically stable at real embedding sizes, and benchmarks them.

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Usage

```python
import torch
from torch.distributions import kl_divergence
from spherekit import HypersphericalUniform, PowerSpherical, VonMisesFisher

d = 768
mu = torch.nn.functional.normalize(torch.randn(d), dim=0)

p = PowerSpherical(mu, torch.tensor(100.0))
x = p.rsample((1000,))  # (1000, 768), exact reparameterized sampler
p.log_prob(x)  # stable at any d and kappa (lgamma only, no Bessel)
kl_divergence(p, HypersphericalUniform(d))

q = VonMisesFisher(mu, torch.tensor(100.0))
q.log_prob(x)  # stable log I_v in pure torch: GPU + autograd
x, weight = q.rsample_with_weight((1000,))  # unbiased gradients for mu and kappa
loss = (f(x) * weight).mean()  # f: any per-sample loss
```

### Stable Bessel functions

`log_iv(v, k)` computes log I_v(k) for any order and argument, with gradients, in pure torch.
It uses the Debye uniform asymptotic expansion for large orders (the embedding regime,
v = d/2 - 1 ~ 200-500), and a power series or large-argument expansion for small orders.
Tested against mpmath to < 1e-9 relative error for d from 2 to 2048 and kappa from 1e-3 to 1e5.
For comparison, `scipy.special.ive` returns `-inf` at d = 768 for kappa <= 1.

## Implemented

| Distribution | log_prob | rsample | entropy | KL |
|---|---|---|---|---|
| `HypersphericalUniform` | ✅ | sample only | ✅ | — |
| `PowerSpherical` | ✅ | ✅ (exact, no rejection) | ✅ | vs. Uniform |
| `VonMisesFisher` | ✅ | ✅ (Wood 1994, with gradient correction) | ✅ | vs. Uniform, vs. vMF |

## References

- N. De Cao, W. Aziz. *The Power Spherical distribution.* arXiv:2006.04437, 2020.
- M. Kirchhof, E. Kasneci, S. J. Oh. *Probabilistic Contrastive Learning Recovers the Correct
  Aleatoric Uncertainty of Ambiguous Inputs.* ICML 2023.
- A. T. A. Wood. *Simulation of the von Mises Fisher distribution.* 1994.
- C. Naesseth, F. Ruiz, S. Linderman, D. Blei. *Reparameterization Gradients through
  Acceptance-Rejection Sampling Algorithms.* AISTATS 2017.
- T. R. Davidson, L. Falorsi, N. De Cao, T. Kipf, J. M. Tomczak. *Hyperspherical Variational
  Auto-Encoders.* UAI 2018.
- NIST DLMF §10.41 (uniform asymptotic expansions of I_v).
