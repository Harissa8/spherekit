"""GPU checks: run automatically when CUDA is available (skipped on CPU-only machines and CI).

On Colab (Runtime > Change runtime type > GPU), in a cell:
    !git clone https://github.com/Harissa8/spherekit
    %cd spherekit
    !pip install -q -e ".[dev]"
    !pytest tests/test_cuda.py -v
"""

import pytest
import torch
from torch.distributions import kl_divergence

from spherekit import (
    HypersphericalUniform,
    PowerSpherical,
    VonMisesFisher,
    bessel_ratio,
    log_iv,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
CUDA = torch.device("cuda")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("v", [0.5, 7.0, 383.0, 1023.0])
def test_bessel_matches_cpu(v, dtype):
    k = torch.tensor([0.0, 1e-3, 1.0, 10.0, 100.0, 1e3, 1e5], dtype=dtype)
    k_gpu = k.to(CUDA).requires_grad_()
    out = log_iv(v, k_gpu[1:])
    out.sum().backward()
    assert out.device.type == "cuda" and out.dtype == dtype
    torch.testing.assert_close(out.cpu(), log_iv(v, k[1:]))
    torch.testing.assert_close(bessel_ratio(v, k_gpu).detach().cpu(), bessel_ratio(v, k))
    assert torch.isfinite(k_gpu.grad[1:]).all()


@pytest.mark.parametrize("cls", [VonMisesFisher, PowerSpherical])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_distributions_on_gpu(cls, dtype):
    d = 768
    raw_mu = torch.randn(4, d, dtype=dtype, device=CUDA, requires_grad=True)
    raw_kappa = torch.tensor([0.0, 3.0, 6.0, 9.0], dtype=dtype, device=CUDA, requires_grad=True)
    p = cls(raw_mu / raw_mu.norm(dim=-1, keepdim=True), raw_kappa.exp())
    x = p.rsample((128,))
    assert x.device.type == "cuda" and x.shape == (128, 4, d)
    loss = p.log_prob(x).mean() + p.entropy().sum()
    loss = loss + kl_divergence(p, HypersphericalUniform(d, dtype=dtype, device=CUDA)).sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(raw_mu.grad).all() and torch.isfinite(raw_kappa.grad).all()
    # same numbers as on CPU
    p_cpu = cls(p.loc.detach().cpu(), p.concentration.detach().cpu())
    torch.testing.assert_close(p.log_prob(x).detach().cpu(), p_cpu.log_prob(x.detach().cpu()))


def test_vmf_weighted_sampler_on_gpu():
    kappa = torch.full((2,), 20.0, device=CUDA, requires_grad=True)
    mu = torch.nn.functional.normalize(torch.randn(2, 16, device=CUDA), dim=-1)
    x, weight = VonMisesFisher(mu, kappa).rsample_with_weight((256,))
    assert x.device.type == "cuda" and weight.device.type == "cuda"
    ((x * mu).sum(-1) * weight).mean().backward()
    assert torch.isfinite(kappa.grad).all()
