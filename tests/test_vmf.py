import math

import pytest
import torch
from conftest import random_unit
from test_logprob_normalizes import _sphere_grid_s2
from torch.distributions import kl_divergence

from spherekit import (
    HypersphericalUniform,
    VonMisesFisher,
    bessel_ratio,
    log_sphere_surface_area,
)

F64 = torch.float64


def _kappa(x):
    return torch.tensor(x, dtype=F64)


@pytest.mark.parametrize("dim", [2, 3, 768])
def test_kappa_zero_is_uniform(dim):
    p = VonMisesFisher(random_unit(dim), _kappa(0.0))
    expected = torch.full((5,), -log_sphere_surface_area(dim), dtype=F64)
    torch.testing.assert_close(p.log_prob(random_unit(5, dim)), expected)
    torch.testing.assert_close(p.entropy(), _kappa(log_sphere_surface_area(dim)))


@pytest.mark.parametrize("kappa", [0.0, 0.5, 5.0, 50.0])
def test_integrates_to_one_on_s2(kappa):
    theta, phi, x, jac = _sphere_grid_s2()
    p = VonMisesFisher(random_unit(3), _kappa(kappa))
    density = p.log_prob(x).exp() * jac
    integral = torch.trapezoid(torch.trapezoid(density, phi, dim=1), theta)
    assert integral.item() == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("dim, kappa", [(5, 1.0), (16, 2.0), (64, 3.0)])
def test_normalizes_monte_carlo(dim, kappa):
    n = 400_000
    u = HypersphericalUniform(dim, dtype=F64)
    x = u.sample((n,))
    ratio = (VonMisesFisher(random_unit(dim), _kappa(kappa)).log_prob(x) - u.log_prob(x)).exp()
    assert abs(ratio.mean().item() - 1.0) < 5 * ratio.std().item() / math.sqrt(n)


@pytest.mark.parametrize("dim, kappa", [(3, 0.1), (3, 20.0), (10, 5.0), (64, 50.0)])
def test_log_prob_matches_scipy(dim, kappa):
    stats = pytest.importorskip("scipy.stats")
    if not hasattr(stats, "vonmises_fisher"):
        pytest.skip("scipy < 1.11")
    mu, x = random_unit(dim), random_unit(20, dim)
    ref = stats.vonmises_fisher(mu.numpy(), kappa).logpdf(x.numpy())
    ours = VonMisesFisher(mu, _kappa(kappa)).log_prob(x)
    torch.testing.assert_close(ours, torch.from_numpy(ref), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("dim, kappa", [(1024, 1e4), (2048, 1e5), (768, 1e-3)])
def test_float32_finite_at_embedding_scale(dim, kappa):
    raw_mu = torch.randn(dim, requires_grad=True)
    raw_kappa = torch.tensor(math.log(kappa), requires_grad=True)
    p = VonMisesFisher(raw_mu / raw_mu.norm(), raw_kappa.exp())
    x = p.rsample((64,))
    loss = p.log_prob(x).mean() + p.entropy()
    loss.backward()
    assert torch.isfinite(x).all() and torch.isfinite(loss)
    assert torch.isfinite(raw_mu.grad).all() and torch.isfinite(raw_kappa.grad)


def test_batch_shapes():
    p = VonMisesFisher(random_unit(4, 1, 8), torch.rand(3, dtype=F64) * 10)
    assert p.batch_shape == (4, 3)
    assert p.rsample((6,)).shape == (6, 4, 3, 8)
    x, wt = p.rsample_with_weight((6,))
    assert x.shape == (6, 4, 3, 8) and wt.shape == (6, 4, 3)
    assert p.log_prob(random_unit(4, 3, 8)).shape == (4, 3)
    assert p.mean.shape == (4, 3, 8)


@pytest.mark.parametrize(
    "dim, kappa, n",
    [(2, 3.0, 100_000), (3, 5.0, 100_000), (16, 10.0, 100_000), (768, 300.0, 20_000)],
)
def test_samples_match_theory(dim, kappa, n):
    mu = random_unit(dim)
    p = VonMisesFisher(mu, _kappa(kappa))
    x = p.rsample((n,))
    torch.testing.assert_close(x.norm(dim=-1), torch.ones(n, dtype=F64))
    w = x @ mu
    expected = bessel_ratio(dim / 2 - 1, _kappa(kappa)).item()
    assert w.mean().item() == pytest.approx(expected, abs=5 * w.std().item() / math.sqrt(n))
    torch.testing.assert_close(x.mean(0), p.mean, atol=5 / math.sqrt(n), rtol=0)


def test_entropy_matches_monte_carlo():
    p = VonMisesFisher(random_unit(10), _kappa(7.0))
    lp = p.log_prob(p.rsample((200_000,)))
    se = lp.std().item() / math.sqrt(2e5)
    assert (-lp.mean()).item() == pytest.approx(p.entropy().item(), abs=5 * se)


def test_kl_to_uniform():
    d = 12
    u = HypersphericalUniform(d, dtype=F64)
    assert kl_divergence(VonMisesFisher(random_unit(d), _kappa(0.0)), u).abs() < 1e-10
    p = VonMisesFisher(random_unit(d), _kappa(4.0))
    x = p.rsample((200_000,))
    mc = (p.log_prob(x) - u.log_prob(x)).mean()
    assert kl_divergence(p, u).item() == pytest.approx(mc.item(), abs=0.01)


def test_kl_vmf_vmf():
    d = 8
    mu_p, mu_q = random_unit(d), random_unit(d)
    p = VonMisesFisher(mu_p, _kappa(6.0))
    q = VonMisesFisher(mu_q, _kappa(2.0))
    assert kl_divergence(p, p).abs() < 1e-10
    x = p.rsample((200_000,))
    mc = p.log_prob(x) - q.log_prob(x)
    kl = kl_divergence(p, q)
    assert kl.item() > 0
    assert kl.item() == pytest.approx(mc.mean().item(), abs=5 * mc.std().item() / math.sqrt(2e5))


def _kappa_grad(dim, kappa, n, weighted):
    """Per-sample d/dkappa of E[mu^T x], plus the exact value d A_d / d kappa."""
    mu = torch.zeros(dim, dtype=F64)
    mu[0] = 1
    kv = torch.full((n,), kappa, dtype=F64, requires_grad=True)
    p = VonMisesFisher(mu, kv)
    if weighted:
        x, wt = p.rsample_with_weight()
        (x[:, 0] * wt).sum().backward()
    else:
        p.rsample()[:, 0].sum().backward()
    k = _kappa(kappa).requires_grad_()
    exact = torch.autograd.grad(bessel_ratio(dim / 2 - 1, k), k)[0].item()
    return kv.grad, exact


@pytest.mark.parametrize("dim, kappa", [(3, 2.0), (16, 10.0)])
def test_weighted_kappa_gradient_is_unbiased(dim, kappa):
    n = 200_000
    per, exact = _kappa_grad(dim, kappa, n, weighted=True)
    se = per.std().item() / math.sqrt(n)
    assert per.mean().item() == pytest.approx(exact, abs=5 * se)


def test_plain_rsample_kappa_gradient_is_biased_at_low_dim():
    # Documents the behaviour stated in the docstring: rsample alone underestimates at d = 3.
    n = 200_000
    per, exact = _kappa_grad(3, 2.0, n, weighted=False)
    se = per.std().item() / math.sqrt(n)
    assert exact - per.mean().item() > 20 * se


def test_weight_is_one_and_loc_grad_flows():
    raw = torch.randn(6, dtype=F64, requires_grad=True)
    p = VonMisesFisher(raw / raw.norm(), _kappa(3.0))
    x, wt = p.rsample_with_weight((256,))
    assert (wt == 1).all()
    (x @ random_unit(6) * wt).mean().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum() > 0


def test_validation_rejects_bad_args():
    with pytest.raises(ValueError):
        VonMisesFisher(torch.tensor([1.0, 1.0]), torch.tensor(1.0), validate_args=True)
    with pytest.raises(ValueError):
        VonMisesFisher(torch.tensor([1.0, 0.0]), torch.tensor(-1.0), validate_args=True)
