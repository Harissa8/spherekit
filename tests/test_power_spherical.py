import math

import pytest
import torch
from conftest import random_unit
from torch.distributions import kl_divergence

from spherekit import HypersphericalUniform, PowerSpherical, log_sphere_surface_area

F64 = torch.float64


@pytest.mark.parametrize("dim", [2, 3, 10, 768])
def test_kappa_zero_is_uniform(dim):
    p = PowerSpherical(random_unit(dim), torch.tensor(0.0, dtype=F64))
    x = random_unit(20, dim)
    torch.testing.assert_close(
        p.log_prob(x), torch.full((20,), -log_sphere_surface_area(dim), dtype=F64)
    )
    torch.testing.assert_close(p.entropy(), torch.tensor(log_sphere_surface_area(dim), dtype=F64))


def test_kappa_zero_at_antipode_is_not_nan():
    mu = torch.tensor([1.0, 0.0, 0.0], dtype=F64)
    assert torch.isfinite(PowerSpherical(mu, torch.tensor(0.0, dtype=F64)).log_prob(-mu))


@pytest.mark.parametrize("dim", [16, 512, 1024, 2048])
@pytest.mark.parametrize("kappa", [1e-3, 1.0, 1e3, 1e5])
def test_log_prob_finite_float32_large_dim_and_kappa(dim, kappa):
    mu = random_unit(dim, dtype=torch.float32)
    p = PowerSpherical(mu, torch.tensor(kappa))
    x = torch.cat([mu[None], random_unit(5, dim, dtype=torch.float32)])
    assert torch.isfinite(p.log_normalizer())
    assert torch.isfinite(p.log_prob(x)).all()
    assert torch.isfinite(p.entropy())


def test_batch_shapes():
    loc = random_unit(4, 1, 8)
    kappa = torch.rand(3, dtype=F64) * 10
    p = PowerSpherical(loc, kappa)
    assert p.batch_shape == (4, 3)
    assert p.rsample((6,)).shape == (6, 4, 3, 8)
    assert p.log_prob(random_unit(4, 3, 8)).shape == (4, 3)
    assert p.mean.shape == (4, 3, 8)


@pytest.mark.parametrize("dim, kappa", [(3, 5.0), (16, 10.0), (768, 300.0)])
def test_samples_match_theory(dim, kappa):
    mu = random_unit(dim)
    p = PowerSpherical(mu, torch.tensor(kappa, dtype=F64))
    x = p.rsample((100_000,))
    torch.testing.assert_close(x.norm(dim=-1), torch.ones(100_000, dtype=F64))
    # mean resultant length E[mu^T x] = kappa / (d - 1 + kappa)
    w = x @ mu
    expected = kappa / (dim - 1 + kappa)
    assert w.mean().item() == pytest.approx(expected, abs=5 * w.std().item() / math.sqrt(1e5))
    # the component orthogonal to mu should average to zero
    torch.testing.assert_close(x.mean(0), p.mean, atol=0.01, rtol=0)


def test_entropy_matches_monte_carlo():
    p = PowerSpherical(random_unit(10), torch.tensor(7.0, dtype=F64))
    lp = p.log_prob(p.rsample((200_000,)))
    assert (-lp.mean()).item() == pytest.approx(
        p.entropy().item(), abs=5 * lp.std().item() / math.sqrt(2e5)
    )


def test_kl_to_uniform():
    d = 12
    u = HypersphericalUniform(d, dtype=F64)
    assert (
        kl_divergence(PowerSpherical(random_unit(d), torch.tensor(0.0, dtype=F64)), u).abs() < 1e-10
    )
    p = PowerSpherical(random_unit(d), torch.tensor(4.0, dtype=F64))
    kl = kl_divergence(p, u)
    x = p.rsample((200_000,))
    mc = (p.log_prob(x) - u.log_prob(x)).mean()
    assert kl.item() > 0
    assert kl.item() == pytest.approx(mc.item(), abs=0.01)


def test_rsample_has_gradients():
    raw_mu = torch.randn(6, dtype=F64, requires_grad=True)
    raw_kappa = torch.tensor(1.0, dtype=F64, requires_grad=True)
    mu = raw_mu / raw_mu.norm()
    kappa = torch.nn.functional.softplus(raw_kappa) * 10
    x = PowerSpherical(mu, kappa).rsample((512,))
    target = random_unit(6)
    (x @ target).mean().backward()
    for g in (raw_mu.grad, raw_kappa.grad):
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_validation_rejects_bad_args():
    with pytest.raises(ValueError):
        PowerSpherical(torch.tensor([1.0, 1.0]), torch.tensor(1.0), validate_args=True)
    with pytest.raises(ValueError):
        PowerSpherical(torch.tensor([1.0, 0.0]), torch.tensor(-1.0), validate_args=True)


def test_matches_reference_package():
    ref = pytest.importorskip("power_spherical")
    mu = random_unit(4, 32, dtype=torch.float32)
    kappa = torch.tensor([0.5, 3.0, 50.0, 1000.0])
    x = random_unit(4, 32, dtype=torch.float32)
    ours = PowerSpherical(mu, kappa)
    theirs = ref.PowerSpherical(mu, kappa)
    torch.testing.assert_close(ours.log_prob(x), theirs.log_prob(x), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(ours.entropy(), theirs.entropy(), rtol=1e-4, atol=1e-3)
