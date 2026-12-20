"""Check that densities integrate to 1."""

import math

import pytest
import torch
from conftest import random_unit

from spherekit import HypersphericalUniform, PowerSpherical


def _sphere_grid_s2(n_theta=1001, n_phi=2001):
    theta = torch.linspace(0, math.pi, n_theta, dtype=torch.float64)
    phi = torch.linspace(0, 2 * math.pi, n_phi, dtype=torch.float64)
    t, p = torch.meshgrid(theta, phi, indexing="ij")
    x = torch.stack([t.sin() * p.cos(), t.sin() * p.sin(), t.cos()], dim=-1)
    return theta, phi, x, t.sin()


@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0, 10.0, 100.0])
def test_power_spherical_integrates_to_one_on_s2(kappa):
    theta, phi, x, jac = _sphere_grid_s2()
    mu = random_unit(3)
    dist = PowerSpherical(mu, torch.tensor(kappa, dtype=torch.float64))
    density = dist.log_prob(x).exp() * jac
    integral = torch.trapezoid(torch.trapezoid(density, phi, dim=1), theta)
    assert integral.item() == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("dim, kappa", [(5, 1.0), (16, 2.0), (64, 3.0)])
def test_power_spherical_normalizes_monte_carlo(dim, kappa):
    # E_{x ~ U}[p(x) / u(x)] = 1 (importance sampling with a uniform proposal)
    n = 400_000
    u = HypersphericalUniform(dim, dtype=torch.float64)
    x = u.sample((n,))
    p = PowerSpherical(random_unit(dim), torch.tensor(kappa, dtype=torch.float64))
    ratio = (p.log_prob(x) - u.log_prob(x)).exp()
    se = ratio.std() / math.sqrt(n)
    assert abs(ratio.mean().item() - 1.0) < 5 * se.item()
