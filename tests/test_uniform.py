import math

import pytest
import torch
from conftest import random_unit

from spherekit import HypersphericalUniform, log_sphere_surface_area


@pytest.mark.parametrize(
    "dim, expected",
    [(2, 2 * math.pi), (3, 4 * math.pi), (4, 2 * math.pi**2)],
)
def test_surface_area_known_values(dim, expected):
    assert log_sphere_surface_area(dim) == pytest.approx(math.log(expected))


@pytest.mark.parametrize("dim", [2, 3, 16, 768, 2048])
def test_samples_on_sphere(dim):
    x = HypersphericalUniform(dim).sample((1000,))
    assert x.shape == (1000, dim)
    torch.testing.assert_close(x.norm(dim=-1), torch.ones(1000))


def test_sample_shapes_with_batch():
    d = HypersphericalUniform(5, batch_shape=(3, 2))
    assert d.sample((7,)).shape == (7, 3, 2, 5)
    assert d.entropy().shape == (3, 2)


@pytest.mark.parametrize("dim", [3, 64, 2048])
def test_log_prob_constant_and_finite(dim):
    d = HypersphericalUniform(dim, dtype=torch.float64)
    lp = d.log_prob(random_unit(10, dim))
    assert lp.shape == (10,)
    assert torch.isfinite(lp).all()
    torch.testing.assert_close(
        lp, torch.full((10,), -log_sphere_surface_area(dim), dtype=torch.float64)
    )
    torch.testing.assert_close(d.entropy(), -lp[0])


def test_sample_mean_near_zero():
    x = HypersphericalUniform(8).sample((200_000,))
    # each coordinate has variance 1/d, so the standard error is ~ 1/sqrt(8 * 2e5) ~ 8e-4
    assert x.mean(0).abs().max() < 5e-3


def test_rejects_points_off_sphere():
    d = HypersphericalUniform(3, validate_args=True)
    with pytest.raises(ValueError):
        d.log_prob(torch.tensor([1.0, 1.0, 0.0]))


def test_rejects_bad_dim():
    with pytest.raises(ValueError):
        HypersphericalUniform(1)
