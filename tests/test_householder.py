import torch
from conftest import random_unit

from spherekit import householder_reflect


def test_maps_e1_to_mu():
    mu = random_unit(50, 7)
    e1 = torch.zeros(7, dtype=torch.float64)
    e1[0] = 1
    torch.testing.assert_close(householder_reflect(e1.expand(50, 7), mu), mu)


def test_preserves_norms_and_inner_products():
    mu = random_unit(7)
    x, y = random_unit(100, 7), random_unit(100, 7)
    hx, hy = householder_reflect(x, mu), householder_reflect(y, mu)
    torch.testing.assert_close(hx.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close((hx * hy).sum(-1), (x * y).sum(-1))


def test_edge_cases_mu_equals_pm_e1():
    x = random_unit(10, 4)
    e1 = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
    torch.testing.assert_close(householder_reflect(x, e1), x)  # identity
    out = householder_reflect(e1, -e1)
    torch.testing.assert_close(out, -e1)
