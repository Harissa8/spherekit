import math

import mpmath
import pytest
import torch

from spherekit.bessel import (
    bessel_ratio,
    bessel_ratio_cf,
    log_iv,
    log_iv_over_kv,
    log_iv_scipy,
)

mpmath.mp.dps = 50
F64 = torch.float64

# 15-20 straddle the Hankel/Debye switch (v = 8), 18-40 is where truncated Debye was weakest
# at small kappa (z = kappa / v ~ 1), 64-66 straddle the series/Debye switch (v = 32)
DIMS = [2, 3, 15, 16, 17, 18, 19, 20, 22, 24, 28, 32, 40, 64, 65, 66, 256, 512, 768, 1024, 2048]
KAPPAS = [1e-3, 0.1, 1.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 60.0, 61.0, 100.0, 1e3, 1e4, 1e5]


def _ref_log_iv(v, k):
    return float(mpmath.log(mpmath.besseli(v, k, maxterms=10**6)))


def _ref_ratio(v, k):
    return float(mpmath.besseli(v + 1, k, maxterms=10**6) / mpmath.besseli(v, k, maxterms=10**6))


@pytest.mark.parametrize("d", DIMS)
def test_log_iv_matches_mpmath(d):
    v = d / 2 - 1
    ours = log_iv(v, torch.tensor(KAPPAS, dtype=F64))
    ref = torch.tensor([_ref_log_iv(v, k) for k in KAPPAS], dtype=F64)
    err = (ours - ref).abs() / ref.abs().clamp_min(1.0)
    assert err.max() < 1e-12, f"worst at kappa={KAPPAS[err.argmax()]}: {err.max():.2e}"


@pytest.mark.parametrize("d", DIMS)
def test_ratio_matches_mpmath(d):
    v = d / 2 - 1
    ours = bessel_ratio(v, torch.tensor(KAPPAS, dtype=F64))
    ref = torch.tensor([_ref_ratio(v, k) for k in KAPPAS], dtype=F64)
    torch.testing.assert_close(ours, ref, rtol=1e-8, atol=0)


@pytest.mark.parametrize("v", [0.0, 0.5, 7.0, 191.0, 383.0])
def test_ratio_matches_continued_fraction(v):
    k = torch.tensor([1e-3, 0.1, 1.0, 10.0, 60.0, 100.0, 500.0], dtype=F64)
    torch.testing.assert_close(bessel_ratio_cf(v, k), bessel_ratio(v, k), rtol=1e-9, atol=0)


def test_half_order_closed_form():
    k = torch.tensor([1e-3, 0.5, 3.0, 50.0, 300.0], dtype=F64)
    # I_{1/2}(k) = sqrt(2 / (pi k)) sinh(k);  log sinh k = k + log1p(-e^{-2k}) - log 2
    expected = (
        0.5 * torch.log(2 / (math.pi * k)) + k + torch.log1p(-torch.exp(-2 * k)) - math.log(2)
    )
    torch.testing.assert_close(log_iv(0.5, k), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("v", [0.0, 383.0, 1023.0])
def test_value_and_grad_at_zero(v):
    k = torch.zeros(3, dtype=F64, requires_grad=True)
    f = log_iv_over_kv(v, k)
    f.sum().backward()
    expected = -v * math.log(2) - math.lgamma(v + 1)
    torch.testing.assert_close(f.detach(), torch.full((3,), expected, dtype=F64))
    assert (k.grad == 0).all()  # d/dk f_v = I_{v+1}/I_v = 0 at k = 0


@pytest.mark.parametrize("v", [0.5, 7.5, 8.0, 383.0])
def test_gradcheck(v):
    k = torch.tensor([1e-2, 0.7, 5.0, 59.0, 80.0, 3e3], dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: log_iv(v, x), (k,))
    assert torch.autograd.gradcheck(lambda x: bessel_ratio(v, x), (k,))


@pytest.mark.parametrize("d", [3, 768, 2048])
def test_float32_finite_values_and_grads(d):
    k = torch.tensor(KAPPAS, requires_grad=True)
    f = log_iv(d / 2 - 1, k)
    f.sum().backward()
    assert f.dtype == torch.float32
    assert torch.isfinite(f).all() and torch.isfinite(k.grad).all()


def test_scipy_baseline_underflows_where_we_do_not():
    k = torch.tensor([1e-3, 1.0, 1e3], dtype=F64)
    scipy_out = log_iv_scipy(383.0, k)
    ours = log_iv(383.0, k)
    assert torch.isinf(scipy_out[:2]).all()  # the failure mode the benchmark documents
    assert torch.isfinite(ours).all()
    torch.testing.assert_close(scipy_out[2], ours[2])


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        log_iv(-1.0, torch.ones(1))
    with pytest.raises(TypeError):
        log_iv(1.0, torch.ones(1, dtype=torch.long))
