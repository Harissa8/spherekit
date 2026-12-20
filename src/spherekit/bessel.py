"""Numerically stable log modified Bessel functions of the first kind, log I_v(k), in pure torch.

Why: the von Mises-Fisher normalizer needs log I_v(kappa) with v = d/2 - 1, i.e. v ~ 200-500
for real embeddings. I_v itself overflows/underflows float64 there, torch only ships orders 0
and 1, and scipy has no autograd or GPU support.

Core quantity (finite at k = 0, unlike log I_v):

    f_v(k) = log I_v(k) - v log k,        d/dk f_v(k) = I_{v+1}(k) / I_v(k) =: R_v(k)

Strategies, chosen per order v (a python float) and argument k (a tensor):

* v >= DEBYE_ONLY_ORDER: Debye uniform asymptotic expansion for every k (the embedding
  regime). Correction polynomials u_j(t) are generated exactly.
* v <  DEBYE_ONLY_ORDER, k <= SERIES_MAX_ARG: power series, summed in log space. This also
  covers moderate orders at small k, where truncated Debye is weakest (z = k/v ~ 1).
* DEBYE_MIN_ORDER <= v < DEBYE_ONLY_ORDER, k > SERIES_MAX_ARG: Debye (here z >= 2).
* v <  DEBYE_MIN_ORDER, k > SERIES_MAX_ARG: large-argument (Hankel) expansion.

All computation is done in float64 and cast back to the input dtype.
"""

import math
from fractions import Fraction
from functools import cache

import torch
from torch.autograd.function import once_differentiable

__all__ = [
    "log_iv",
    "log_iv_over_kv",
    "bessel_ratio",
    "bessel_ratio_cf",
    "log_iv_scipy",
]

DEBYE_MIN_ORDER = 8.0  # below: Hankel for large k (Debye is not accurate enough)
DEBYE_ONLY_ORDER = 32.0  # from here on: Debye for every k (series not needed)
DEBYE_TERMS = 10
SERIES_MAX_ARG = 60.0
SERIES_TERMS = 200
HANKEL_TERMS = 40


# --------------------------------------------------------------------------------------------
# Debye expansion
# --------------------------------------------------------------------------------------------
@cache
def _debye_polynomials(n_terms: int) -> tuple[tuple[float, ...], ...]:
    """Coefficients (in powers of t) of u_0..u_{n_terms-1} from DLMF 10.41.9:

    u_{j+1}(t) = 1/2 t^2 (1 - t^2) u_j'(t) + 1/8 int_0^t (1 - 5 s^2) u_j(s) ds
    """
    polys = [[Fraction(1)]]
    for _ in range(n_terms - 1):
        u = polys[-1]
        du = [i * c for i, c in enumerate(u)][1:]  # du[i] = coefficient of t^i in u'
        new = [Fraction(0)] * (len(u) + 3)
        for i, c in enumerate(du):  # 1/2 t^2 (1 - t^2) u'
            new[i + 2] += c / 2
            new[i + 4] -= c / 2
        for i, c in enumerate(u):  # 1/8 int_0^t (1 - 5 s^2) u
            new[i + 1] += c / (8 * (i + 1))
            new[i + 3] -= 5 * c / (8 * (i + 3))
        while new and new[-1] == 0:
            new.pop()
        polys.append(new)
    return tuple(tuple(float(c) for c in p) for p in polys)


def _polyval(coeffs, t):
    out = torch.zeros_like(t)
    for c in reversed(coeffs):
        out = out * t + c
    return out


def _f_debye(v: float, k: torch.Tensor) -> torch.Tensor:
    z = k / v
    s = torch.sqrt(1.0 + z * z)
    t = 1.0 / s
    series = torch.zeros_like(k)
    for j, coeffs in enumerate(_debye_polynomials(DEBYE_TERMS)):
        series = series + _polyval(coeffs, t) / v**j
    # log I_v(vz) = v*eta - 1/2 log(2 pi v) - 1/4 log(1 + z^2) + log(series),
    # eta = s + log(z / (1 + s)); subtracting v log k = v log z + v log v removes the log z.
    return (
        v * s
        - v * torch.log1p(s)
        - v * math.log(v)
        - 0.5 * math.log(2 * math.pi * v)
        - 0.5 * torch.log(s)
        + torch.log(series)
    )


# --------------------------------------------------------------------------------------------
# Small order: power series and Hankel expansion
# --------------------------------------------------------------------------------------------
def _f_series(v: float, k: torch.Tensor) -> torch.Tensor:
    # I_v(k) = sum_m (k/2)^(2m+v) / (m! Gamma(m+v+1))  =>  f_v = -v log 2 + logsumexp_m(...)
    m = torch.arange(SERIES_TERMS, dtype=k.dtype, device=k.device)
    log_half_k = torch.log((0.5 * k).clamp_min(1e-300)).unsqueeze(-1)
    terms = 2 * m * log_half_k - torch.lgamma(m + 1) - torch.lgamma(m + v + 1)
    terms[..., 0] = -math.lgamma(v + 1)  # avoid 0 * (-inf) at k = 0
    return torch.logsumexp(terms, dim=-1) - v * math.log(2.0)


def _f_hankel(v: float, k: torch.Tensor) -> torch.Tensor:
    # I_v(k) ~ e^k / sqrt(2 pi k) * sum_m (-1)^m a_m(v) / k^m,
    # a_m = prod_{j=1}^m (4v^2 - (2j-1)^2) / (m! 8^m)
    mu = 4.0 * v * v
    term = torch.ones_like(k)
    total = torch.ones_like(k)
    for m in range(1, HANKEL_TERMS):
        term = -term * (mu - (2 * m - 1) ** 2) / (m * 8.0 * k)
        total = total + term
    return k - 0.5 * torch.log(2 * math.pi * k) + torch.log(total) - v * torch.log(k)


def _f(v: float, k: torch.Tensor) -> torch.Tensor:
    """f_v(k) = log I_v(k) - v log k, float64 in and out, no autograd."""
    if v >= DEBYE_ONLY_ORDER:
        return _f_debye(v, k)
    large_k = _f_debye if v >= DEBYE_MIN_ORDER else _f_hankel
    small = k <= SERIES_MAX_ARG
    out = torch.empty_like(k)
    if small.any():
        out[small] = _f_series(v, k[small])
    if (~small).any():
        out[~small] = large_k(v, k[~small])
    return out


def _ratio(v: float, k: torch.Tensor, f_v: torch.Tensor | None = None) -> torch.Tensor:
    """R_v(k) = I_{v+1}(k) / I_v(k) = k * exp(f_{v+1}(k) - f_v(k)), float64, no autograd."""
    if f_v is None:
        f_v = _f(v, k)
    return k * torch.exp(_f(v + 1.0, k) - f_v)


class _LogIvOverKv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v):
        k64 = k.detach().to(torch.float64)
        f = _f(v, k64)
        ctx.v = v
        ctx.save_for_backward(k64, f)
        return f.to(k.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        k64, f = ctx.saved_tensors
        return grad * _ratio(ctx.v, k64, f).to(grad.dtype), None


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
def _check(v, k):
    if v < 0:
        raise ValueError(f"order v must be >= 0, got {v}")
    if not torch.is_floating_point(k):
        raise TypeError("k must be a floating point tensor")


def log_iv_over_kv(v: float, k: torch.Tensor) -> torch.Tensor:
    """log(I_v(k) / k^v), finite at k = 0 (value -v log 2 - lgamma(v+1)). Differentiable in k."""
    _check(v, k)
    return _LogIvOverKv.apply(k, float(v))


def log_iv(v: float, k: torch.Tensor) -> torch.Tensor:
    """log I_v(k) for k >= 0 (-inf at k = 0 when v > 0). Differentiable in k."""
    return log_iv_over_kv(v, k) + v * torch.log(k)


def bessel_ratio(v: float, k: torch.Tensor) -> torch.Tensor:
    """I_{v+1}(k) / I_v(k), in [0, 1). Differentiable in k.

    Written as k * exp(f_{v+1} - f_v) so autograd works through log_iv_over_kv.
    """
    _check(v, k)
    return k * torch.exp(log_iv_over_kv(v + 1.0, k) - log_iv_over_kv(v, k))


def bessel_ratio_cf(v: float, k: torch.Tensor, n_terms: int = 2000) -> torch.Tensor:
    """I_{v+1}(k) / I_v(k) from the Gauss continued fraction, evaluated backwards:

    R_v = 1 / (2(v+1)/k + 1 / (2(v+2)/k + ...))

    Independent of the expansions above, so it serves as a cross-check. It needs about
    n_terms > k to converge, so it is slow for large k. No autograd.
    """
    _check(v, k)
    k64 = k.detach().to(torch.float64)
    r = torch.zeros_like(k64)
    for j in range(n_terms, 0, -1):
        r = k64 / (2.0 * (v + j) + k64 * r)
    return r.to(k.dtype)


def log_iv_scipy(v: float, k: torch.Tensor) -> torch.Tensor:
    """Baseline: log I_v(k) = log(ive(v, k)) + k via scipy. CPU only, no autograd.

    Underflows to -inf when I_v(k) e^{-k} < 1e-308 (large v, small k).
    """
    from scipy.special import ive

    k_np = k.detach().cpu().double().numpy()
    with torch.no_grad():
        out = torch.from_numpy(ive(v, k_np)).log() + torch.from_numpy(k_np)
    return out.to(dtype=k.dtype, device=k.device)
