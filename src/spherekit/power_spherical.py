"""Power Spherical distribution (De Cao & Aziz, 2020).

    p(x | mu, kappa) = (1 + mu^T x)^kappa / Z(d, kappa),   x, mu in S^{d-1}, kappa >= 0

With alpha = (d-1)/2 + kappa and beta = (d-1)/2:

    log Z = (alpha + beta) log 2 + beta log pi + lgamma(alpha) - lgamma(alpha + beta)

Only lgamma appears, so the normalizer is stable for any d and kappa (no Bessel).
"""

import math

import torch
from torch.distributions import Beta, Distribution, constraints

from .constraints import sphere
from .householder import householder_reflect

__all__ = ["PowerSpherical"]


class PowerSpherical(Distribution):
    """Power Spherical distribution on S^{d-1}.

    Args:
        loc: mean direction mu, unit vectors of shape (..., d), d >= 2.
        concentration: kappa >= 0, shape broadcastable to loc.shape[:-1].
    """

    arg_constraints = {"loc": sphere, "concentration": constraints.greater_than_eq(0.0)}
    support = sphere
    has_rsample = True

    def __init__(self, loc: torch.Tensor, concentration, validate_args=None):
        if loc.dim() < 1 or loc.shape[-1] < 2:
            raise ValueError(f"loc must have shape (..., d) with d >= 2, got {tuple(loc.shape)}")
        concentration = torch.as_tensor(concentration, dtype=loc.dtype, device=loc.device)
        batch_shape = torch.broadcast_shapes(loc.shape[:-1], concentration.shape)
        event_shape = loc.shape[-1:]
        self.loc = loc.expand(batch_shape + event_shape)
        self.concentration = concentration.expand(batch_shape)
        super().__init__(batch_shape, event_shape, validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(PowerSpherical, _instance)
        batch_shape = torch.Size(batch_shape)
        new.loc = self.loc.expand(batch_shape + self.event_shape)
        new.concentration = self.concentration.expand(batch_shape)
        super(PowerSpherical, new).__init__(batch_shape, self.event_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    @property
    def dim(self) -> int:
        return self.event_shape[0]

    def _alpha_beta(self):
        beta = 0.5 * (self.dim - 1)
        alpha = beta + self.concentration
        return alpha, beta

    def log_normalizer(self) -> torch.Tensor:
        """log Z(d, kappa), shape batch_shape."""
        alpha, beta = self._alpha_beta()
        return (
            (alpha + beta) * math.log(2.0)
            + beta * math.log(math.pi)
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + beta)
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        if self._validate_args:
            self._validate_sample(value)
        dot = (self.loc * value).sum(dim=-1)
        # xlogy gives 0 * log(0) = 0, so kappa = 0 at the antipode is not NaN.
        # clamp guards against 1 + dot being slightly negative from rounding.
        return torch.xlogy(self.concentration, (1.0 + dot).clamp_min(0.0)) - self.log_normalizer()

    def rsample(self, sample_shape=torch.Size()) -> torch.Tensor:
        """Exact, reparameterized sampler (no rejection step).

        t ~ Beta(alpha, beta), w = 2t - 1, v ~ Uniform(S^{d-2}),
        y = [w, sqrt(1 - w^2) v], then reflect e1 -> mu.
        """
        sample_shape = torch.Size(sample_shape)
        shape = self._extended_shape(sample_shape)  # sample + batch + event
        alpha, beta = self._alpha_beta()
        t = Beta(alpha, torch.full_like(alpha, beta)).rsample(sample_shape)
        w = (2.0 * t - 1.0).unsqueeze(-1)

        v = torch.randn(shape[:-1] + (self.dim - 1,), dtype=self.loc.dtype, device=self.loc.device)
        v = v / v.norm(dim=-1, keepdim=True)

        tiny = torch.finfo(w.dtype).tiny
        y = torch.cat([w, (1.0 - w * w).clamp_min(tiny).sqrt() * v], dim=-1)
        return householder_reflect(y, self.loc)

    @property
    def mean(self) -> torch.Tensor:
        # E[x] = E[w] mu with E[w] = (alpha - beta) / (alpha + beta) = kappa / (d - 1 + kappa)
        alpha, beta = self._alpha_beta()
        return ((alpha - beta) / (alpha + beta)).unsqueeze(-1) * self.loc

    def entropy(self) -> torch.Tensor:
        # H = log Z - kappa * E[log(1 + w)],  E[log(1 + w)] = log 2 + psi(alpha) - psi(alpha + beta)
        alpha, beta = self._alpha_beta()
        e_log = math.log(2.0) + torch.digamma(alpha) - torch.digamma(alpha + beta)
        return self.log_normalizer() - self.concentration * e_log
