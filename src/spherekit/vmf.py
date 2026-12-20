"""von Mises-Fisher distribution on S^{d-1}.

    p(x | mu, kappa) = C_d(kappa) exp(kappa mu^T x)
    log C_d(kappa) = (d/2 - 1) log kappa - (d/2) log(2 pi) - log I_{d/2-1}(kappa)
                   = -(d/2) log(2 pi) - f_v(kappa),   f_v(k) = log I_v(k) - v log k

Writing the normalizer with f_v (see bessel.py) keeps it finite at kappa = 0, where it equals
-log |S^{d-1}|, and stable at d in the thousands and kappa up to 1e5.
"""

import math

import torch
from torch.distributions import Beta, Distribution, constraints

from .bessel import bessel_ratio, log_iv_over_kv
from .constraints import sphere
from .householder import householder_reflect

__all__ = ["VonMisesFisher"]


class VonMisesFisher(Distribution):
    """von Mises-Fisher distribution on S^{d-1}.

    Args:
        loc: mean direction mu, unit vectors of shape (..., d), d >= 2.
        concentration: kappa >= 0, shape broadcastable to loc.shape[:-1].
        max_rejection_rounds: safety cap for Wood's rejection sampler.

    Gradients through sampling (Naesseth et al. 2017, Davidson et al. 2018):
    w = mu^T x comes from Wood's rejection sampler as w = h(eps, kappa), eps the accepted
    Beta proposal. The gradient of E[f(x)] is

        E[ grad f(x) ]  (reparameterization term)  +  E[ f(x) grad log(q/r)(eps, kappa) ]
                                                       (correction for the accept step)

    * ``rsample`` gives only the first term. Exact for ``loc``; for ``concentration`` it is
      biased at low d. At kappa = d: about -30% at d=3, -5% at d=16, -1% at d=64,
      <0.1% at d >= 256; smaller for kappa well below or above d.
    * ``rsample_with_weight`` also returns a weight equal to 1 whose gradient is the
      correction term: use ``(f(x) * weight).mean()`` for unbiased gradients for both.
    """

    arg_constraints = {"loc": sphere, "concentration": constraints.greater_than_eq(0.0)}
    support = sphere
    has_rsample = True

    def __init__(
        self, loc: torch.Tensor, concentration, validate_args=None, max_rejection_rounds=1000
    ):
        if loc.dim() < 1 or loc.shape[-1] < 2:
            raise ValueError(f"loc must have shape (..., d) with d >= 2, got {tuple(loc.shape)}")
        concentration = torch.as_tensor(concentration, dtype=loc.dtype, device=loc.device)
        batch_shape = torch.broadcast_shapes(loc.shape[:-1], concentration.shape)
        event_shape = loc.shape[-1:]
        self.loc = loc.expand(batch_shape + event_shape)
        self.concentration = concentration.expand(batch_shape)
        self.max_rejection_rounds = max_rejection_rounds
        super().__init__(batch_shape, event_shape, validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(VonMisesFisher, _instance)
        batch_shape = torch.Size(batch_shape)
        new.loc = self.loc.expand(batch_shape + self.event_shape)
        new.concentration = self.concentration.expand(batch_shape)
        new.max_rejection_rounds = self.max_rejection_rounds
        super(VonMisesFisher, new).__init__(batch_shape, self.event_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    @property
    def dim(self) -> int:
        return self.event_shape[0]

    @property
    def _order(self) -> float:
        return 0.5 * self.dim - 1.0

    def log_normalizer(self) -> torch.Tensor:
        """log C_d(kappa), shape batch_shape. Note the sign: log p = kappa mu^T x + log C."""
        return -0.5 * self.dim * math.log(2 * math.pi) - log_iv_over_kv(
            self._order, self.concentration
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        if self._validate_args:
            self._validate_sample(value)
        return self.concentration * (self.loc * value).sum(dim=-1) + self.log_normalizer()

    def mean_resultant_length(self) -> torch.Tensor:
        """A_d(kappa) = E[mu^T x] = I_{d/2}(kappa) / I_{d/2-1}(kappa)."""
        return bessel_ratio(self._order, self.concentration)

    @property
    def mean(self) -> torch.Tensor:
        return self.mean_resultant_length().unsqueeze(-1) * self.loc

    def entropy(self) -> torch.Tensor:
        return -self.log_normalizer() - self.concentration * self.mean_resultant_length()

    @staticmethod
    def _wood_b(kappa: torch.Tensor, dm1: float) -> torch.Tensor:
        # b = (-2k + sqrt(4k^2 + (d-1)^2)) / (d-1), written without cancellation
        return dm1 / (2.0 * kappa + torch.sqrt(4.0 * kappa * kappa + dm1 * dm1))

    @staticmethod
    def _wood_h(eps: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (1.0 - (1.0 + b) * eps) / (1.0 - (1.0 - b) * eps)

    def _sample_w(self, sample_shape: torch.Size):
        """Wood (1994). Returns (w, eps, kappa64): w = mu^T x and the accepted proposal eps,
        shape sample + batch, in float64. w is differentiable in kappa through h(eps, kappa)."""
        dm1 = self.dim - 1.0
        kappa = self.concentration.to(torch.float64).expand(sample_shape + self.batch_shape)
        b = self._wood_b(kappa, dm1)
        with torch.no_grad():
            x0 = (1.0 - b) / (1.0 + b)
            c = kappa * x0 + dm1 * torch.log1p(-x0 * x0)
            half = torch.full(kappa.shape, 0.5 * dm1, dtype=torch.float64, device=kappa.device)
            proposal = Beta(half, half)
            eps = torch.full_like(half, 0.5)
            done = torch.zeros(kappa.shape, dtype=torch.bool, device=kappa.device)
            for _ in range(self.max_rejection_rounds):
                e = proposal.sample()
                w_prop = self._wood_h(e, b)
                u = torch.rand_like(e)
                accept = kappa * w_prop + dm1 * torch.log1p(-x0 * w_prop) - c >= torch.log(u)
                new = accept & ~done
                eps = torch.where(new, e, eps)
                done |= new
                if bool(done.all()):
                    break
            else:
                raise RuntimeError(
                    f"Wood rejection sampler did not finish in {self.max_rejection_rounds} rounds"
                )
        return self._wood_h(eps, b), eps, kappa

    def _to_sphere(self, w: torch.Tensor) -> torch.Tensor:
        """Turn w = mu^T x (shape sample + batch) into points x on the sphere."""
        w = w.to(self.loc.dtype).unsqueeze(-1)
        v = torch.randn(w.shape[:-1] + (self.dim - 1,), dtype=w.dtype, device=w.device)
        v = v / v.norm(dim=-1, keepdim=True)
        tiny = torch.finfo(w.dtype).tiny
        y = torch.cat([w, (1.0 - w * w).clamp_min(tiny).sqrt() * v], dim=-1)
        return householder_reflect(y, self.loc)

    def rsample(self, sample_shape=torch.Size()) -> torch.Tensor:
        """Samples with reparameterization gradients only (see the class docstring)."""
        w, _, _ = self._sample_w(torch.Size(sample_shape))
        return self._to_sphere(w)

    def rsample_with_weight(self, sample_shape=torch.Size()):
        """Samples plus a weight (value 1, shape sample + batch) carrying the correction term.

        Use ``(f(x) * weight).mean()`` as the loss for unbiased gradients w.r.t. both
        ``loc`` and ``concentration``.
        """
        w, weight = self.sample_w_with_weight(sample_shape)
        return self._to_sphere(w), weight.to(self.loc.dtype)

    def sample_w_with_weight(self, sample_shape=torch.Size()):
        """Only w = mu^T x (shape sample + batch, float64) plus the correction weight.

        Cheap at any d (no d-dimensional vectors): use it when the loss depends on x only
        through mu^T x, or for gradient diagnostics.
        """
        w, eps, kappa = self._sample_w(torch.Size(sample_shape))
        d, dm1 = self.dim, self.dim - 1.0
        b = self._wood_b(kappa, dm1)
        # log q(w; kappa): target density of w = mu^T x, up to constants independent of kappa
        log_q = -log_iv_over_kv(self._order, kappa) + kappa * w
        if d != 3:
            log_q = log_q + 0.5 * (d - 3) * torch.log1p(-w * w)
        # log r(w; kappa) = log s(eps) - log |dh/deps|,  dh/deps = -2b / (1 - (1 - b) eps)^2
        log_abs_dh = torch.log(2.0 * b) - 2.0 * torch.log1p(-(1.0 - b) * eps)
        log_ratio = log_q + log_abs_dh
        return w, torch.exp(log_ratio - log_ratio.detach())
