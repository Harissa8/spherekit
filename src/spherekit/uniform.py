"""Uniform distribution on the unit hypersphere S^{d-1} in R^d."""

import math

import torch
from torch.distributions import Distribution

from .constraints import sphere

__all__ = ["HypersphericalUniform", "log_sphere_surface_area"]


def log_sphere_surface_area(dim: int) -> float:
    """log |S^{dim-1}| = log 2 + (dim/2) log pi - lgamma(dim/2).

    Computed in log space, so it stays finite for any dim (|S^{d-1}| itself
    underflows to 0 in float64 around d ~ 1500).
    """
    return math.log(2.0) + 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim)


class HypersphericalUniform(Distribution):
    """Uniform distribution on S^{dim-1}.

    Args:
        dim: ambient dimension d (points are unit vectors in R^d). Must be >= 2.
        batch_shape: optional batch shape.
        dtype, device: dtype/device of samples.
    """

    arg_constraints = {}
    support = sphere
    has_rsample = False

    def __init__(
        self,
        dim: int,
        batch_shape=torch.Size(),
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        validate_args=None,
    ):
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        self.dim = int(dim)
        self._dtype = dtype if dtype is not None else torch.get_default_dtype()
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        super().__init__(torch.Size(batch_shape), torch.Size([self.dim]), validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(HypersphericalUniform, _instance)
        new.dim = self.dim
        new._dtype = self._dtype
        new._device = self._device
        super(HypersphericalUniform, new).__init__(
            torch.Size(batch_shape), self.event_shape, validate_args=False
        )
        new._validate_args = self._validate_args
        return new

    def log_surface_area(self) -> float:
        return log_sphere_surface_area(self.dim)

    @property
    def mean(self):
        return torch.zeros(
            self.batch_shape + self.event_shape, dtype=self._dtype, device=self._device
        )

    def sample(self, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        with torch.no_grad():
            z = torch.randn(shape, dtype=self._dtype, device=self._device)
            return z / z.norm(dim=-1, keepdim=True)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        shape = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        return torch.full(shape, -self.log_surface_area(), dtype=value.dtype, device=value.device)

    def entropy(self):
        return torch.full(
            self.batch_shape, self.log_surface_area(), dtype=self._dtype, device=self._device
        )
