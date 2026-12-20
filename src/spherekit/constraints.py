"""Constraints for values that live on the unit hypersphere S^{d-1}."""

from torch.distributions import constraints

__all__ = ["sphere"]


class _Sphere(constraints.Constraint):
    """Vectors of unit L2 norm along the last dimension (an event of dim 1)."""

    event_dim = 1

    def __init__(self, atol: float = 1e-4):
        super().__init__()
        self.atol = atol

    def check(self, value):
        return (value.norm(dim=-1) - 1).abs() <= self.atol

    def __repr__(self):
        return f"{self.__class__.__name__[1:]}(atol={self.atol})"


sphere = _Sphere()
