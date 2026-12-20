"""Closed-form KL divergences, registered with torch.distributions.kl_divergence."""

from torch.distributions import register_kl

from .power_spherical import PowerSpherical
from .uniform import HypersphericalUniform


def _check_dims(p, q):
    if p.event_shape != q.event_shape:
        raise ValueError(f"event shapes differ: {p.event_shape} vs {q.event_shape}")


@register_kl(PowerSpherical, HypersphericalUniform)
def _kl_powerspherical_uniform(p, q):
    # KL(p || U) = -H(p) + log |S^{d-1}|
    _check_dims(p, q)
    return -p.entropy() + q.log_surface_area()
