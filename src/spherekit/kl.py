"""Closed-form KL divergences, registered with torch.distributions.kl_divergence."""

from torch.distributions import register_kl

from .power_spherical import PowerSpherical
from .uniform import HypersphericalUniform
from .vmf import VonMisesFisher


def _check_dims(p, q):
    if p.event_shape != q.event_shape:
        raise ValueError(f"event shapes differ: {p.event_shape} vs {q.event_shape}")


@register_kl(PowerSpherical, HypersphericalUniform)
def _kl_powerspherical_uniform(p, q):
    # KL(p || U) = -H(p) + log |S^{d-1}|
    _check_dims(p, q)
    return -p.entropy() + q.log_surface_area()


@register_kl(VonMisesFisher, HypersphericalUniform)
def _kl_vmf_uniform(p, q):
    _check_dims(p, q)
    return -p.entropy() + q.log_surface_area()


@register_kl(VonMisesFisher, VonMisesFisher)
def _kl_vmf_vmf(p, q):
    # E_p[log p - log q] = log C_p - log C_q + A_p (kappa_p - kappa_q mu_q^T mu_p)
    _check_dims(p, q)
    cos = (p.loc * q.loc).sum(-1)
    a_p = p.mean_resultant_length()
    return p.log_normalizer() - q.log_normalizer() + a_p * (p.concentration - q.concentration * cos)
