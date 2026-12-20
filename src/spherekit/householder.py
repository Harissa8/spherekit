"""Householder reflection that maps the first basis vector e1 to a unit vector mu."""

import torch

__all__ = ["householder_reflect"]


def householder_reflect(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Apply the Householder reflection H with H e1 = mu to x (along the last dim).

    H = I - 2 u u^T with u = (e1 - mu) / ||e1 - mu||. If mu == e1, u is 0 and H = I.
    H is a reflection (det -1), not a rotation; that is fine for distributions that
    are symmetric around their mean direction (vMF, Power Spherical).

    Shapes broadcast: x (..., d), mu (..., d).
    """
    e1 = torch.zeros_like(mu)
    e1[..., 0] = 1.0
    u = e1 - mu
    eps = torch.finfo(u.dtype).tiny
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x - 2.0 * (x * u).sum(dim=-1, keepdim=True) * u
