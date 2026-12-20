"""spherekit: numerically stable hyperspherical distributions for PyTorch."""

from . import kl as _kl  # noqa: F401  (registers kl_divergence pairs)
from .bessel import bessel_ratio, log_iv, log_iv_over_kv
from .constraints import sphere
from .householder import householder_reflect
from .power_spherical import PowerSpherical
from .uniform import HypersphericalUniform, log_sphere_surface_area
from .vmf import VonMisesFisher

__all__ = [
    "HypersphericalUniform",
    "PowerSpherical",
    "VonMisesFisher",
    "bessel_ratio",
    "householder_reflect",
    "log_iv",
    "log_iv_over_kv",
    "log_sphere_surface_area",
    "sphere",
]

__version__ = "0.0.1"
