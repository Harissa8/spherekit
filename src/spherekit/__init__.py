"""spherekit: numerically stable hyperspherical distributions for PyTorch."""

from . import kl as _kl  # noqa: F401  (registers kl_divergence pairs)
from .constraints import sphere
from .householder import householder_reflect
from .power_spherical import PowerSpherical
from .uniform import HypersphericalUniform, log_sphere_surface_area

__all__ = [
    "HypersphericalUniform",
    "PowerSpherical",
    "householder_reflect",
    "log_sphere_surface_area",
    "sphere",
]

__version__ = "0.0.1"
