"""
KuoEliassen - A High-Performance Solver for the Kuo-Eliassen Equation
Author: Qianye Su
Email: suqianye2000@gmail.com
Created: 2025/11/12 12:05
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from .core import solve_ke, solve_ke_LHS

try:
    __version__ = version("KuoEliassen")
except PackageNotFoundError:
    __version__ = "0.3.1"

__author__ = "Qianye Su"
__all__ = ["solve_ke", "solve_ke_LHS", "solve_ke_LHS_xarray", "solve_ke_xarray"]


def __getattr__(name: str) -> Any:
    """Lazy-load xarray helpers so importing kuoeliassen does not eagerly import xarray/scipy."""
    if name in ("solve_ke_xarray", "solve_ke_LHS_xarray"):
        from . import xarray_interface

        return getattr(xarray_interface, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
