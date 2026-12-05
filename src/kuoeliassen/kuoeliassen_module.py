"""Compatibility re-export of legacy functions from the Rust backend."""

from ._kuoeliassen_rs import (
    build_ke_operator_coo,
    compute_QGPV_balance_terms,
    compute_qgpv_balance_terms,
    compute_rhs_components,
    meridional_gradient_2d,
    meridional_gradient_coeff,
    sor_solve_coo,
    sor_solve_ke,
    vertical_gradient,
    vertical_gradient_2d,
)

__all__ = [
    "build_ke_operator_coo",
    "compute_QGPV_balance_terms",
    "compute_qgpv_balance_terms",
    "compute_rhs_components",
    "meridional_gradient_2d",
    "meridional_gradient_coeff",
    "sor_solve_coo",
    "sor_solve_ke",
    "vertical_gradient",
    "vertical_gradient_2d",
]
