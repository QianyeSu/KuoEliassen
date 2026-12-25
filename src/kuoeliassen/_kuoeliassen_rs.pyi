"""Type stubs for the pure-Rust extension module ``kuoeliassen._kuoeliassen_rs``."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

def vertical_gradient(field: Any, p: Any) -> NDArray[np.float64]: ...
def meridional_gradient_coeff(phi: Any) -> NDArray[np.float64]: ...
def meridional_gradient_2d(field: Any, phi: Any, radius: float) -> NDArray[np.float64]: ...
def vertical_gradient_2d(field: Any, p: Any) -> NDArray[np.float64]: ...
def compute_rhs_components(
    v_mean: Any,
    temp: Any,
    latent_heating: Any,
    rad_heating: Any,
    vt_eddy: Any,
    vu_eddy: Any,
    p: Any,
    phi: Any,
    keep_poles: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def build_ke_operator_coo(
    temp: Any,
    p: Any,
    phi: Any,
    keep_poles: int,
    max_nnz: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64], int]: ...
def compute_qgpv_balance_terms(
    temp: Any,
    v_mean: Any,
    f_friction: Any,
    q_diabatic: Any,
    vt_eddy: Any,
    vu_eddy: Any,
    p: Any,
    phi: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def compute_QGPV_balance_terms(
    temp: Any,
    v_mean: Any,
    f_friction: Any,
    q_diabatic: Any,
    vt_eddy: Any,
    vu_eddy: Any,
    p: Any,
    phi: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def sor_solve_ke(
    temp: Any,
    p: Any,
    phi: Any,
    rhs: Any,
    keep_poles: int,
    omega: float,
    tol: float,
    max_iter: int,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.float64], NDArray[np.int32]]: ...
def sor_solve_coo(
    row_coo: Any,
    col_coo: Any,
    val_coo: Any,
    rhs: Any,
    n: int,
    nnz: int,
    nrhs: int,
    omega: float,
    tol: float,
    max_iter: int,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.float64], NDArray[np.int32]]: ...
def solve_ke_batch(
    v: Any,
    temp: Any,
    latent_heating: Any,
    rad_heating: Any,
    vt_eddy: Any,
    vu_eddy: Any,
    p: Any,
    phi: Any,
    single_heating: bool = False,
    qgpv: bool = False,
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> dict[str, NDArray[np.float64]]: ...
def solve_ke_lhs_batch(
    psi_base: Any,
    temp_base: Any,
    psi_curr: Any,
    temp_curr: Any,
    p: Any,
    phi: Any,
    base_is_single: bool = True,
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
