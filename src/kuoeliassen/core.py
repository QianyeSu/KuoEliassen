"""
Core solver interface for KuoEliassen package.
Uses Pure-Rust backend via PyO3 with C-contiguous float64 arrays,
with lazy SciPy SuperLU fallback for grids exceeding the banded LU limit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Optional

import numpy as np

from . import _kuoeliassen_rs

logger = logging.getLogger(__name__)


# ============================================================================
# Helpers
# ============================================================================


def _validate_shapes(checks: list) -> None:
    """Validate shapes of multiple arrays."""
    for arr, expected, name in checks:
        if arr.shape != expected:
            raise ValueError(f"{name} shape mismatch: {arr.shape} != {expected}")


def _to_c_f64(*arrays):
    """Convert arrays to C-contiguous float64 (zero-copy when already C-contiguous float64)."""
    return [np.ascontiguousarray(arr, dtype=np.float64) for arr in arrays]


def _normalize_solver(solver: str) -> str:
    """Normalize solver name, falling back to 'lu' for unknown values."""
    return solver if solver in ("lu", "sor") else "lu"


def _as_3d_view(arr: np.ndarray, is_2d: bool) -> np.ndarray:
    """Wrap a 2D array with a leading axis of size 1 without copying."""
    return arr[np.newaxis, :, :] if is_2d else arr


# ============================================================================
# Fallback Solvers
# ============================================================================


def _solve_lu(
    rhs_matrix: np.ndarray,
    row_coo: Optional[np.ndarray] = None,
    col_coo: Optional[np.ndarray] = None,
    val_coo: Optional[np.ndarray] = None,
    **kwargs,
) -> np.ndarray:
    """LU decomposition fallback solver using SciPy SuperLU (lazy-imported)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    n = rhs_matrix.shape[0]
    lu = splu(coo_matrix((val_coo, (row_coo, col_coo)), shape=(n, n)).tocsc())
    return np.column_stack(
        [lu.solve(rhs_matrix[:, i]) for i in range(rhs_matrix.shape[1])]
    )


def _solve_sor(
    rhs_matrix: np.ndarray,
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
    row_coo: Optional[np.ndarray] = None,
    col_coo: Optional[np.ndarray] = None,
    val_coo: Optional[np.ndarray] = None,
    **kwargs,
) -> np.ndarray:
    """SOR (Successive Over-Relaxation) iterative solver via Rust COO routine."""
    n, n_rhs = rhs_matrix.shape
    row_coo_i = np.ascontiguousarray(row_coo, dtype=np.int32)
    col_coo_i = np.ascontiguousarray(col_coo, dtype=np.int32)
    val_coo_f = np.ascontiguousarray(val_coo, dtype=np.float64)
    rhs_f = np.ascontiguousarray(rhs_matrix, dtype=np.float64)

    solutions, iterations, residuals, status = _kuoeliassen_rs.sor_solve_coo(
        row_coo=row_coo_i,
        col_coo=col_coo_i,
        val_coo=val_coo_f,
        rhs=rhs_f,
        n=n,
        nnz=len(row_coo_i),
        nrhs=n_rhs,
        omega=float(omega),
        tol=float(tol),
        max_iter=int(max_iter),
    )

    for i in range(n_rhs):
        converged = "converged" if status[i] == 0 else "not converged"
        logger.debug(
            "SOR solver RHS#%d: %s | iterations=%5d | residual=%.3e",
            i + 1,
            converged,
            iterations[i],
            residuals[i],
        )

    return solutions


_SOLVERS: dict[str, Callable] = {
    "lu": _solve_lu,
    "sor": _solve_sor,
}


def _solve_ke_scipy_fallback(
    v_3d: np.ndarray,
    temp_3d: np.ndarray,
    lh_3d: np.ndarray,
    rh_3d: np.ndarray,
    vt_3d: np.ndarray,
    vu_3d: np.ndarray,
    p_1d: np.ndarray,
    phi_1d: np.ndarray,
    single_heating_mode: bool,
    qgpv: bool,
) -> dict[str, np.ndarray]:
    """Per-step SciPy SuperLU fallback when grid exceeds Rust banded LU limit."""
    ntime, nlev, nlat = v_3d.shape
    n_total = nlev * nlat

    keys = [
        "PSI",
        "D",
        "PSI_Q",
        "PSI_latent",
        "PSI_rad",
        "PSI_vt",
        "PSI_vu",
        "PSI_x",
    ]
    if qgpv:
        keys.extend(["momentum_term", "thermal_term", "residual"])

    out = {k: np.empty((ntime, nlev, nlat), dtype=np.float64) for k in keys}

    for t in range(ntime):
        d_latent, d_rad, d_vt, d_vu, d_x, f_friction = (
            _kuoeliassen_rs.compute_rhs_components(
                v_3d[t],
                temp_3d[t],
                lh_3d[t],
                rh_3d[t],
                vt_3d[t],
                vu_3d[t],
                p_1d,
                phi_1d,
                1,
            )
        )
        d_total = d_latent + d_rad + d_vt + d_vu + d_x

        row_idx, col_idx, values, nnz = _kuoeliassen_rs.build_ke_operator_coo(
            temp_3d[t], p_1d, phi_1d, 1, n_total * 5
        )
        row_idx = row_idx[:nnz]
        col_idx = col_idx[:nnz]
        values = values[:nnz]

        rhs_list = [d_latent, d_rad, d_vt, d_vu, d_x, d_total]
        rhs_matrix = np.column_stack([rhs.ravel() for rhs in rhs_list])
        psi_solutions = _solve_lu(
            rhs_matrix, row_coo=row_idx, col_coo=col_idx, val_coo=values
        )

        out["PSI"][t] = psi_solutions[:, 5].reshape((nlev, nlat))
        out["D"][t] = d_total
        out["PSI_Q"][t] = (psi_solutions[:, 0] + psi_solutions[:, 1]).reshape(
            (nlev, nlat)
        )
        if single_heating_mode:
            out["PSI_latent"][t].fill(0.0)
            out["PSI_rad"][t].fill(0.0)
        else:
            out["PSI_latent"][t] = psi_solutions[:, 0].reshape((nlev, nlat))
            out["PSI_rad"][t] = psi_solutions[:, 1].reshape((nlev, nlat))
        out["PSI_vt"][t] = psi_solutions[:, 2].reshape((nlev, nlat))
        out["PSI_vu"][t] = psi_solutions[:, 3].reshape((nlev, nlat))
        out["PSI_x"][t] = psi_solutions[:, 4].reshape((nlev, nlat))

        if qgpv:
            mt, tt = _kuoeliassen_rs.compute_qgpv_balance_terms(
                temp_3d[t],
                v_3d[t],
                f_friction,
                lh_3d[t] + rh_3d[t],
                vt_3d[t],
                vu_3d[t],
                p_1d,
                phi_1d,
            )
            out["momentum_term"][t] = mt
            out["thermal_term"][t] = tt
            out["residual"][t] = mt - tt

    return out


def _solve_ke_lhs_scipy_fallback(
    psi_base_3d: np.ndarray,
    temp_base_3d: np.ndarray,
    psi_curr_3d: np.ndarray,
    temp_curr_3d: np.ndarray,
    p_1d: np.ndarray,
    phi_1d: np.ndarray,
    base_is_single: bool,
):
    """Per-step SciPy SuperLU fallback for solve_ke_LHS when grid exceeds banded LU limit."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    ntime, nlev, nlat = psi_curr_3d.shape
    n_total = nlev * nlat

    def _build_csc(temp_2d: np.ndarray):
        row, col, val, nnz = _kuoeliassen_rs.build_ke_operator_coo(
            temp_2d, p_1d, phi_1d, 1, n_total * 5
        )
        return coo_matrix(
            (val[:nnz], (row[:nnz], col[:nnz])), shape=(n_total, n_total)
        ).tocsc()

    psi_stab = np.empty((ntime, nlev, nlat), dtype=np.float64)
    psi_res = np.empty((ntime, nlev, nlat), dtype=np.float64)

    if base_is_single:
        l_base_csc = _build_csc(temp_base_3d[0])
        lu_base = splu(l_base_csc)
        psi_base_flat = psi_base_3d[0].ravel()

    for t in range(ntime):
        if not base_is_single:
            l_base_csc = _build_csc(temp_base_3d[t])
            lu_base = splu(l_base_csc)
            psi_base_flat = psi_base_3d[t].ravel()

        l_curr_csc = _build_csc(temp_curr_3d[t])
        delta_l = l_curr_csc - l_base_csc
        rhs_stab = -delta_l.dot(psi_base_flat)
        rhs_res = -delta_l.dot(psi_curr_3d[t].ravel() - psi_base_flat)
        psi_stab[t] = lu_base.solve(rhs_stab).reshape((nlev, nlat))
        psi_res[t] = lu_base.solve(rhs_res).reshape((nlev, nlat))

    return psi_stab, psi_res


# ============================================================================
# Public API
# ============================================================================


def solve_ke(
    v: np.ndarray,
    temperature: np.ndarray,
    vt_eddy: np.ndarray,
    vu_eddy: np.ndarray,
    pressure: np.ndarray,
    latitude: np.ndarray,
    heating: Optional[np.ndarray] = None,
    rad_heating: Optional[np.ndarray] = None,
    latent_heating: Optional[np.ndarray] = None,
    qgpv: bool = False,
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> dict[str, np.ndarray]:
    """
    Solve the Kuo-Eliassen equation for meridional circulation.

    Supports 2D (nlev, nlat) or 3D (ntime, nlev, nlat) input arrays.
    For 3D input, solves for each time step and returns 3D results.

    Parameters
    ----------
    v : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Mean meridional wind [m/s]
    temperature : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Temperature field [K]
    vt_eddy : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Eddy heat flux v'T' [K*m/s]
    vu_eddy : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Eddy momentum flux u'v' [m^2/s^2]
    pressure : ndarray, shape (nlev,)
        Pressure levels [Pa], must be in ascending order (top to surface)
    latitude : ndarray, shape (nlat,)
        Latitude in degrees [-90, 90]
    heating : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat), optional
        Total diabatic heating rate [K/s] (Latent + Radiative)
    rad_heating : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat), optional
        Radiative heating rate [K/s]
    latent_heating : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat), optional
        Latent heating rate [K/s]
    qgpv : bool, optional
        If True, compute and return QGPV balance diagnostic terms (default: False)
    solver : str, optional
        Solver method: 'lu' (default, direct) or 'sor' (iterative)
    omega : float, optional
        SOR relaxation factor (only used when solver='sor', default: 1.8)
    tol : float, optional
        SOR convergence tolerance (only used when solver='sor', default: 1e-8)
    max_iter : int, optional
        SOR maximum iterations (only used when solver='sor', default: 50000)

    Returns
    -------
    result : dict
        Dictionary containing 'PSI', 'D', 'PSI_Q', 'PSI_latent', 'PSI_rad',
        'PSI_vt', 'PSI_vu', 'PSI_x', and if qgpv=True also 'momentum_term',
        'thermal_term', 'residual'.
    """
    v = np.asarray(v)
    temperature = np.asarray(temperature)
    vt_eddy = np.asarray(vt_eddy)
    vu_eddy = np.asarray(vu_eddy)
    pressure = np.asarray(pressure)
    latitude = np.asarray(latitude)

    if v.ndim not in (2, 3):
        raise ValueError(f"v must be 2D or 3D, got {v.ndim}D")

    is_2d = v.ndim == 2
    expected_shape = v.shape
    nlev, nlat = expected_shape[-2], expected_shape[-1]

    _validate_shapes(
        [
            (temperature, expected_shape, "temperature"),
            (vt_eddy, expected_shape, "vt_eddy"),
            (vu_eddy, expected_shape, "vu_eddy"),
            (pressure, (nlev,), "pressure"),
            (latitude, (nlat,), "latitude"),
        ]
    )

    if rad_heating is not None and latent_heating is not None:
        rad_heating = np.asarray(rad_heating)
        latent_heating = np.asarray(latent_heating)
        _validate_shapes(
            [
                (rad_heating, expected_shape, "rad_heating"),
                (latent_heating, expected_shape, "latent_heating"),
            ]
        )
        single_heating_mode = False
    elif heating is not None:
        heating = np.asarray(heating)
        _validate_shapes([(heating, expected_shape, "heating")])
        latent_heating = heating
        rad_heating = np.zeros(expected_shape, dtype=np.float64)
        single_heating_mode = True
    else:
        raise ValueError(
            "Either 'heating' or both 'rad_heating' and 'latent_heating' required"
        )

    v_c, temp_c, lh_c, rh_c, vt_c, vu_c, p_1d, phi_1d = _to_c_f64(
        v,
        temperature,
        latent_heating,
        rad_heating,
        vt_eddy,
        vu_eddy,
        pressure,
        np.deg2rad(latitude),
    )

    v_3d = _as_3d_view(v_c, is_2d)
    temp_3d = _as_3d_view(temp_c, is_2d)
    lh_3d = _as_3d_view(lh_c, is_2d)
    rh_3d = _as_3d_view(rh_c, is_2d)
    vt_3d = _as_3d_view(vt_c, is_2d)
    vu_3d = _as_3d_view(vu_c, is_2d)

    solver_norm = _normalize_solver(solver)
    try:
        result_3d = _kuoeliassen_rs.solve_ke_batch(
            v_3d,
            temp_3d,
            lh_3d,
            rh_3d,
            vt_3d,
            vu_3d,
            p_1d,
            phi_1d,
            single_heating_mode,
            qgpv,
            solver_norm,
            float(omega),
            float(tol),
            int(max_iter),
        )
    except NotImplementedError as exc:
        if "BANDED_LU_SIZE_LIMIT" not in str(exc):
            raise
        result_3d = _solve_ke_scipy_fallback(
            v_3d,
            temp_3d,
            lh_3d,
            rh_3d,
            vt_3d,
            vu_3d,
            p_1d,
            phi_1d,
            single_heating_mode,
            qgpv,
        )

    if is_2d:
        return {key: val[0] for key, val in result_3d.items()}
    return result_3d


def solve_ke_LHS(
    psi_base: np.ndarray,
    temp_base: np.ndarray,
    psi_current: np.ndarray,
    temp_current: np.ndarray,
    pressure: np.ndarray,
    latitude: np.ndarray,
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> dict[str, np.ndarray]:
    """
    Decompose streamfunction anomaly delta_PSI into stability and residual components.

    Solves the left-hand side (LHS) decomposition of the KE equation:
        L_base * delta_PSI = delta_D - delta_L * PSI_base - delta_L * delta_PSI

    Parameters
    ----------
    psi_base : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Base period streamfunction [kg/s]
    temp_base : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Base period temperature [K]
    psi_current : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Current period streamfunction [kg/s]
    temp_current : ndarray, shape (nlev, nlat) or (ntime, nlev, nlat)
        Current period temperature [K]
    pressure : ndarray, shape (nlev,)
        Pressure levels [Pa]
    latitude : ndarray, shape (nlat,)
        Latitude in degrees [-90, 90]
    solver : str, optional
        Solver method: 'lu' (default, direct) or 'sor' (iterative)
    omega : float, optional
        SOR relaxation factor (only used when solver='sor', default: 1.8)
    tol : float, optional
        SOR convergence tolerance (only used when solver='sor', default: 1e-8)
    max_iter : int, optional
        SOR maximum iterations (only used when solver='sor', default: 50000)

    Returns
    -------
    result : dict
        Dictionary containing 'PSI_stability' and 'PSI_residual'.
    """
    psi_base = np.asarray(psi_base)
    temp_base = np.asarray(temp_base)
    psi_current = np.asarray(psi_current)
    temp_current = np.asarray(temp_current)
    pressure = np.asarray(pressure)
    latitude = np.asarray(latitude)

    if psi_current.ndim not in (2, 3):
        raise ValueError(f"psi_current must be 2D or 3D, got {psi_current.ndim}D")

    is_2d = psi_current.ndim == 2
    if is_2d:
        nlev, nlat = psi_current.shape
        _validate_shapes(
            [
                (psi_base, (nlev, nlat), "psi_base"),
                (temp_base, (nlev, nlat), "temp_base"),
                (psi_current, (nlev, nlat), "psi_current"),
                (temp_current, (nlev, nlat), "temp_current"),
                (pressure, (nlev,), "pressure"),
                (latitude, (nlat,), "latitude"),
            ]
        )
    else:
        ntime, nlev, nlat = psi_current.shape
        _validate_shapes([(temp_current, (ntime, nlev, nlat), "temp_current")])
        for name, arr in [("psi_base", psi_base), ("temp_base", temp_base)]:
            if arr.ndim not in (2, 3):
                raise ValueError(f"{name} must be 2D or 3D")
            expected = (ntime, nlev, nlat) if arr.ndim == 3 else (nlev, nlat)
            _validate_shapes([(arr, expected, name)])
        _validate_shapes(
            [
                (pressure, (nlev,), "pressure"),
                (latitude, (nlat,), "latitude"),
            ]
        )

    base_is_single = psi_base.ndim == 2 and temp_base.ndim == 2

    psi_base_c, temp_base_c, psi_curr_c, temp_curr_c, p_1d, phi_1d = _to_c_f64(
        psi_base,
        temp_base,
        psi_current,
        temp_current,
        pressure,
        np.deg2rad(latitude),
    )

    psi_curr_3d = _as_3d_view(psi_curr_c, is_2d)
    temp_curr_3d = _as_3d_view(temp_curr_c, is_2d)

    if base_is_single:
        psi_base_3d = psi_base_c[np.newaxis, :, :]
        temp_base_3d = temp_base_c[np.newaxis, :, :]
    else:
        target_3d_shape = psi_curr_3d.shape
        psi_base_3d = (
            np.ascontiguousarray(
                np.broadcast_to(psi_base_c[np.newaxis, :, :], target_3d_shape),
                dtype=np.float64,
            )
            if psi_base_c.ndim == 2
            else psi_base_c
        )
        temp_base_3d = (
            np.ascontiguousarray(
                np.broadcast_to(temp_base_c[np.newaxis, :, :], target_3d_shape),
                dtype=np.float64,
            )
            if temp_base_c.ndim == 2
            else temp_base_c
        )

    solver_norm = _normalize_solver(solver)
    try:
        psi_stab, psi_res = _kuoeliassen_rs.solve_ke_lhs_batch(
            psi_base_3d,
            temp_base_3d,
            psi_curr_3d,
            temp_curr_3d,
            p_1d,
            phi_1d,
            base_is_single,
            solver_norm,
            float(omega),
            float(tol),
            int(max_iter),
        )
    except NotImplementedError as exc:
        if "BANDED_LU_SIZE_LIMIT" not in str(exc):
            raise
        psi_stab, psi_res = _solve_ke_lhs_scipy_fallback(
            psi_base_3d,
            temp_base_3d,
            psi_curr_3d,
            temp_curr_3d,
            p_1d,
            phi_1d,
            base_is_single,
        )

    if is_2d:
        return {
            "PSI_stability": psi_stab[0],
            "PSI_residual": psi_res[0],
        }
    return {
        "PSI_stability": psi_stab,
        "PSI_residual": psi_res,
    }
