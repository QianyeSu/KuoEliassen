"""
xarray interface for KuoEliassen Solver
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
import xarray as xr

from .core import solve_ke, solve_ke_LHS
from .utils import normalize_latitude, normalize_pressure


def _compute_sort_order(values: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (forward_order, inverse_order) to sort 1D array ascending, or (None, None) if already sorted."""
    if values.size <= 1 or bool(np.all(np.diff(values) >= 0)):
        return None, None
    order = np.argsort(values, kind="mergesort")
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return order, inv


def _extract_ordered_array(
    da: xr.DataArray,
    target_dims: Sequence[Hashable],
    p_order: np.ndarray | None,
    lat_order: np.ndarray | None,
) -> np.ndarray:
    """Transpose DataArray to target_dims and reorder spatial axes to ascending order."""
    if list(da.dims) != list(target_dims):
        da = da.transpose(*target_dims)
    arr = da.values
    if p_order is not None:
        arr = arr[..., p_order, :]
    if lat_order is not None:
        arr = arr[..., :, lat_order]
    return arr


def _restore_array_order(
    arr: np.ndarray,
    inv_p: np.ndarray | None,
    inv_lat: np.ndarray | None,
    target_dims: Sequence[Hashable],
    orig_dims: Sequence[Hashable],
) -> np.ndarray:
    """Invert spatial sorting permutations and transpose back to orig_dims."""
    if inv_p is not None:
        arr = arr[..., inv_p, :]
    if inv_lat is not None:
        arr = arr[..., :, inv_lat]
    if list(target_dims) != list(orig_dims):
        perm = [target_dims.index(d) for d in orig_dims]
        arr = np.transpose(arr, perm)
    return arr


def _build_spatial_plan(
    ref: xr.DataArray,
    pressure_dim: str,
    latitude_dim: str,
):
    """Build dimension plan, normalized coordinates, and sort/inverse permutations."""
    orig_dims: list[Hashable] = list(ref.dims)
    other_dims = [d for d in orig_dims if d not in (pressure_dim, latitude_dim)]
    target_dims: list[Hashable] = [*other_dims, pressure_dim, latitude_dim]

    p_raw = np.asarray(ref[pressure_dim].values)
    lat_raw = np.asarray(ref[latitude_dim].values)

    pressure_pa = normalize_pressure(p_raw)
    latitude_deg = normalize_latitude(lat_raw)

    p_order, inv_p = _compute_sort_order(p_raw)
    lat_order, inv_lat = _compute_sort_order(lat_raw)

    return orig_dims, other_dims, target_dims, pressure_pa, latitude_deg, p_order, inv_p, lat_order, inv_lat


def solve_ke_xarray(
    v: xr.DataArray,
    temperature: xr.DataArray,
    vt_eddy: xr.DataArray,
    vu_eddy: xr.DataArray,
    pressure_dim: str = "level",
    latitude_dim: str = "lat",
    heating: xr.DataArray | None = None,
    rad_heating: xr.DataArray | None = None,
    latent_heating: xr.DataArray | None = None,
    qgpv: bool = False,
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> xr.Dataset:
    """
    Solve Kuo-Eliassen equation with xarray interface.

    Parameters
    ----------
    v : xr.DataArray
        Mean meridional wind [m/s]
    temperature : xr.DataArray
        Temperature field [K]
    vt_eddy : xr.DataArray
        Eddy heat flux v'T' [K*m/s]
    vu_eddy : xr.DataArray
        Eddy momentum flux u'v' [m^2/s^2]
    pressure_dim : str, default='level'
        Name of pressure dimension
    latitude_dim : str, default='lat'
        Name of latitude dimension
    heating : xr.DataArray, optional
        Total diabatic heating rate [K/s] (use this OR rad_heating+latent_heating)
    rad_heating : xr.DataArray, optional
        Radiative heating rate [K/s] (must be used with latent_heating)
    latent_heating : xr.DataArray, optional
        Latent heating rate [K/s] (must be used with rad_heating)
    qgpv : bool, default=False
        If True, compute QGPV balance diagnostic terms
    solver : str, default='lu'
        Solver method: 'lu' (direct) or 'sor' (iterative)
    omega : float, default=1.8
        SOR relaxation factor (only used when solver='sor')
    tol : float, default=1e-8
        SOR convergence tolerance (only used when solver='sor')
    max_iter : int, default=50000
        SOR maximum iterations (only used when solver='sor')

    Returns
    -------
    result : xr.Dataset
        Dataset containing PSI, D, PSI_Q, PSI_latent, PSI_rad, PSI_vt, PSI_vu,
        PSI_x, and (when qgpv=True) momentum_term, thermal_term, residual.
    """
    if (rad_heating is None or latent_heating is None) and heating is None:
        raise ValueError(
            "Either 'heating' or both 'rad_heating' and 'latent_heating' must be provided"
        )

    (
        orig_dims,
        other_dims,
        target_dims,
        pressure_pa,
        latitude_deg,
        p_order,
        inv_p,
        lat_order,
        inv_lat,
    ) = _build_spatial_plan(temperature, pressure_dim, latitude_dim)

    v_arr = _extract_ordered_array(v, target_dims, p_order, lat_order)
    temp_arr = _extract_ordered_array(temperature, target_dims, p_order, lat_order)
    vt_arr = _extract_ordered_array(vt_eddy, target_dims, p_order, lat_order)
    vu_arr = _extract_ordered_array(vu_eddy, target_dims, p_order, lat_order)

    rad_arg: np.ndarray | None = None
    lat_arg: np.ndarray | None = None
    heat_arg: np.ndarray | None = None
    if rad_heating is not None and latent_heating is not None:
        rad_arr = _extract_ordered_array(rad_heating, target_dims, p_order, lat_order)
        lat_arr = _extract_ordered_array(latent_heating, target_dims, p_order, lat_order)
    else:
        assert heating is not None
        heat_arr = _extract_ordered_array(heating, target_dims, p_order, lat_order)

    other_shape = temp_arr.shape[:-2]
    nlev, nlat = temp_arr.shape[-2], temp_arr.shape[-1]
    if len(other_dims) > 1:
        v_arr = v_arr.reshape((-1, nlev, nlat))
        temp_arr = temp_arr.reshape((-1, nlev, nlat))
        vt_arr = vt_arr.reshape((-1, nlev, nlat))
        vu_arr = vu_arr.reshape((-1, nlev, nlat))
        if rad_heating is not None and latent_heating is not None:
            rad_arg = rad_arr.reshape((-1, nlev, nlat))
            lat_arg = lat_arr.reshape((-1, nlev, nlat))
        else:
            heat_arg = heat_arr.reshape((-1, nlev, nlat))
    else:
        if rad_heating is not None and latent_heating is not None:
            rad_arg = rad_arr
            lat_arg = lat_arr
        else:
            heat_arg = heat_arr

    result_dict = solve_ke(
        v_arr,
        temp_arr,
        vt_arr,
        vu_arr,
        pressure_pa,
        latitude_deg,
        heating=heat_arg,
        rad_heating=rad_arg,
        latent_heating=lat_arg,
        qgpv=qgpv,
        solver=solver,
        omega=omega,
        tol=tol,
        max_iter=max_iter,
    )

    coords = {
        dim: temperature.coords[dim]
        for dim in orig_dims
        if dim in temperature.coords
    }

    data_vars = {}
    for key, values in result_dict.items():
        if len(other_dims) > 1:
            values = values.reshape((*other_shape, nlev, nlat))
        restored = _restore_array_order(values, inv_p, inv_lat, target_dims, orig_dims)

        if key.startswith("PSI"):
            attrs = {"units": "kg/s", "long_name": f"{key} streamfunction component"}
        elif key == "D":
            attrs = {"units": "K/s", "long_name": "Total RHS forcing"}
        else:
            attrs = {"units": "s^-2", "long_name": key.replace("_", " ").title()}

        data_vars[key] = xr.DataArray(
            restored, dims=orig_dims, coords=coords, attrs=attrs
        )

    result_ds = xr.Dataset(data_vars)
    result_ds.attrs["title"] = "Kuo-Eliassen Circulation Solution"
    result_ds.attrs["solver"] = "KuoEliassen v2.0"
    return result_ds


def solve_ke_LHS_xarray(
    psi_base: xr.DataArray,
    temp_base: xr.DataArray,
    psi_current: xr.DataArray,
    temp_current: xr.DataArray,
    pressure_dim: str = "level",
    latitude_dim: str = "lat",
    solver: str = "lu",
    omega: float = 1.8,
    tol: float = 1e-8,
    max_iter: int = 50000,
) -> xr.Dataset:
    """
    Decompose streamfunction anomaly into stability and residual components (xarray interface).

    Parameters
    ----------
    psi_base : xr.DataArray
        Base period streamfunction [kg/s]
    temp_base : xr.DataArray
        Base period temperature [K]
    psi_current : xr.DataArray
        Current period streamfunction [kg/s]
    temp_current : xr.DataArray
        Current period temperature [K]
    pressure_dim : str, default='level'
        Name of pressure dimension
    latitude_dim : str, default='lat'
        Name of latitude dimension
    solver : str, default='lu'
        Solver method: 'lu' (direct) or 'sor' (iterative)
    omega : float, default=1.8
        SOR relaxation factor (only used when solver='sor')
    tol : float, default=1e-8
        SOR convergence tolerance (only used when solver='sor')
    max_iter : int, default=50000
        SOR maximum iterations (only used when solver='sor')

    Returns
    -------
    result : xr.Dataset
        Dataset containing PSI_stability and PSI_residual.
    """
    if temp_base.dims != temp_current.dims:
        raise ValueError(
            f"Dimension mismatch: temp_base dims {temp_base.dims} vs temp_current dims {temp_current.dims}"
        )

    (
        orig_dims,
        other_dims,
        target_dims,
        pressure_pa,
        latitude_deg,
        p_order,
        inv_p,
        lat_order,
        inv_lat,
    ) = _build_spatial_plan(temp_base, pressure_dim, latitude_dim)

    psi_base_arr = _extract_ordered_array(psi_base, target_dims, p_order, lat_order)
    temp_base_arr = _extract_ordered_array(temp_base, target_dims, p_order, lat_order)
    psi_curr_arr = _extract_ordered_array(psi_current, target_dims, p_order, lat_order)
    temp_curr_arr = _extract_ordered_array(temp_current, target_dims, p_order, lat_order)

    other_shape = temp_curr_arr.shape[:-2]
    nlev, nlat = temp_curr_arr.shape[-2], temp_curr_arr.shape[-1]
    if len(other_dims) > 1:
        psi_base_arr = psi_base_arr.reshape((-1, nlev, nlat))
        temp_base_arr = temp_base_arr.reshape((-1, nlev, nlat))
        psi_curr_arr = psi_curr_arr.reshape((-1, nlev, nlat))
        temp_curr_arr = temp_curr_arr.reshape((-1, nlev, nlat))

    result_dict = solve_ke_LHS(
        psi_base_arr,
        temp_base_arr,
        psi_curr_arr,
        temp_curr_arr,
        pressure_pa,
        latitude_deg,
        solver=solver,
        omega=omega,
        tol=tol,
        max_iter=max_iter,
    )

    coords = {
        dim: psi_current.coords[dim]
        for dim in orig_dims
        if dim in psi_current.coords
    }

    data_vars = {}
    for key, values in result_dict.items():
        if len(other_dims) > 1:
            values = values.reshape((*other_shape, nlev, nlat))
        restored = _restore_array_order(values, inv_p, inv_lat, target_dims, orig_dims)
        attrs = {"units": "kg/s", "long_name": key.replace("_", " ").title()}
        data_vars[key] = xr.DataArray(
            restored, dims=orig_dims, coords=coords, attrs=attrs
        )

    result_ds = xr.Dataset(data_vars)
    result_ds.attrs["title"] = "Kuo-Eliassen LHS Decomposition"
    result_ds.attrs["solver"] = "KuoEliassen v2.0"
    return result_ds
