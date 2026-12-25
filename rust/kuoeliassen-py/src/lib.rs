//! PyO3 bindings for the pure-Rust Kuo-Eliassen solver (`kuoeliassen._kuoeliassen_rs`).

use std::borrow::Cow;

use numpy::ndarray::{Array1, Array2, Array3, Axis};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use kuoeliassen_core::gradient::{
    meridional_gradient_2d as core_meridional_gradient_2d,
    meridional_gradient_coeff as core_meridional_gradient_coeff,
    vertical_gradient as core_vertical_gradient, vertical_gradient_2d as core_vertical_gradient_2d,
};
use kuoeliassen_core::operator::build_ke_operator_coo as core_build_ke_operator_coo;
use kuoeliassen_core::qgpv::compute_qgpv_balance_terms as core_compute_qgpv_balance_terms;
use kuoeliassen_core::rhs::compute_rhs_components as core_compute_rhs_components;
use kuoeliassen_core::solver::{
    solve_ke_batch as core_solve_ke_batch, solve_ke_lhs_batch as core_solve_ke_lhs_batch,
};
use kuoeliassen_core::sor::{
    sor_solve_coo as core_sor_solve_coo, sor_solve_ke as core_sor_solve_ke, SorOrdering,
};
use kuoeliassen_core::KeError;

fn ke_err_to_py(err: KeError) -> PyErr {
    match err {
        KeError::SizeLimit | KeError::ZeroPivot => {
            PyNotImplementedError::new_err("BANDED_LU_SIZE_LIMIT")
        }
        KeError::InvalidInput(msg) => PyValueError::new_err(msg),
    }
}

enum ArrayBuf1<'py, T: numpy::Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: numpy::Element + Copy> ArrayBuf1<'py, T> {
    fn as_slice(&self) -> PyResult<&[T]> {
        match self {
            ArrayBuf1::Borrowed(arr) => arr
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string())),
            ArrayBuf1::Owned(v) => Ok(v.as_slice()),
        }
    }
}

enum ArrayBuf2<'py> {
    Borrowed(PyReadonlyArray2<'py, f64>, [usize; 2]),
    Owned(Vec<f64>, [usize; 2]),
}

impl<'py> ArrayBuf2<'py> {
    fn shape(&self) -> [usize; 2] {
        match self {
            ArrayBuf2::Borrowed(_, s) | ArrayBuf2::Owned(_, s) => *s,
        }
    }

    fn as_slice(&self) -> PyResult<&[f64]> {
        match self {
            ArrayBuf2::Borrowed(arr, _) => arr
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string())),
            ArrayBuf2::Owned(v, _) => Ok(v.as_slice()),
        }
    }
}

enum ArrayBuf3<'py> {
    Borrowed(PyReadonlyArray3<'py, f64>, [usize; 3]),
    Owned(Vec<f64>, [usize; 3]),
}

impl<'py> ArrayBuf3<'py> {
    fn shape(&self) -> [usize; 3] {
        match self {
            ArrayBuf3::Borrowed(_, s) | ArrayBuf3::Owned(_, s) => *s,
        }
    }

    fn as_slice(&self) -> PyResult<&[f64]> {
        match self {
            ArrayBuf3::Borrowed(arr, _) => arr
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string())),
            ArrayBuf3::Owned(v, _) => Ok(v.as_slice()),
        }
    }
}

fn ensure_f64_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let f64_dtype = np.getattr("float64")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", f64_dtype)?;
    kwargs.set_item("order", "C")?;
    np.call_method("asarray", (obj,), Some(&kwargs))
}

fn ensure_i32_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let i32_dtype = np.getattr("int32")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", i32_dtype)?;
    kwargs.set_item("order", "C")?;
    np.call_method("asarray", (obj,), Some(&kwargs))
}

fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<ArrayBuf1<'py, f64>> {
    let arr = match obj.extract::<PyReadonlyArray1<'py, f64>>() {
        Ok(a) => a,
        Err(_) => {
            let converted = ensure_f64_array(py, obj)?;
            let a = converted
                .extract::<PyReadonlyArray1<'py, f64>>()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D float64 array")))?;
            return Ok(if a.is_c_contiguous() {
                ArrayBuf1::Borrowed(a)
            } else {
                ArrayBuf1::Owned(a.as_array().iter().copied().collect())
            });
        }
    };
    if arr.is_c_contiguous() {
        Ok(ArrayBuf1::Borrowed(arr))
    } else {
        Ok(ArrayBuf1::Owned(arr.as_array().iter().copied().collect()))
    }
}

fn extract_1d_i32<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<ArrayBuf1<'py, i32>> {
    let arr = match obj.extract::<PyReadonlyArray1<'py, i32>>() {
        Ok(a) => a,
        Err(_) => {
            let converted = ensure_i32_array(py, obj)?;
            let a = converted
                .extract::<PyReadonlyArray1<'py, i32>>()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D int32 array")))?;
            return Ok(if a.is_c_contiguous() {
                ArrayBuf1::Borrowed(a)
            } else {
                ArrayBuf1::Owned(a.as_array().iter().copied().collect())
            });
        }
    };
    if arr.is_c_contiguous() {
        Ok(ArrayBuf1::Borrowed(arr))
    } else {
        Ok(ArrayBuf1::Owned(arr.as_array().iter().copied().collect()))
    }
}

fn extract_2d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<ArrayBuf2<'py>> {
    let arr = match obj.extract::<PyReadonlyArray2<'py, f64>>() {
        Ok(a) => a,
        Err(_) => {
            let converted = ensure_f64_array(py, obj)?;
            let a = converted
                .extract::<PyReadonlyArray2<'py, f64>>()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D float64 array")))?;
            let sh = a.shape();
            let dims = [sh[0], sh[1]];
            return Ok(if a.is_c_contiguous() {
                ArrayBuf2::Borrowed(a, dims)
            } else {
                ArrayBuf2::Owned(a.as_array().iter().copied().collect(), dims)
            });
        }
    };
    let sh = arr.shape();
    let dims = [sh[0], sh[1]];
    if arr.is_c_contiguous() {
        Ok(ArrayBuf2::Borrowed(arr, dims))
    } else {
        Ok(ArrayBuf2::Owned(
            arr.as_array().iter().copied().collect(),
            dims,
        ))
    }
}

fn extract_3d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<ArrayBuf3<'py>> {
    let arr = match obj.extract::<PyReadonlyArray3<'py, f64>>() {
        Ok(a) => a,
        Err(_) => {
            let converted = ensure_f64_array(py, obj)?;
            let a = converted
                .extract::<PyReadonlyArray3<'py, f64>>()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a 3D float64 array")))?;
            let sh = a.shape();
            let dims = [sh[0], sh[1], sh[2]];
            return Ok(if a.is_c_contiguous() {
                ArrayBuf3::Borrowed(a, dims)
            } else {
                ArrayBuf3::Owned(a.as_array().iter().copied().collect(), dims)
            });
        }
    };
    let sh = arr.shape();
    let dims = [sh[0], sh[1], sh[2]];
    if arr.is_c_contiguous() {
        Ok(ArrayBuf3::Borrowed(arr, dims))
    } else {
        Ok(ArrayBuf3::Owned(
            arr.as_array().iter().copied().collect(),
            dims,
        ))
    }
}

#[inline]
fn vec_to_py1<'py, T: numpy::Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyArray1<T>> {
    Array1::from_vec(data).into_pyarray(py)
}

#[inline]
fn vec_to_py2<'py, T: numpy::Element>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[inline]
fn vec_to_py3<'py>(
    py: Python<'py>,
    d0: usize,
    d1: usize,
    d2: usize,
    data: Vec<f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let arr = Array3::from_shape_vec((d0, d1, d2), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
fn vertical_gradient<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f_buf = extract_1d_f64(py, field, "field")?;
    let p_buf = extract_1d_f64(py, p, "p")?;
    let f_s = f_buf.as_slice()?;
    let p_s = p_buf.as_slice()?;
    if f_s.len() != p_s.len() {
        return Err(PyValueError::new_err("field and p length mismatch"));
    }
    let mut grad = vec![0.0; f_s.len()];
    py.detach(|| core_vertical_gradient(f_s, p_s, &mut grad))
        .map_err(ke_err_to_py)?;
    Ok(vec_to_py1(py, grad))
}

#[pyfunction]
fn meridional_gradient_coeff<'py>(
    py: Python<'py>,
    phi: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let phi_buf = extract_1d_f64(py, phi, "phi")?;
    let phi_s = phi_buf.as_slice()?;
    let mut out = vec![0.0; phi_s.len()];
    py.detach(|| core_meridional_gradient_coeff(phi_s, &mut out))
        .map_err(ke_err_to_py)?;
    Ok(vec_to_py1(py, out))
}

#[pyfunction]
fn meridional_gradient_2d<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    radius: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let f_buf = extract_2d_f64(py, field, "field")?;
    let phi_buf = extract_1d_f64(py, phi, "phi")?;
    let [nlev, nlat] = f_buf.shape();
    let phi_s = phi_buf.as_slice()?;
    if nlat != phi_s.len() {
        return Err(PyValueError::new_err(
            "field latitude dimension and phi length mismatch",
        ));
    }
    let f_s = f_buf.as_slice()?;
    let mut grad = vec![0.0; nlev * nlat];
    py.detach(|| core_meridional_gradient_2d(f_s, phi_s, radius, nlev, nlat, &mut grad))
        .map_err(ke_err_to_py)?;
    vec_to_py2(py, nlev, nlat, grad)
}

#[pyfunction]
fn vertical_gradient_2d<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let f_buf = extract_2d_f64(py, field, "field")?;
    let p_buf = extract_1d_f64(py, p, "p")?;
    let [nlev, nlat] = f_buf.shape();
    let p_s = p_buf.as_slice()?;
    if nlev != p_s.len() {
        return Err(PyValueError::new_err(
            "field level dimension and p length mismatch",
        ));
    }
    let f_s = f_buf.as_slice()?;
    let mut grad = vec![0.0; nlev * nlat];
    py.detach(|| core_vertical_gradient_2d(f_s, p_s, nlev, nlat, &mut grad))
        .map_err(ke_err_to_py)?;
    vec_to_py2(py, nlev, nlat, grad)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn compute_rhs_components<'py>(
    py: Python<'py>,
    v_mean: &Bound<'py, PyAny>,
    temp: &Bound<'py, PyAny>,
    latent_heating: &Bound<'py, PyAny>,
    rad_heating: &Bound<'py, PyAny>,
    vt_eddy: &Bound<'py, PyAny>,
    vu_eddy: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    keep_poles: i32,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let v_b = extract_2d_f64(py, v_mean, "v_mean")?;
    let t_b = extract_2d_f64(py, temp, "temp")?;
    let l_b = extract_2d_f64(py, latent_heating, "latent_heating")?;
    let r_b = extract_2d_f64(py, rad_heating, "rad_heating")?;
    let vt_b = extract_2d_f64(py, vt_eddy, "vt_eddy")?;
    let vu_b = extract_2d_f64(py, vu_eddy, "vu_eddy")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;

    let [nlev, nlat] = v_b.shape();
    if t_b.shape() != [nlev, nlat]
        || l_b.shape() != [nlev, nlat]
        || r_b.shape() != [nlev, nlat]
        || vt_b.shape() != [nlev, nlat]
        || vu_b.shape() != [nlev, nlat]
        || p_b.as_slice()?.len() != nlev
        || phi_b.as_slice()?.len() != nlat
    {
        return Err(PyValueError::new_err(
            "compute_rhs_components input shape mismatch",
        ));
    }

    let v_s = v_b.as_slice()?;
    let t_s = t_b.as_slice()?;
    let l_s = l_b.as_slice()?;
    let r_s = r_b.as_slice()?;
    let vt_s = vt_b.as_slice()?;
    let vu_s = vu_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;

    let out = py
        .detach(|| {
            core_compute_rhs_components(
                v_s, t_s, l_s, r_s, vt_s, vu_s, p_s, phi_s, nlev, nlat, keep_poles,
            )
        })
        .map_err(ke_err_to_py)?;

    Ok((
        vec_to_py2(py, nlev, nlat, out.d_dtcond)?,
        vec_to_py2(py, nlev, nlat, out.d_rad)?,
        vec_to_py2(py, nlev, nlat, out.d_vt)?,
        vec_to_py2(py, nlev, nlat, out.d_vu)?,
        vec_to_py2(py, nlev, nlat, out.d_x)?,
        vec_to_py2(py, nlev, nlat, out.f_friction)?,
    ))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn build_ke_operator_coo<'py>(
    py: Python<'py>,
    temp: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    keep_poles: i32,
    max_nnz: i64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
)> {
    if max_nnz <= 0 {
        return Err(PyValueError::new_err("max_nnz must be positive"));
    }
    let max_nnz_u = max_nnz as usize;
    let t_b = extract_2d_f64(py, temp, "temp")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;
    let [nlev, nlat] = t_b.shape();
    if p_b.as_slice()?.len() != nlev || phi_b.as_slice()?.len() != nlat {
        return Err(PyValueError::new_err(
            "build_ke_operator_coo input shape mismatch",
        ));
    }

    let mut row = vec![0i32; max_nnz_u];
    let mut col = vec![0i32; max_nnz_u];
    let mut values = vec![0.0f64; max_nnz_u];

    let t_s = t_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;
    let nnz = py
        .detach(|| {
            core_build_ke_operator_coo(
                t_s,
                p_s,
                phi_s,
                nlev,
                nlat,
                keep_poles,
                max_nnz_u,
                &mut row,
                &mut col,
                &mut values,
            )
        })
        .map_err(ke_err_to_py)?;

    Ok((
        vec_to_py1(py, row),
        vec_to_py1(py, col),
        vec_to_py1(py, values),
        nnz,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn compute_qgpv_balance_terms<'py>(
    py: Python<'py>,
    temp: &Bound<'py, PyAny>,
    v_mean: &Bound<'py, PyAny>,
    f_friction: &Bound<'py, PyAny>,
    q_diabatic: &Bound<'py, PyAny>,
    vt_eddy: &Bound<'py, PyAny>,
    vu_eddy: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let t_b = extract_2d_f64(py, temp, "temp")?;
    let v_b = extract_2d_f64(py, v_mean, "v_mean")?;
    let ff_b = extract_2d_f64(py, f_friction, "f_friction")?;
    let q_b = extract_2d_f64(py, q_diabatic, "q_diabatic")?;
    let vt_b = extract_2d_f64(py, vt_eddy, "vt_eddy")?;
    let vu_b = extract_2d_f64(py, vu_eddy, "vu_eddy")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;

    let [nlev, nlat] = t_b.shape();
    if v_b.shape() != [nlev, nlat]
        || ff_b.shape() != [nlev, nlat]
        || q_b.shape() != [nlev, nlat]
        || vt_b.shape() != [nlev, nlat]
        || vu_b.shape() != [nlev, nlat]
        || p_b.as_slice()?.len() != nlev
        || phi_b.as_slice()?.len() != nlat
    {
        return Err(PyValueError::new_err(
            "compute_qgpv_balance_terms shape mismatch",
        ));
    }

    let t_s = t_b.as_slice()?;
    let v_s = v_b.as_slice()?;
    let ff_s = ff_b.as_slice()?;
    let q_s = q_b.as_slice()?;
    let vt_s = vt_b.as_slice()?;
    let vu_s = vu_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;

    let (mt, tt) = py
        .detach(|| {
            core_compute_qgpv_balance_terms(t_s, v_s, ff_s, q_s, vt_s, vu_s, p_s, phi_s, nlev, nlat)
        })
        .map_err(ke_err_to_py)?;

    Ok((
        vec_to_py2(py, nlev, nlat, mt)?,
        vec_to_py2(py, nlev, nlat, tt)?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sor_solve_ke<'py>(
    py: Python<'py>,
    temp: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    rhs: &Bound<'py, PyAny>,
    keep_poles: i32,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> PyResult<(
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let t_b = extract_2d_f64(py, temp, "temp")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;
    let rhs_b = extract_3d_f64(py, rhs, "rhs")?;

    let [nlev, nlat] = t_b.shape();
    let [r0, r1, nrhs] = rhs_b.shape();
    if p_b.as_slice()?.len() != nlev || phi_b.as_slice()?.len() != nlat || r0 != nlev || r1 != nlat
    {
        return Err(PyValueError::new_err("sor_solve_ke input shape mismatch"));
    }

    // Reorder (nlev, nlat, nrhs) -> nrhs components of C-order (nlev, nlat)
    let rhs_slice = rhs_b.as_slice()?;
    let n = nlev * nlat;
    let mut rhs_by_comp = vec![vec![0.0; n]; nrhs];
    for idx in 0..n {
        let base = idx * nrhs;
        for c in 0..nrhs {
            rhs_by_comp[c][idx] = rhs_slice[base + c];
        }
    }

    let t_s = t_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;

    let out = py
        .detach(|| {
            core_sor_solve_ke(
                t_s,
                p_s,
                phi_s,
                &rhs_by_comp,
                nlev,
                nlat,
                keep_poles,
                omega,
                tol,
                max_iter,
                SorOrdering::RedBlack,
            )
        })
        .map_err(ke_err_to_py)?;

    // Pack [nrhs][nlev * nlat] back into C-order (nlev, nlat, nrhs)
    let mut sol_c = vec![0.0; n * nrhs];
    for c in 0..nrhs {
        let comp = &out.solutions[c * n..(c + 1) * n];
        for idx in 0..n {
            sol_c[idx * nrhs + c] = comp[idx];
        }
    }

    Ok((
        vec_to_py3(py, nlev, nlat, nrhs, sol_c)?,
        vec_to_py1(py, out.iterations),
        vec_to_py1(py, out.residuals),
        vec_to_py1(py, out.status),
    ))
}

#[pyfunction]
#[pyo3(signature = (row_coo, col_coo, val_coo, rhs, n, nnz, nrhs, omega, tol, max_iter))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sor_solve_coo<'py>(
    py: Python<'py>,
    row_coo: &Bound<'py, PyAny>,
    col_coo: &Bound<'py, PyAny>,
    val_coo: &Bound<'py, PyAny>,
    rhs: &Bound<'py, PyAny>,
    n: usize,
    nnz: usize,
    nrhs: usize,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let row_b = extract_1d_i32(py, row_coo, "row_coo")?;
    let col_b = extract_1d_i32(py, col_coo, "col_coo")?;
    let val_b = extract_1d_f64(py, val_coo, "val_coo")?;

    if row_b.as_slice()?.len() < nnz
        || col_b.as_slice()?.len() < nnz
        || val_b.as_slice()?.len() < nnz
    {
        return Err(PyValueError::new_err(
            "sor_solve_coo COO array shorter than nnz",
        ));
    }

    // Extract rhs (n, nrhs) and convert to column-major [nrhs][n]
    let rhs_arr = match rhs.extract::<PyReadonlyArray2<'py, f64>>() {
        Ok(a) => a,
        Err(_) => {
            let conv = ensure_f64_array(py, rhs)?;
            conv.extract::<PyReadonlyArray2<'py, f64>>()
                .map_err(|_| PyValueError::new_err("rhs must be a 2D float64 array"))?
        }
    };
    let sh = rhs_arr.shape();
    if sh[0] != n || sh[1] != nrhs {
        return Err(PyValueError::new_err("sor_solve_coo input shape mismatch"));
    }

    let rhs_col_major: Cow<'_, [f64]> = if rhs_arr.is_c_contiguous() {
        let slice = rhs_arr
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut buf = vec![0.0; n * nrhs];
        for i in 0..n {
            let row = &slice[i * nrhs..(i + 1) * nrhs];
            for c in 0..nrhs {
                buf[c * n + i] = row[c];
            }
        }
        Cow::Owned(buf)
    } else if let Ok(raw_slice) = rhs_arr.as_slice() {
        Cow::Borrowed(raw_slice)
    } else {
        let view = rhs_arr.as_array();
        let mut buf = Vec::with_capacity(n * nrhs);
        for col in view.axis_iter(Axis(1)) {
            buf.extend(col.iter().copied());
        }
        Cow::Owned(buf)
    };

    let row_s = row_b.as_slice()?;
    let col_s = col_b.as_slice()?;
    let val_s = val_b.as_slice()?;
    let rhs_s = rhs_col_major.as_ref();

    let out = py
        .detach(|| {
            core_sor_solve_coo(
                row_s, col_s, val_s, rhs_s, n, nnz, nrhs, omega, tol, max_iter,
            )
        })
        .map_err(ke_err_to_py)?;

    // Transpose column-major solutions [nrhs][n] to C-contiguous (n, nrhs)
    let mut sol_c = vec![0.0; n * nrhs];
    for c in 0..nrhs {
        let col = &out.solutions[c * n..(c + 1) * n];
        for i in 0..n {
            sol_c[i * nrhs + c] = col[i];
        }
    }

    Ok((
        vec_to_py2(py, n, nrhs, sol_c)?,
        vec_to_py1(py, out.iterations),
        vec_to_py1(py, out.residuals),
        vec_to_py1(py, out.status),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    v,
    temp,
    latent_heating,
    rad_heating,
    vt_eddy,
    vu_eddy,
    p,
    phi,
    single_heating = false,
    qgpv = false,
    solver = "lu",
    omega = 1.8,
    tol = 1e-8,
    max_iter = 50000
))]
#[allow(clippy::too_many_arguments)]
fn solve_ke_batch<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    temp: &Bound<'py, PyAny>,
    latent_heating: &Bound<'py, PyAny>,
    rad_heating: &Bound<'py, PyAny>,
    vt_eddy: &Bound<'py, PyAny>,
    vu_eddy: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    single_heating: bool,
    qgpv: bool,
    solver: &str,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let v_b = extract_3d_f64(py, v, "v")?;
    let t_b = extract_3d_f64(py, temp, "temp")?;
    let lh_b = extract_3d_f64(py, latent_heating, "latent_heating")?;
    let rh_b = extract_3d_f64(py, rad_heating, "rad_heating")?;
    let vt_b = extract_3d_f64(py, vt_eddy, "vt_eddy")?;
    let vu_b = extract_3d_f64(py, vu_eddy, "vu_eddy")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;

    let [ntime, nlev, nlat] = v_b.shape();
    if t_b.shape() != [ntime, nlev, nlat]
        || lh_b.shape() != [ntime, nlev, nlat]
        || rh_b.shape() != [ntime, nlev, nlat]
        || vt_b.shape() != [ntime, nlev, nlat]
        || vu_b.shape() != [ntime, nlev, nlat]
        || p_b.as_slice()?.len() != nlev
        || phi_b.as_slice()?.len() != nlat
    {
        return Err(PyValueError::new_err("solve_ke_batch input shape mismatch"));
    }

    let v_s = v_b.as_slice()?;
    let t_s = t_b.as_slice()?;
    let lh_s = lh_b.as_slice()?;
    let rh_s = rh_b.as_slice()?;
    let vt_s = vt_b.as_slice()?;
    let vu_s = vu_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;

    let out = py
        .detach(|| {
            core_solve_ke_batch(
                v_s,
                t_s,
                lh_s,
                rh_s,
                vt_s,
                vu_s,
                p_s,
                phi_s,
                ntime,
                nlev,
                nlat,
                single_heating,
                qgpv,
                solver,
                omega,
                tol,
                max_iter,
            )
        })
        .map_err(ke_err_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("PSI", vec_to_py3(py, ntime, nlev, nlat, out.psi)?)?;
    dict.set_item("D", vec_to_py3(py, ntime, nlev, nlat, out.d_total)?)?;
    dict.set_item("PSI_Q", vec_to_py3(py, ntime, nlev, nlat, out.psi_q)?)?;
    dict.set_item(
        "PSI_latent",
        vec_to_py3(py, ntime, nlev, nlat, out.psi_latent)?,
    )?;
    dict.set_item("PSI_rad", vec_to_py3(py, ntime, nlev, nlat, out.psi_rad)?)?;
    dict.set_item("PSI_vt", vec_to_py3(py, ntime, nlev, nlat, out.psi_vt)?)?;
    dict.set_item("PSI_vu", vec_to_py3(py, ntime, nlev, nlat, out.psi_vu)?)?;
    dict.set_item("PSI_x", vec_to_py3(py, ntime, nlev, nlat, out.psi_x)?)?;

    if let (Some(mt), Some(tt), Some(res)) = (out.momentum_term, out.thermal_term, out.residual) {
        dict.set_item("momentum_term", vec_to_py3(py, ntime, nlev, nlat, mt)?)?;
        dict.set_item("thermal_term", vec_to_py3(py, ntime, nlev, nlat, tt)?)?;
        dict.set_item("residual", vec_to_py3(py, ntime, nlev, nlat, res)?)?;
    }

    Ok(dict)
}

enum BaseBuf<'py> {
    TwoD(ArrayBuf2<'py>),
    ThreeD(ArrayBuf3<'py>),
}

impl<'py> BaseBuf<'py> {
    fn as_slice(&self) -> PyResult<&[f64]> {
        match self {
            BaseBuf::TwoD(b) => b.as_slice(),
            BaseBuf::ThreeD(b) => b.as_slice(),
        }
    }
}

fn extract_2d_or_3d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<BaseBuf<'py>> {
    if obj.extract::<PyReadonlyArray3<'py, f64>>().is_ok() {
        return Ok(BaseBuf::ThreeD(extract_3d_f64(py, obj, name)?));
    }
    if obj.extract::<PyReadonlyArray2<'py, f64>>().is_ok() {
        return Ok(BaseBuf::TwoD(extract_2d_f64(py, obj, name)?));
    }
    let converted = ensure_f64_array(py, obj)?;
    let ndim: usize = converted.getattr("ndim")?.extract()?;
    if ndim == 3 {
        Ok(BaseBuf::ThreeD(extract_3d_f64(py, &converted, name)?))
    } else if ndim == 2 {
        Ok(BaseBuf::TwoD(extract_2d_f64(py, &converted, name)?))
    } else {
        Err(PyValueError::new_err(format!("{name} must be 2D or 3D")))
    }
}

#[pyfunction]
#[pyo3(signature = (
    psi_base,
    temp_base,
    psi_curr,
    temp_curr,
    p,
    phi,
    base_is_single = true,
    solver = "lu",
    omega = 1.8,
    tol = 1e-8,
    max_iter = 50000
))]
#[allow(clippy::too_many_arguments)]
fn solve_ke_lhs_batch<'py>(
    py: Python<'py>,
    psi_base: &Bound<'py, PyAny>,
    temp_base: &Bound<'py, PyAny>,
    psi_curr: &Bound<'py, PyAny>,
    temp_curr: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    base_is_single: bool,
    solver: &str,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
    let pb_b = extract_2d_or_3d_f64(py, psi_base, "psi_base")?;
    let tb_b = extract_2d_or_3d_f64(py, temp_base, "temp_base")?;
    let pc_b = extract_3d_f64(py, psi_curr, "psi_curr")?;
    let tc_b = extract_3d_f64(py, temp_curr, "temp_curr")?;
    let p_b = extract_1d_f64(py, p, "p")?;
    let phi_b = extract_1d_f64(py, phi, "phi")?;

    let [ntime, nlev, nlat] = pc_b.shape();
    if tc_b.shape() != [ntime, nlev, nlat]
        || p_b.as_slice()?.len() != nlev
        || phi_b.as_slice()?.len() != nlat
    {
        return Err(PyValueError::new_err(
            "solve_ke_lhs_batch input shape mismatch",
        ));
    }

    let check_base = |buf: &BaseBuf<'py>, name: &str| -> PyResult<()> {
        match buf {
            BaseBuf::TwoD(b) => {
                if !base_is_single || b.shape() != [nlev, nlat] {
                    return Err(PyValueError::new_err(format!("{name} shape mismatch")));
                }
            }
            BaseBuf::ThreeD(b) => {
                let expected = if base_is_single {
                    [1, nlev, nlat]
                } else {
                    [ntime, nlev, nlat]
                };
                if b.shape() != expected {
                    return Err(PyValueError::new_err(format!("{name} shape mismatch")));
                }
            }
        }
        Ok(())
    };
    check_base(&pb_b, "psi_base")?;
    check_base(&tb_b, "temp_base")?;

    let pb_s = pb_b.as_slice()?;
    let tb_s = tb_b.as_slice()?;
    let pc_s = pc_b.as_slice()?;
    let tc_s = tc_b.as_slice()?;
    let p_s = p_b.as_slice()?;
    let phi_s = phi_b.as_slice()?;

    let (stab, res) = py
        .detach(|| {
            core_solve_ke_lhs_batch(
                pb_s,
                tb_s,
                pc_s,
                tc_s,
                p_s,
                phi_s,
                ntime,
                nlev,
                nlat,
                base_is_single,
                solver,
                omega,
                tol,
                max_iter,
            )
        })
        .map_err(ke_err_to_py)?;

    Ok((
        vec_to_py3(py, ntime, nlev, nlat, stab)?,
        vec_to_py3(py, ntime, nlev, nlat, res)?,
    ))
}

#[pymodule]
fn _kuoeliassen_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vertical_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(meridional_gradient_coeff, m)?)?;
    m.add_function(wrap_pyfunction!(meridional_gradient_2d, m)?)?;
    m.add_function(wrap_pyfunction!(vertical_gradient_2d, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rhs_components, m)?)?;
    m.add_function(wrap_pyfunction!(build_ke_operator_coo, m)?)?;
    m.add_function(wrap_pyfunction!(compute_qgpv_balance_terms, m)?)?;
    m.add(
        "compute_QGPV_balance_terms",
        m.getattr("compute_qgpv_balance_terms")?,
    )?;
    m.add_function(wrap_pyfunction!(sor_solve_ke, m)?)?;
    m.add_function(wrap_pyfunction!(sor_solve_coo, m)?)?;
    m.add_function(wrap_pyfunction!(solve_ke_batch, m)?)?;
    m.add_function(wrap_pyfunction!(solve_ke_lhs_batch, m)?)?;
    Ok(())
}
