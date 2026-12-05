//! Spatial finite-difference gradient kernels on `(nlev, nlat)` pressure-latitude grids.

use crate::KeError;

/// Compute the 1D vertical gradient `∂field/∂p` using centered differences in the interior
/// and one-sided differences at the top and bottom pressure levels.
pub fn vertical_gradient(field: &[f64], p: &[f64], grad: &mut [f64]) -> Result<(), KeError> {
    let nlev = p.len();
    if nlev < 2 {
        return Err(KeError::InvalidInput(
            "p must have at least 2 pressure levels".to_string(),
        ));
    }
    if field.len() != nlev || grad.len() != nlev {
        return Err(KeError::InvalidInput(
            "field, p, and grad length mismatch".to_string(),
        ));
    }

    // Forward difference at top (k = 0)
    grad[0] = (field[1] - field[0]) / (p[1] - p[0]);

    // Central difference in interior
    for k in 1..nlev - 1 {
        let dp_up = p[k] - p[k - 1];
        let dp_down = p[k + 1] - p[k];
        grad[k] = (field[k + 1] - field[k - 1]) / (dp_up + dp_down);
    }

    // Backward difference at bottom (k = nlev - 1)
    grad[nlev - 1] = (field[nlev - 1] - field[nlev - 2]) / (p[nlev - 1] - p[nlev - 2]);
    Ok(())
}

/// Compute latitude spacing array `dphi[j] = phi[j+1] - phi[j]` with the last spacing repeated.
pub fn meridional_gradient_coeff(phi: &[f64], dphi_array: &mut [f64]) -> Result<(), KeError> {
    let nlat = phi.len();
    if nlat < 2 {
        return Err(KeError::InvalidInput(
            "phi must have at least 2 latitude points".to_string(),
        ));
    }
    if dphi_array.len() != nlat {
        return Err(KeError::InvalidInput(
            "phi and dphi_array length mismatch".to_string(),
        ));
    }

    for j in 0..nlat - 1 {
        dphi_array[j] = phi[j + 1] - phi[j];
    }
    dphi_array[nlat - 1] = dphi_array[nlat - 2];
    Ok(())
}

/// Precompute inverse meridional metric distances `1.0 / dy[j]` for `meridional_gradient_2d`.
#[inline]
pub(crate) fn compute_inv_dy(phi: &[f64], radius: f64, inv_dy: &mut [f64]) {
    let nlat = phi.len();
    inv_dy[0] = 1.0 / ((phi[1] - phi[0]) * radius);
    for j in 1..nlat - 1 {
        let dphi_forward = phi[j + 1] - phi[j];
        let dphi_backward = phi[j] - phi[j - 1];
        inv_dy[j] = 1.0 / ((dphi_forward + dphi_backward) * radius);
    }
    inv_dy[nlat - 1] = 1.0 / ((phi[nlat - 1] - phi[nlat - 2]) * radius);
}

/// Compute meridional gradient `∂field/∂y` using precomputed `inv_dy`.
/// Both `field` and `grad` are C-contiguous `(nlev, nlat)` (`k * nlat + j`).
#[inline]
pub(crate) fn meridional_gradient_2d_with_inv_dy(
    field: &[f64],
    inv_dy: &[f64],
    nlev: usize,
    nlat: usize,
    grad: &mut [f64],
) {
    let inv0 = inv_dy[0];
    let inv_last = inv_dy[nlat - 1];

    for k in 0..nlev {
        let row_off = k * nlat;
        let f_row = &field[row_off..row_off + nlat];
        let g_row = &mut grad[row_off..row_off + nlat];

        g_row[0] = (f_row[1] - f_row[0]) * inv0;
        if nlat > 2 {
            let f_prev = &f_row[0..nlat - 2];
            let f_next = &f_row[2..nlat];
            let g_mid = &mut g_row[1..nlat - 1];
            let inv_mid = &inv_dy[1..nlat - 1];
            for j in 0..nlat - 2 {
                g_mid[j] = (f_next[j] - f_prev[j]) * inv_mid[j];
            }
        }
        g_row[nlat - 1] = (f_row[nlat - 1] - f_row[nlat - 2]) * inv_last;
    }
}

/// Compute meridional gradient `∂field/∂y` on a C-contiguous `(nlev, nlat)` grid.
pub fn meridional_gradient_2d(
    field: &[f64],
    phi: &[f64],
    radius: f64,
    nlev: usize,
    nlat: usize,
    grad: &mut [f64],
) -> Result<(), KeError> {
    if nlev == 0 || nlat < 2 {
        return Err(KeError::InvalidInput(
            "meridional_gradient_2d requires nlev >= 1 and nlat >= 2".to_string(),
        ));
    }
    let expected = nlev * nlat;
    if field.len() != expected || grad.len() != expected || phi.len() != nlat {
        return Err(KeError::InvalidInput(
            "meridional_gradient_2d shape mismatch".to_string(),
        ));
    }

    let mut inv_dy = vec![0.0; nlat];
    compute_inv_dy(phi, radius, &mut inv_dy);
    meridional_gradient_2d_with_inv_dy(field, &inv_dy, nlev, nlat, grad);
    Ok(())
}

/// Compute vertical gradient `∂field/∂p` on a C-contiguous `(nlev, nlat)` grid
/// without extra validation (caller validates sizes).
#[inline]
pub(crate) fn vertical_gradient_2d_unchecked(
    field: &[f64],
    p: &[f64],
    nlev: usize,
    nlat: usize,
    grad: &mut [f64],
) {
    let inv_dp0 = 1.0 / (p[1] - p[0]);
    {
        let f0 = &field[0..nlat];
        let f1 = &field[nlat..2 * nlat];
        let g0 = &mut grad[0..nlat];
        for j in 0..nlat {
            g0[j] = (f1[j] - f0[j]) * inv_dp0;
        }
    }

    for k in 1..nlev - 1 {
        let dp_up = p[k] - p[k - 1];
        let dp_down = p[k + 1] - p[k];
        let inv_dp = 1.0 / (dp_up + dp_down);
        let f_prev = &field[(k - 1) * nlat..k * nlat];
        let f_next = &field[(k + 1) * nlat..(k + 2) * nlat];
        let g_curr = &mut grad[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            g_curr[j] = (f_next[j] - f_prev[j]) * inv_dp;
        }
    }

    let last = nlev - 1;
    let inv_dp_last = 1.0 / (p[last] - p[last - 1]);
    let f_prev = &field[(last - 1) * nlat..last * nlat];
    let f_last = &field[last * nlat..(last + 1) * nlat];
    let g_last = &mut grad[last * nlat..(last + 1) * nlat];
    for j in 0..nlat {
        g_last[j] = (f_last[j] - f_prev[j]) * inv_dp_last;
    }
}

/// Compute vertical gradient `∂field/∂p` on a C-contiguous `(nlev, nlat)` grid.
pub fn vertical_gradient_2d(
    field: &[f64],
    p: &[f64],
    nlev: usize,
    nlat: usize,
    grad: &mut [f64],
) -> Result<(), KeError> {
    if nlev < 2 || nlat == 0 {
        return Err(KeError::InvalidInput(
            "vertical_gradient_2d requires nlev >= 2 and nlat >= 1".to_string(),
        ));
    }
    let expected = nlev * nlat;
    if field.len() != expected || grad.len() != expected || p.len() != nlev {
        return Err(KeError::InvalidInput(
            "vertical_gradient_2d shape mismatch".to_string(),
        ));
    }

    vertical_gradient_2d_unchecked(field, p, nlev, nlat, grad);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vertical_gradient_1d_linear() {
        let p = [10000.0, 30000.0, 50000.0, 85000.0, 100000.0];
        let field: Vec<f64> = p.iter().map(|&pv| 3.5 * pv - 12.0).collect();
        let mut grad = vec![0.0; p.len()];
        vertical_gradient(&field, &p, &mut grad).unwrap();
        for &g in &grad {
            assert!((g - 3.5).abs() < 1e-12);
        }
    }

    #[test]
    fn test_meridional_gradient_coeff_and_2d() {
        let phi = [-0.5, -0.2, 0.1, 0.45, 0.9];
        let mut dphi = vec![0.0; phi.len()];
        meridional_gradient_coeff(&phi, &mut dphi).unwrap();
        assert!((dphi[0] - 0.3).abs() < 1e-15);
        assert!((dphi[3] - 0.45).abs() < 1e-15);
        assert!((dphi[4] - dphi[3]).abs() < 1e-15);

        let radius = 6.371e6;
        let nlev = 3;
        let nlat = phi.len();
        let mut field = vec![0.0; nlev * nlat];
        for k in 0..nlev {
            for j in 0..nlat {
                field[k * nlat + j] = (k as f64 + 1.0) * (2.0 * radius * phi[j]);
            }
        }
        let mut grad = vec![0.0; nlev * nlat];
        meridional_gradient_2d(&field, &phi, radius, nlev, nlat, &mut grad).unwrap();
        for k in 0..nlev {
            let expected = 2.0 * (k as f64 + 1.0);
            for j in 0..nlat {
                assert!((grad[k * nlat + j] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_vertical_gradient_2d_linear() {
        let p = [10000.0, 50000.0, 70000.0, 100000.0];
        let nlev = p.len();
        let nlat = 4;
        let mut field = vec![0.0; nlev * nlat];
        for k in 0..nlev {
            for j in 0..nlat {
                field[k * nlat + j] = (j as f64 + 1.5) * p[k] + 5.0;
            }
        }
        let mut grad = vec![0.0; nlev * nlat];
        vertical_gradient_2d(&field, &p, nlev, nlat, &mut grad).unwrap();
        for k in 0..nlev {
            for j in 0..nlat {
                assert!((grad[k * nlat + j] - (j as f64 + 1.5)).abs() < 1e-12);
            }
        }
    }
}
