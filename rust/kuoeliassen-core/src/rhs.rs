//! Right-hand-side forcing terms (`D_dtcond`, `D_rad`, `D_vt`, `D_vu`, `D_x`, `F_friction`)
//! for the Kuo-Eliassen equation.

use crate::gradient::{
    compute_inv_dy, meridional_gradient_2d_with_inv_dy, vertical_gradient_2d_unchecked,
};
use crate::KeError;

/// Specific gas constant for dry air `[J / (kg K)]`.
pub const R_GAS: f64 = 287.0;
/// Earth's mean radius `[m]`.
pub const A_EARTH: f64 = 6.371e6;
/// Earth's angular velocity `[rad / s]`.
pub const OMEGA: f64 = 7.292e-5;
/// Polar cosine floor to avoid division by zero.
pub const EPS_COS: f64 = 1.0e-6;

/// Output container for `compute_rhs_components`.
#[derive(Debug, Clone)]
pub struct RhsComponents {
    pub d_dtcond: Vec<f64>,
    pub d_rad: Vec<f64>,
    pub d_vt: Vec<f64>,
    pub d_vu: Vec<f64>,
    pub d_x: Vec<f64>,
    pub f_friction: Vec<f64>,
}

/// Precomputed 1D latitude/pressure factors and reusable `(nlev, nlat)` scratch buffers
/// for zero-allocation RHS evaluation across time steps.
#[derive(Debug, Clone)]
pub struct RhsWorkspace {
    nlev: usize,
    nlat: usize,
    inv_dy: Vec<f64>,
    cos_phi: Vec<f64>,
    inv_cos_safe: Vec<f64>,
    cos2_phi: Vec<f64>,
    inv_cos2_safe: Vec<f64>,
    f_cor: Vec<f64>,
    r_over_p: Vec<f64>,
    work_a: Vec<f64>,
    work_b: Vec<f64>,
}

impl RhsWorkspace {
    /// Allocate workspace and precompute 1D grid factors for `(p, phi)`.
    pub fn new(p: &[f64], phi: &[f64]) -> Result<Self, KeError> {
        let nlev = p.len();
        let nlat = phi.len();
        if nlev < 2 || nlat < 2 {
            return Err(KeError::InvalidInput(
                "compute_rhs_components requires nlev >= 2 and nlat >= 2".to_string(),
            ));
        }

        let mut inv_dy = vec![0.0; nlat];
        compute_inv_dy(phi, A_EARTH, &mut inv_dy);

        let mut cos_phi = Vec::with_capacity(nlat);
        let mut inv_cos_safe = Vec::with_capacity(nlat);
        let mut cos2_phi = Vec::with_capacity(nlat);
        let mut inv_cos2_safe = Vec::with_capacity(nlat);
        let mut f_cor = Vec::with_capacity(nlat);

        for &ph in phi {
            let c = ph.cos();
            let c_safe = if c.abs() < EPS_COS {
                EPS_COS.copysign(c)
            } else {
                c
            };
            cos_phi.push(c);
            inv_cos_safe.push(1.0 / c_safe);
            cos2_phi.push(c * c);
            inv_cos2_safe.push(1.0 / (c_safe * c_safe));
            f_cor.push(2.0 * OMEGA * ph.sin());
        }

        let r_over_p: Vec<f64> = p.iter().map(|&pv| R_GAS / pv).collect();
        let size = nlev * nlat;

        Ok(Self {
            nlev,
            nlat,
            inv_dy,
            cos_phi,
            inv_cos_safe,
            cos2_phi,
            inv_cos2_safe,
            f_cor,
            r_over_p,
            work_a: vec![0.0; size],
            work_b: vec![0.0; size],
        })
    }

    /// Create a fresh scratch-buffer clone sharing the precomputed 1D grid factors.
    #[inline]
    pub fn clone_for_thread(&self) -> Self {
        self.clone()
    }
}

/// Compute all 6 RHS forcing components into caller-provided output slices.
#[allow(clippy::too_many_arguments)]
pub fn compute_rhs_components_into(
    ws: &mut RhsWorkspace,
    v_mean: &[f64],
    latent_heating: &[f64],
    rad_heating: &[f64],
    vt_eddy: &[f64],
    vu_eddy: &[f64],
    p: &[f64],
    single_heating: bool,
    d_dtcond: &mut [f64],
    d_rad: &mut [f64],
    d_vt: &mut [f64],
    d_vu: &mut [f64],
    d_x: &mut [f64],
    f_friction: &mut [f64],
) -> Result<(), KeError> {
    let nlev = ws.nlev;
    let nlat = ws.nlat;
    let size = nlev * nlat;
    if v_mean.len() != size
        || latent_heating.len() != size
        || rad_heating.len() != size
        || vt_eddy.len() != size
        || vu_eddy.len() != size
        || p.len() != nlev
        || d_dtcond.len() != size
        || d_rad.len() != size
        || d_vt.len() != size
        || d_vu.len() != size
        || d_x.len() != size
        || f_friction.len() != size
    {
        return Err(KeError::InvalidInput(
            "compute_rhs_components shape mismatch".to_string(),
        ));
    }

    // 1. D_dtcond = (R / p) * d(Q_latent) / dy
    meridional_gradient_2d_with_inv_dy(latent_heating, &ws.inv_dy, nlev, nlat, &mut ws.work_a);
    for k in 0..nlev {
        let rp = ws.r_over_p[k];
        let src = &ws.work_a[k * nlat..(k + 1) * nlat];
        let dst = &mut d_dtcond[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = rp * src[j];
        }
    }

    // 2. D_rad = (R / p) * d(Q_rad) / dy
    if single_heating {
        d_rad.fill(0.0);
    } else {
        meridional_gradient_2d_with_inv_dy(rad_heating, &ws.inv_dy, nlev, nlat, &mut ws.work_a);
        for k in 0..nlev {
            let rp = ws.r_over_p[k];
            let src = &ws.work_a[k * nlat..(k + 1) * nlat];
            let dst = &mut d_rad[k * nlat..(k + 1) * nlat];
            for j in 0..nlat {
                dst[j] = rp * src[j];
            }
        }
    }

    // 3. D_vt = -(R / p) * d/dy( d(v'T' cos)/dy / cos_safe )
    for k in 0..nlev {
        let vt_row = &vt_eddy[k * nlat..(k + 1) * nlat];
        let dst = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = vt_row[j] * ws.cos_phi[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_a, &ws.inv_dy, nlev, nlat, &mut ws.work_b);
    for k in 0..nlev {
        let row = &mut ws.work_b[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            row[j] *= ws.inv_cos_safe[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_b, &ws.inv_dy, nlev, nlat, &mut ws.work_a);
    for k in 0..nlev {
        let neg_rp = -ws.r_over_p[k];
        let src = &ws.work_a[k * nlat..(k + 1) * nlat];
        let dst = &mut d_vt[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = neg_rp * src[j];
        }
    }

    // 4. VU_cos = u'v' * cos^2 -> dvu_dlat = d(VU_cos)/dy
    for k in 0..nlev {
        let vu_row = &vu_eddy[k * nlat..(k + 1) * nlat];
        let dst = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = vu_row[j] * ws.cos2_phi[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_a, &ws.inv_dy, nlev, nlat, &mut ws.work_b);

    // D_vu = f * d(dvu_dlat)/dp / cos_safe^2
    vertical_gradient_2d_unchecked(&ws.work_b, p, nlev, nlat, &mut ws.work_a);
    for k in 0..nlev {
        let src = &ws.work_a[k * nlat..(k + 1) * nlat];
        let dst = &mut d_vu[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = ws.f_cor[j] * src[j] * ws.inv_cos2_safe[j];
        }
    }

    // 5. F_friction = dvu_dlat / cos_safe^2 - v_mean * f; D_x = -f * d(F_friction)/dp
    for k in 0..nlev {
        let dvu_row = &ws.work_b[k * nlat..(k + 1) * nlat];
        let v_row = &v_mean[k * nlat..(k + 1) * nlat];
        let f_row = &mut f_friction[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            f_row[j] = dvu_row[j] * ws.inv_cos2_safe[j] - v_row[j] * ws.f_cor[j];
        }
    }
    vertical_gradient_2d_unchecked(f_friction, p, nlev, nlat, &mut ws.work_a);
    for k in 0..nlev {
        let src = &ws.work_a[k * nlat..(k + 1) * nlat];
        let dst = &mut d_x[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = -ws.f_cor[j] * src[j];
        }
    }

    Ok(())
}

/// Compute all 6 RHS forcing components for a single `(nlev, nlat)` field slice.
#[allow(clippy::too_many_arguments)]
pub fn compute_rhs_components(
    v_mean: &[f64],
    temp: &[f64],
    latent_heating: &[f64],
    rad_heating: &[f64],
    vt_eddy: &[f64],
    vu_eddy: &[f64],
    p: &[f64],
    phi: &[f64],
    nlev: usize,
    nlat: usize,
    _keep_poles: i32,
) -> Result<RhsComponents, KeError> {
    let size = nlev * nlat;
    if temp.len() != size {
        return Err(KeError::InvalidInput(
            "compute_rhs_components temp shape mismatch".to_string(),
        ));
    }
    let mut ws = RhsWorkspace::new(p, phi)?;
    let mut out = RhsComponents {
        d_dtcond: vec![0.0; size],
        d_rad: vec![0.0; size],
        d_vt: vec![0.0; size],
        d_vu: vec![0.0; size],
        d_x: vec![0.0; size],
        f_friction: vec![0.0; size],
    };
    compute_rhs_components_into(
        &mut ws,
        v_mean,
        latent_heating,
        rad_heating,
        vt_eddy,
        vu_eddy,
        p,
        false,
        &mut out.d_dtcond,
        &mut out.d_rad,
        &mut out.d_vt,
        &mut out.d_vu,
        &mut out.d_x,
        &mut out.f_friction,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rhs_zero_inputs_produce_zero() {
        let p = [10000.0, 50000.0, 100000.0];
        let phi = [-0.5, 0.0, 0.5];
        let nlev = p.len();
        let nlat = phi.len();
        let zeros = vec![0.0; nlev * nlat];
        let temp = vec![270.0; nlev * nlat];

        let out = compute_rhs_components(
            &zeros, &temp, &zeros, &zeros, &zeros, &zeros, &p, &phi, nlev, nlat, 1,
        )
        .unwrap();

        for arr in [
            &out.d_dtcond,
            &out.d_rad,
            &out.d_vt,
            &out.d_vu,
            &out.d_x,
            &out.f_friction,
        ] {
            assert!(arr.iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn test_rhs_polar_cosine_guard() {
        let p = [20000.0, 60000.0, 100000.0];
        let phi = [
            -std::f64::consts::FRAC_PI_2,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ];
        let nlev = p.len();
        let nlat = phi.len();
        let size = nlev * nlat;
        let ones = vec![1.0; size];
        let temp = vec![270.0; size];

        let out = compute_rhs_components(
            &ones, &temp, &ones, &ones, &ones, &ones, &p, &phi, nlev, nlat, 1,
        )
        .unwrap();

        for arr in [
            &out.d_dtcond,
            &out.d_rad,
            &out.d_vt,
            &out.d_vu,
            &out.d_x,
            &out.f_friction,
        ] {
            assert!(arr.iter().all(|x| x.is_finite()));
        }
    }
}
