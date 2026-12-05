//! Quasi-Geostrophic Potential Vorticity (QGPV) balance diagnostic terms.

use crate::gradient::{
    compute_inv_dy, meridional_gradient_2d_with_inv_dy, vertical_gradient_2d_unchecked,
};
use crate::KeError;

/// Specific gas constant for dry air `[J / (kg K)]` matching `KuoEliassen_QGPV_Balance.f90`.
pub const R_GAS: f64 = 287.047;
/// Specific heat at constant pressure `[J / (kg K)]`.
pub const C_P: f64 = 1004.6;
/// Poisson exponent `kappa = R_GAS / C_P`.
pub const KAPPA: f64 = R_GAS / C_P;
/// Earth's mean radius `[m]`.
pub const A_EARTH: f64 = 6.371e6;
/// Earth's angular velocity `[rad / s]`.
pub const OMEGA: f64 = 7.292e-5;
/// Reference surface pressure `[Pa]`.
pub const P0: f64 = 100000.0;
/// Polar cosine floor.
pub const EPS_COS: f64 = 1.0e-6;
/// Minimum static stability magnitude before setting thermal term to zero.
pub const EPS_DTHETA: f64 = 1.0e-12;
/// Polar latitude threshold (`89 deg` in radians) beyond which outputs are masked with `NaN`.
pub const POLAR_THRESHOLD: f64 = 1.5533430342749532;

/// Reusable 1D precomputed factors and scratch buffers for QGPV diagnostics.
#[derive(Debug, Clone)]
pub struct QgpvWorkspace {
    nlev: usize,
    nlat: usize,
    inv_dy: Vec<f64>,
    cos_phi: Vec<f64>,
    inv_cos_safe: Vec<f64>,
    cos2_phi: Vec<f64>,
    inv_cos2_safe: Vec<f64>,
    f_cor: Vec<f64>,
    p0_over_p_kappa: Vec<f64>,
    is_polar: Vec<bool>,
    work_a: Vec<f64>,
    work_b: Vec<f64>,
    theta: Vec<f64>,
    dtheta_dp: Vec<f64>,
}

impl QgpvWorkspace {
    /// Allocate workspace and precompute 1D grid factors for `(p, phi)`.
    pub fn new(p: &[f64], phi: &[f64]) -> Result<Self, KeError> {
        let nlev = p.len();
        let nlat = phi.len();
        if nlev < 2 || nlat < 2 {
            return Err(KeError::InvalidInput(
                "compute_qgpv_balance_terms requires nlev >= 2 and nlat >= 2".to_string(),
            ));
        }

        let mut inv_dy = vec![0.0; nlat];
        compute_inv_dy(phi, A_EARTH, &mut inv_dy);

        let mut cos_phi = Vec::with_capacity(nlat);
        let mut inv_cos_safe = Vec::with_capacity(nlat);
        let mut cos2_phi = Vec::with_capacity(nlat);
        let mut inv_cos2_safe = Vec::with_capacity(nlat);
        let mut f_cor = Vec::with_capacity(nlat);
        let mut is_polar = Vec::with_capacity(nlat);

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
            is_polar.push(ph.abs() > POLAR_THRESHOLD);
        }

        let p0_over_p_kappa: Vec<f64> = p.iter().map(|&pv| (P0 / pv).powf(KAPPA)).collect();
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
            p0_over_p_kappa,
            is_polar,
            work_a: vec![0.0; size],
            work_b: vec![0.0; size],
            theta: vec![0.0; size],
            dtheta_dp: vec![0.0; size],
        })
    }
}

/// Compute `momentum_term` and `thermal_term` in-place using precomputed workspace.
#[allow(clippy::too_many_arguments)]
pub fn compute_qgpv_balance_terms_into(
    ws: &mut QgpvWorkspace,
    temp: &[f64],
    f_friction: &[f64],
    q_diabatic: &[f64],
    vt_eddy: &[f64],
    vu_eddy: &[f64],
    p: &[f64],
    momentum_term: &mut [f64],
    thermal_term: &mut [f64],
) -> Result<(), KeError> {
    let nlev = ws.nlev;
    let nlat = ws.nlat;
    let size = nlev * nlat;
    if temp.len() != size
        || f_friction.len() != size
        || q_diabatic.len() != size
        || vt_eddy.len() != size
        || vu_eddy.len() != size
        || p.len() != nlev
        || momentum_term.len() != size
        || thermal_term.len() != size
    {
        return Err(KeError::InvalidInput(
            "compute_qgpv_balance_terms shape mismatch".to_string(),
        ));
    }

    // PART 1: MOMENTUM TERM = ∂F_total/∂y
    // VU_cos = u'v' * cos^2(φ)
    for k in 0..nlev {
        let vu_row = &vu_eddy[k * nlat..(k + 1) * nlat];
        let dst = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            dst[j] = vu_row[j] * ws.cos2_phi[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_a, &ws.inv_dy, nlev, nlat, &mut ws.work_b);

    // F_total = F_friction - dvu_dlat / cos_safe^2
    for k in 0..nlev {
        let ff_row = &f_friction[k * nlat..(k + 1) * nlat];
        let dvu_row = &ws.work_b[k * nlat..(k + 1) * nlat];
        let ft_row = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            ft_row[j] = ff_row[j] - dvu_row[j] * ws.inv_cos2_safe[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_a, &ws.inv_dy, nlev, nlat, momentum_term);

    // PART 2: THERMAL TERM = f * (∂Q_total_θ/∂p) / (∂θ/∂p)
    for k in 0..nlev {
        let pk = ws.p0_over_p_kappa[k];
        let t_row = &temp[k * nlat..(k + 1) * nlat];
        let vt_row = &vt_eddy[k * nlat..(k + 1) * nlat];
        let th_row = &mut ws.theta[k * nlat..(k + 1) * nlat];
        let vtc_row = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            th_row[j] = t_row[j] * pk;
            vtc_row[j] = vt_row[j] * ws.cos_phi[j];
        }
    }
    meridional_gradient_2d_with_inv_dy(&ws.work_a, &ws.inv_dy, nlev, nlat, &mut ws.work_b);

    // Q_total_θ = (θ / T) * (Q_diabatic - dvt_dlat / cos_safe)
    for k in 0..nlev {
        let t_row = &temp[k * nlat..(k + 1) * nlat];
        let th_row = &ws.theta[k * nlat..(k + 1) * nlat];
        let q_row = &q_diabatic[k * nlat..(k + 1) * nlat];
        let dvt_row = &ws.work_b[k * nlat..(k + 1) * nlat];
        let qth_row = &mut ws.work_a[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            let eddy_heat_conv = -dvt_row[j] * ws.inv_cos_safe[j];
            qth_row[j] = (th_row[j] / t_row[j]) * (q_row[j] + eddy_heat_conv);
        }
    }

    vertical_gradient_2d_unchecked(&ws.theta, p, nlev, nlat, &mut ws.dtheta_dp);
    vertical_gradient_2d_unchecked(&ws.work_a, p, nlev, nlat, &mut ws.work_b);

    for k in 0..nlev {
        let dth_row = &ws.dtheta_dp[k * nlat..(k + 1) * nlat];
        let dq_row = &ws.work_b[k * nlat..(k + 1) * nlat];
        let tt_row = &mut thermal_term[k * nlat..(k + 1) * nlat];
        for j in 0..nlat {
            if dth_row[j].abs() < EPS_DTHETA {
                tt_row[j] = 0.0;
            } else {
                tt_row[j] = ws.f_cor[j] * dq_row[j] / dth_row[j];
            }
        }
    }

    // Post-processing: mask |phi| > POLAR_THRESHOLD with NaN
    for (j, &polar) in ws.is_polar.iter().enumerate() {
        if polar {
            for k in 0..nlev {
                momentum_term[k * nlat + j] = f64::NAN;
                thermal_term[k * nlat + j] = f64::NAN;
            }
        }
    }

    Ok(())
}

/// Compute QGPV balance momentum and thermal terms on `(nlev, nlat)` fields.
#[allow(clippy::too_many_arguments)]
pub fn compute_qgpv_balance_terms(
    temp: &[f64],
    v_mean: &[f64],
    f_friction: &[f64],
    q_diabatic: &[f64],
    vt_eddy: &[f64],
    vu_eddy: &[f64],
    p: &[f64],
    phi: &[f64],
    nlev: usize,
    nlat: usize,
) -> Result<(Vec<f64>, Vec<f64>), KeError> {
    let size = nlev * nlat;
    if v_mean.len() != size {
        return Err(KeError::InvalidInput(
            "compute_qgpv_balance_terms v_mean shape mismatch".to_string(),
        ));
    }
    let mut ws = QgpvWorkspace::new(p, phi)?;
    let mut momentum_term = vec![0.0; size];
    let mut thermal_term = vec![0.0; size];
    compute_qgpv_balance_terms_into(
        &mut ws,
        temp,
        f_friction,
        q_diabatic,
        vt_eddy,
        vu_eddy,
        p,
        &mut momentum_term,
        &mut thermal_term,
    )?;
    Ok((momentum_term, thermal_term))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qgpv_polar_nan_mask() {
        let p = [20000.0, 50000.0, 90000.0];
        let phi = [-89.5_f64.to_radians(), 0.0, 89.5_f64.to_radians()];
        let nlev = p.len();
        let nlat = phi.len();
        let size = nlev * nlat;
        let temp = vec![260.0; size];
        let zeros = vec![0.0; size];
        let ones = vec![1e-5; size];

        let (mt, tt) = compute_qgpv_balance_terms(
            &temp, &zeros, &ones, &ones, &zeros, &zeros, &p, &phi, nlev, nlat,
        )
        .unwrap();

        for k in 0..nlev {
            assert!(mt[k * nlat].is_nan());
            assert!(tt[k * nlat].is_nan());
            assert!(mt[k * nlat + 1].is_finite());
            assert!(tt[k * nlat + 1].is_finite());
            assert!(mt[k * nlat + 2].is_nan());
            assert!(tt[k * nlat + 2].is_nan());
        }
    }
}
