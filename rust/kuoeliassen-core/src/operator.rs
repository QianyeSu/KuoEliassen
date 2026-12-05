//! Sparse 5-point stencil and COO operator assembly for the Kuo-Eliassen LHS operator `L`.

use crate::KeError;

/// Gravitational acceleration `[m / s^2]`.
pub const G: f64 = 9.81;
/// Specific gas constant for dry air `[J / (kg K)]`.
pub const R_GAS: f64 = 287.0;
/// Earth's angular velocity `[rad / s]`.
pub const OMEGA: f64 = 7.292e-5;
/// Earth's mean radius `[m]`.
pub const RADIUS: f64 = 6.371e6;
/// Pi constant matching `KuoEliassen_Operator.f90`.
pub const PI: f64 = std::f64::consts::PI;
/// Unsigned polar cosine floor matching `KuoEliassen_Operator.f90`.
pub const EPS_COS: f64 = 1.0e-6;
/// Reference surface pressure `[Pa]`.
pub const P0: f64 = 100000.0;

/// Precomputed 1D grid geometry and pressure/latitude weights for building `L` operators.
#[derive(Debug, Clone)]
pub struct KeOperatorGeometry {
    pub nlev: usize,
    pub nlat: usize,
    pub j_start: usize,
    pub j_end: usize,
    pub m_lat: usize,
    inv_dp1: Vec<f64>,
    inv_dp2: Vec<f64>,
    inv_dlat1: Vec<f64>,
    inv_dlat2: Vec<f64>,
    p0_over_p_pow: Vec<f64>,
    inv_dp_diff_theta: Vec<f64>,
    m_dp: Vec<f64>,
    p_vals: Vec<f64>,
}

impl KeOperatorGeometry {
    /// Precompute operator geometry for `(p, phi, keep_poles)`.
    pub fn new(p: &[f64], phi: &[f64], keep_poles: i32) -> Result<Self, KeError> {
        let nlev = p.len();
        let nlat = phi.len();
        if nlev < 2 {
            return Err(KeError::InvalidInput(
                "operator requires nlev >= 2".to_string(),
            ));
        }

        let (j_start, j_end) = if keep_poles == 0 {
            if nlat < 8 {
                return Err(KeError::InvalidInput(
                    "keep_poles=0 requires at least 8 latitude points".to_string(),
                ));
            }
            (3usize, nlat - 3)
        } else {
            if nlat < 2 {
                return Err(KeError::InvalidInput(
                    "operator requires nlat >= 2".to_string(),
                ));
            }
            (0usize, nlat)
        };

        let m_lat = j_end - j_start;

        let mut inv_dp1 = Vec::with_capacity(nlev - 1);
        for k in 0..nlev - 1 {
            inv_dp1.push(1.0 / (p[k + 1] - p[k]));
        }

        let mut inv_dp2 = vec![0.0; nlev];
        inv_dp2[0] = 1.0 / (p[1] - p[0]);
        inv_dp2[nlev - 1] = 1.0 / (p[nlev - 1] - p[nlev - 2]);
        for k in 1..nlev - 1 {
            inv_dp2[k] = 1.0 / (0.5 * (p[k + 1] - p[k - 1]));
        }

        let mut inv_dlat1 = Vec::with_capacity(m_lat - 1);
        for i in 0..m_lat - 1 {
            let dphi = phi[j_start + i + 1] - phi[j_start + i];
            let cos_mid = (phi[j_start + i] + 0.5 * dphi).cos();
            inv_dlat1.push(1.0 / (dphi * RADIUS * cos_mid));
        }

        let mut inv_dlat2 = vec![0.0; m_lat];
        inv_dlat2[0] = 1.0 / (phi[j_start + 1] - phi[j_start]);
        inv_dlat2[m_lat - 1] = 1.0 / (phi[j_end - 1] - phi[j_end - 2]);
        for i in 1..m_lat - 1 {
            inv_dlat2[i] = 1.0 / (0.5 * (phi[j_start + i + 1] - phi[j_start + i - 1]));
        }

        let kappa = 2.0 / 7.0;
        let p0_over_p_pow: Vec<f64> = p.iter().map(|&pv| (P0 / pv).powf(kappa)).collect();

        let mut inv_dp_diff_theta = vec![0.0; nlev];
        inv_dp_diff_theta[0] = 1.0 / (p[1] - p[0]);
        for k in 1..nlev - 1 {
            inv_dp_diff_theta[k] = 1.0 / (p[k + 1] - p[k - 1]);
        }
        inv_dp_diff_theta[nlev - 1] = 1.0 / (p[nlev - 1] - p[nlev - 2]);

        let mut m_dp = Vec::with_capacity(m_lat);
        for i in 0..m_lat {
            let ph = phi[j_start + i];
            let f = 2.0 * OMEGA * ph.sin();
            let mut cos_phi = ph.cos();
            if cos_phi.abs() < EPS_COS {
                cos_phi = EPS_COS;
            }
            m_dp.push((G * f * f) / (2.0 * PI * RADIUS * cos_phi));
        }

        Ok(Self {
            nlev,
            nlat,
            j_start,
            j_end,
            m_lat,
            inv_dp1,
            inv_dp2,
            inv_dlat1,
            inv_dlat2,
            p0_over_p_pow,
            inv_dp_diff_theta,
            m_dp,
            p_vals: p.to_vec(),
        })
    }

    /// Total number of matrix rows/columns (`nlev * m_lat`).
    #[inline]
    pub fn n_total(&self) -> usize {
        self.nlev * self.m_lat
    }

    /// Exact number of COO non-zero entries produced for this grid.
    #[inline]
    pub fn exact_nnz(&self) -> usize {
        5 * self.nlev * self.m_lat - 2 * (self.nlev + self.m_lat)
    }
}

/// Structured 5-point stencil representation of the Kuo-Eliassen operator `L`
/// in C-contiguous `(nlev, m_lat)` order (`idx = k * m_lat + i`).
#[derive(Debug, Clone)]
pub struct KeStencil {
    pub nlev: usize,
    pub m_lat: usize,
    pub diag: Vec<f64>,
    pub north: Vec<f64>,
    pub south: Vec<f64>,
    pub up: Vec<f64>,
    pub down: Vec<f64>,
}

impl KeStencil {
    /// Allocate an uninitialized zeroed stencil for `(nlev, m_lat)`.
    pub fn zeros(nlev: usize, m_lat: usize) -> Self {
        let n = nlev * m_lat;
        Self {
            nlev,
            m_lat,
            diag: vec![0.0; n],
            north: vec![0.0; n],
            south: vec![0.0; n],
            up: vec![0.0; n],
            down: vec![0.0; n],
        }
    }

    /// Compute `y = A * x` for any vector `x` in `k * m_lat + i` ordering.
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        let n = self.nlev;
        let m = self.m_lat;
        debug_assert_eq!(x.len(), n * m);
        debug_assert_eq!(y.len(), n * m);

        for k in 0..n {
            let row = k * m;
            for i in 0..m {
                let idx = row + i;
                let mut sum = self.diag[idx] * x[idx];
                if i + 1 < m {
                    sum += self.north[idx] * x[idx + 1];
                }
                if i > 0 {
                    sum += self.south[idx] * x[idx - 1];
                }
                if k + 1 < n {
                    sum += self.up[idx] * x[idx + m];
                }
                if k > 0 {
                    sum += self.down[idx] * x[idx - m];
                }
                y[idx] = sum;
            }
        }
    }

    /// Matrix-free evaluation of `-(L_curr - self) * psi_base` and
    /// `-(L_curr - self) * (psi_curr - psi_base)` into `rhs_stab` and `rhs_res`.
    pub fn apply_neg_delta_lhs(
        &self,
        curr: &KeStencil,
        psi_base: &[f64],
        psi_curr: &[f64],
        rhs_stab: &mut [f64],
        rhs_res: &mut [f64],
    ) {
        let n = self.nlev;
        let m = self.m_lat;
        let total = n * m;
        debug_assert_eq!(curr.diag.len(), total);
        debug_assert_eq!(psi_base.len(), total);
        debug_assert_eq!(psi_curr.len(), total);

        for k in 0..n {
            let row = k * m;
            for i in 0..m {
                let idx = row + i;
                let d_diag = self.diag[idx] - curr.diag[idx];
                let mut s_stab = d_diag * psi_base[idx];
                let mut s_res = d_diag * (psi_curr[idx] - psi_base[idx]);

                if i + 1 < m {
                    let dn = self.north[idx] - curr.north[idx];
                    s_stab += dn * psi_base[idx + 1];
                    s_res += dn * (psi_curr[idx + 1] - psi_base[idx + 1]);
                }
                if i > 0 {
                    let ds = self.south[idx] - curr.south[idx];
                    s_stab += ds * psi_base[idx - 1];
                    s_res += ds * (psi_curr[idx - 1] - psi_base[idx - 1]);
                }
                if k + 1 < n {
                    let du = self.up[idx] - curr.up[idx];
                    s_stab += du * psi_base[idx + m];
                    s_res += du * (psi_curr[idx + m] - psi_base[idx + m]);
                }
                if k > 0 {
                    let dd = self.down[idx] - curr.down[idx];
                    s_stab += dd * psi_base[idx - m];
                    s_res += dd * (psi_curr[idx - m] - psi_base[idx - m]);
                }

                rhs_stab[idx] = s_stab;
                rhs_res[idx] = s_res;
            }
        }
    }
}

/// Reusable scratch buffers for `build_ke_stencil_into`.
#[derive(Debug, Clone)]
pub struct StencilWorkspace {
    theta: Vec<f64>,
    inv_rho_theta: Vec<f64>,
    m_dlat: Vec<f64>,
}

impl StencilWorkspace {
    pub fn new(nlev: usize, m_lat: usize) -> Self {
        let size = nlev * m_lat;
        Self {
            theta: vec![0.0; size],
            inv_rho_theta: vec![0.0; size],
            m_dlat: vec![0.0; size],
        }
    }
}

/// Compute `m_dlat` for every `(k, i)` in C-contiguous `(nlev, m_lat)` order.
fn compute_m_dlat(
    geom: &KeOperatorGeometry,
    temp: &[f64],
    ws: &mut StencilWorkspace,
) -> Result<(), KeError> {
    let n = geom.nlev;
    let m = geom.m_lat;
    let nlat = geom.nlat;
    let j_start = geom.j_start;

    if temp.len() != n * nlat {
        return Err(KeError::InvalidInput(
            "temp shape mismatch for operator".to_string(),
        ));
    }

    // Compute theta and 1 / (rho * theta)
    for k in 0..n {
        let pow_k = geom.p0_over_p_pow[k];
        let p_k = geom.p_vals[k];
        let t_row = &temp[k * nlat + j_start..k * nlat + j_start + m];
        let th_row = &mut ws.theta[k * m..(k + 1) * m];
        let irt_row = &mut ws.inv_rho_theta[k * m..(k + 1) * m];
        for i in 0..m {
            let t_val = t_row[i];
            let th = t_val * pow_k;
            let rho = p_k / (R_GAS * t_val);
            th_row[i] = th;
            irt_row[i] = 1.0 / (rho * th);
        }
    }

    let c_lat_factor = G / (2.0 * PI * RADIUS * RADIUS);
    // Top level k = 0
    {
        let inv_dp = geom.inv_dp_diff_theta[0];
        let th0 = &ws.theta[0..m];
        let th1 = &ws.theta[m..2 * m];
        let irt0 = &ws.inv_rho_theta[0..m];
        let md0 = &mut ws.m_dlat[0..m];
        for i in 0..m {
            let dtheta_dp = (th1[i] - th0[i]) * inv_dp;
            let s2 = -irt0[i] * dtheta_dp;
            md0[i] = s2 * c_lat_factor;
        }
    }
    // Interior levels k = 1..n-1
    for k in 1..n - 1 {
        let inv_dp = geom.inv_dp_diff_theta[k];
        let th_prev = &ws.theta[(k - 1) * m..k * m];
        let th_next = &ws.theta[(k + 1) * m..(k + 2) * m];
        let irt_k = &ws.inv_rho_theta[k * m..(k + 1) * m];
        let md_k = &mut ws.m_dlat[k * m..(k + 1) * m];
        for i in 0..m {
            let dtheta_dp = (th_next[i] - th_prev[i]) * inv_dp;
            let s2 = -irt_k[i] * dtheta_dp;
            md_k[i] = s2 * c_lat_factor;
        }
    }
    // Bottom level k = n - 1
    {
        let last = n - 1;
        let inv_dp = geom.inv_dp_diff_theta[last];
        let th_prev = &ws.theta[(last - 1) * m..last * m];
        let th_last = &ws.theta[last * m..(last + 1) * m];
        let irt_last = &ws.inv_rho_theta[last * m..(last + 1) * m];
        let md_last = &mut ws.m_dlat[last * m..(last + 1) * m];
        for i in 0..m {
            let dtheta_dp = (th_last[i] - th_prev[i]) * inv_dp;
            let s2 = -irt_last[i] * dtheta_dp;
            md_last[i] = s2 * c_lat_factor;
        }
    }

    Ok(())
}

/// Assemble the 5-point stencil `KeStencil` in-place using precomputed geometry and scratch space.
pub fn build_ke_stencil_into(
    geom: &KeOperatorGeometry,
    temp: &[f64],
    ws: &mut StencilWorkspace,
    stencil: &mut KeStencil,
) -> Result<(), KeError> {
    compute_m_dlat(geom, temp, ws)?;

    let n = geom.nlev;
    let m = geom.m_lat;

    for k in 0..n {
        let inv_dp2 = geom.inv_dp2[k];
        let (inv_dp_up, inv_dp_down, p_diag_sum) = if k == 0 {
            let u = geom.inv_dp1[0];
            (u, 0.0, 2.0 * u)
        } else if k == n - 1 {
            let d = geom.inv_dp1[n - 2];
            (0.0, d, 2.0 * d)
        } else {
            let u = geom.inv_dp1[k];
            let d = geom.inv_dp1[k - 1];
            (u, d, u + d)
        };

        let row_off = k * m;
        let md_row = &ws.m_dlat[row_off..row_off + m];
        let diag_row = &mut stencil.diag[row_off..row_off + m];
        let north_row = &mut stencil.north[row_off..row_off + m];
        let south_row = &mut stencil.south[row_off..row_off + m];
        let up_row = &mut stencil.up[row_off..row_off + m];
        let down_row = &mut stencil.down[row_off..row_off + m];

        // i = 0
        {
            let m_dp = geom.m_dp[0];
            let m_dlat = md_row[0];
            let inv_dlat2 = geom.inv_dlat2[0];
            let inv_dlat1_0 = geom.inv_dlat1[0];
            diag_row[0] = -m_dp * inv_dp2 * p_diag_sum - m_dlat * (2.0 * inv_dlat1_0) * inv_dlat2;
            north_row[0] = m_dlat * inv_dlat1_0 * inv_dlat2;
            south_row[0] = 0.0;
            up_row[0] = m_dp * inv_dp2 * inv_dp_up;
            down_row[0] = m_dp * inv_dp2 * inv_dp_down;
        }

        // Interior i = 1..m-1
        for i in 1..m - 1 {
            let m_dp = geom.m_dp[i];
            let m_dlat = md_row[i];
            let inv_dlat2 = geom.inv_dlat2[i];
            let inv_ip = geom.inv_dlat1[i];
            let inv_im = geom.inv_dlat1[i - 1];
            diag_row[i] = -m_dp * inv_dp2 * p_diag_sum - m_dlat * (inv_ip + inv_im) * inv_dlat2;
            north_row[i] = m_dlat * inv_ip * inv_dlat2;
            south_row[i] = m_dlat * inv_im * inv_dlat2;
            up_row[i] = m_dp * inv_dp2 * inv_dp_up;
            down_row[i] = m_dp * inv_dp2 * inv_dp_down;
        }

        // i = m - 1
        {
            let last = m - 1;
            let m_dp = geom.m_dp[last];
            let m_dlat = md_row[last];
            let inv_dlat2 = geom.inv_dlat2[last];
            let inv_im = geom.inv_dlat1[last - 1];
            diag_row[last] = -m_dp * inv_dp2 * p_diag_sum - m_dlat * (2.0 * inv_im) * inv_dlat2;
            north_row[last] = 0.0;
            south_row[last] = m_dlat * inv_im * inv_dlat2;
            up_row[last] = m_dp * inv_dp2 * inv_dp_up;
            down_row[last] = m_dp * inv_dp2 * inv_dp_down;
        }
    }

    Ok(())
}

/// Convenience wrapper to build a `KeStencil` for `(temp, p, phi, keep_poles)`.
pub fn build_ke_stencil(
    temp: &[f64],
    p: &[f64],
    phi: &[f64],
    keep_poles: i32,
) -> Result<(KeOperatorGeometry, KeStencil), KeError> {
    let geom = KeOperatorGeometry::new(p, phi, keep_poles)?;
    let mut ws = StencilWorkspace::new(geom.nlev, geom.m_lat);
    let mut stencil = KeStencil::zeros(geom.nlev, geom.m_lat);
    build_ke_stencil_into(&geom, temp, &mut ws, &mut stencil)?;
    Ok((geom, stencil))
}

/// Build the sparse Kuo-Eliassen operator in 0-based COO format, matching `KuoEliassen_Operator.f90`.
pub fn build_ke_operator_coo(
    temp: &[f64],
    p: &[f64],
    phi: &[f64],
    nlev: usize,
    nlat: usize,
    keep_poles: i32,
    max_nnz: usize,
    row_idx: &mut [i32],
    col_idx: &mut [i32],
    values: &mut [f64],
) -> Result<usize, KeError> {
    if p.len() != nlev || phi.len() != nlat || temp.len() != nlev * nlat {
        return Err(KeError::InvalidInput(
            "build_ke_operator_coo input shape mismatch".to_string(),
        ));
    }
    if row_idx.len() < max_nnz || col_idx.len() < max_nnz || values.len() < max_nnz {
        return Err(KeError::InvalidInput(
            "output COO buffers smaller than max_nnz".to_string(),
        ));
    }

    let (geom, stencil) = build_ke_stencil(temp, p, phi, keep_poles)?;
    let exact = geom.exact_nnz();
    if max_nnz < exact {
        return Err(KeError::InvalidInput(format!(
            "max_nnz ({max_nnz}) is smaller than required nnz ({exact})"
        )));
    }

    let n = geom.nlev;
    let m = geom.m_lat;
    let mut nnz = 0usize;

    let mut push = |r: usize, c: usize, v: f64| {
        row_idx[nnz] = r as i32;
        col_idx[nnz] = c as i32;
        values[nnz] = v;
        nnz += 1;
    };

    // Emit in identical loop order (i outer, k inner) as KuoEliassen_Operator.f90
    for i in 0..m {
        for k in 0..n {
            let center = k * m + i;
            push(center, center, stencil.diag[center]);
            if k + 1 < n {
                push(center, (k + 1) * m + i, stencil.up[center]);
            }
            if k > 0 {
                push(center, (k - 1) * m + i, stencil.down[center]);
            }
            if i + 1 < m {
                push(center, k * m + (i + 1), stencil.north[center]);
            }
            if i > 0 {
                push(center, k * m + (i - 1), stencil.south[center]);
            }
        }
    }

    Ok(nnz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_ke_operator_coo_count_and_consistency() {
        let nlev = 5;
        let nlat = 6;
        let p = [10000.0, 30000.0, 50000.0, 70000.0, 100000.0];
        let phi: Vec<f64> = [-60.0, -30.0, -10.0, 10.0, 30.0, 60.0]
            .iter()
            .map(|&d: &f64| d.to_radians())
            .collect();
        let mut temp = vec![0.0; nlev * nlat];
        for k in 0..nlev {
            for i in 0..nlat {
                temp[k * nlat + i] = 220.0 + (k as f64) * 15.0 + (i as f64) * 2.0;
            }
        }

        let max_nnz = nlev * nlat * 5;
        let mut row = vec![0i32; max_nnz];
        let mut col = vec![0i32; max_nnz];
        let mut val = vec![0.0f64; max_nnz];

        let nnz = build_ke_operator_coo(
            &temp, &p, &phi, nlev, nlat, 1, max_nnz, &mut row, &mut col, &mut val,
        )
        .unwrap();

        let expected_nnz = 5 * nlev * nlat - 2 * (nlev + nlat);
        assert_eq!(nnz, expected_nnz);

        // Verify COO matvec == stencil matvec
        let (_, stencil) = build_ke_stencil(&temp, &p, &phi, 1).unwrap();
        let x: Vec<f64> = (0..(nlev * nlat))
            .map(|idx| (idx as f64 + 1.0) * 0.3)
            .collect();
        let mut y_stencil = vec![0.0; nlev * nlat];
        stencil.mul_vec(&x, &mut y_stencil);

        let mut y_coo = vec![0.0; nlev * nlat];
        for t in 0..nnz {
            y_coo[row[t] as usize] += val[t] * x[col[t] as usize];
        }
        for idx in 0..nlev * nlat {
            assert!((y_stencil[idx] - y_coo[idx]).abs() < 1e-20);
        }
    }
}
