//! Pure-Rust LAPACK-style `DGBTRF`/`DGBTRS` banded LU solver with partial pivoting.
//!
//! Automatically selects the shorter grid dimension (`min(nlev, m_lat)`) as the fast
//! axis so the matrix bandwidth is `kl = ku = min(nlev, m_lat)`.

use crate::operator::KeStencil;
use crate::KeError;

/// Maximum supported fast-axis dimension for banded LU (`fast > 160` falls back to SciPy `splu`).
pub const MAX_BANDED_FAST: usize = 160;

/// Factorized banded LU decomposition of a Kuo-Eliassen 5-point operator.
#[derive(Debug, Clone)]
pub struct BandedLu {
    nlev: usize,
    m_lat: usize,
    n: usize,
    kl: usize,
    ku: usize,
    ldab: usize,
    transposed: bool,
    ab: Vec<f64>,
    ipiv: Vec<u32>,
}

impl BandedLu {
    /// Allocate an unfactorized [`BandedLu`] workspace sized for `(nlev, m_lat)`.
    pub fn new_workspace(nlev: usize, m_lat: usize) -> Result<Self, KeError> {
        let n = nlev * m_lat;
        if n == 0 || nlev < 2 || m_lat < 2 {
            return Err(KeError::InvalidInput(
                "banded LU requires nlev >= 2 and m_lat >= 2".to_string(),
            ));
        }

        let fast = nlev.min(m_lat);
        if fast > MAX_BANDED_FAST {
            return Err(KeError::SizeLimit);
        }

        let transposed = nlev < m_lat;
        let kl = fast;
        let ku = fast;
        let ldab = 2 * kl + ku + 1;

        Ok(Self {
            nlev,
            m_lat,
            n,
            kl,
            ku,
            ldab,
            transposed,
            ab: vec![0.0; ldab * n],
            ipiv: vec![0u32; n],
        })
    }

    /// Assemble and factorize `stencil` into banded LU form (`DGBTRF`).
    ///
    /// Returns `Err(KeError::SizeLimit)` if `min(nlev, m_lat) > MAX_BANDED_FAST` or
    /// `Err(KeError::ZeroPivot)` if a zero or non-finite pivot is encountered.
    pub fn factorize(stencil: &KeStencil) -> Result<Self, KeError> {
        let mut ws = Self::new_workspace(stencil.nlev, stencil.m_lat)?;
        ws.factorize_into(stencil)?;
        Ok(ws)
    }

    /// Re-assemble and factorize `stencil` in-place reusing `self`'s band buffer.
    pub fn factorize_into(&mut self, stencil: &KeStencil) -> Result<(), KeError> {
        if stencil.nlev != self.nlev || stencil.m_lat != self.m_lat {
            return Err(KeError::InvalidInput(
                "BandedLu workspace dimension mismatch".to_string(),
            ));
        }

        let nlev = self.nlev;
        let m_lat = self.m_lat;
        let n = self.n;
        let kl = self.kl;
        let ku = self.ku;
        let ldab = self.ldab;
        let diag_row = kl + ku;
        let transposed = self.transposed;

        self.ab.fill(0.0);
        let ab = &mut self.ab;
        let ipiv = &mut self.ipiv;

        let (step_k, step_i) = if transposed {
            (1usize, nlev)
        } else {
            (m_lat, 1usize)
        };

        for k in 0..nlev {
            for i in 0..m_lat {
                let src = k * m_lat + i;
                let row = if transposed { i * nlev + k } else { src };

                ab[row * ldab + diag_row] = stencil.diag[src];

                if i + 1 < m_lat {
                    let col = row + step_i;
                    ab[col * ldab + diag_row - step_i] = stencil.north[src];
                }
                if i > 0 {
                    let col = row - step_i;
                    ab[col * ldab + diag_row + step_i] = stencil.south[src];
                }
                if k + 1 < nlev {
                    let col = row + step_k;
                    ab[col * ldab + diag_row - step_k] = stencil.up[src];
                }
                if k > 0 {
                    let col = row - step_k;
                    ab[col * ldab + diag_row + step_k] = stencil.down[src];
                }
            }
        }

        let mut ju = 0usize;

        // Unblocked LAPACK DGBTF2 with partial pivoting and contiguous saxpy elimination
        for j in 0..n {
            let km = kl.min(n - 1 - j);

            let col_j_off = j * ldab;
            let mut p_rel = 0usize;
            let mut max_abs = ab[col_j_off + diag_row].abs();
            for r in 1..=km {
                let v = ab[col_j_off + diag_row + r].abs();
                if v > max_abs {
                    max_abs = v;
                    p_rel = r;
                }
            }

            let jp = j + p_rel;
            ipiv[j] = jp as u32;
            let piv = ab[col_j_off + diag_row + p_rel];
            if piv == 0.0 || !piv.is_finite() {
                return Err(KeError::ZeroPivot);
            }

            ju = ju.max((jp + ku).min(n - 1));

            if p_rel != 0 {
                for col in j..=ju {
                    let base = col * ldab + diag_row;
                    let idx_j = base - (col - j);
                    let idx_jp = (base + jp) - col;
                    ab.swap(idx_j, idx_jp);
                }
            }

            if km > 0 {
                let inv_piv = 1.0 / ab[col_j_off + diag_row];
                let mult_start = col_j_off + diag_row + 1;
                for r in 0..km {
                    ab[mult_start + r] *= inv_piv;
                }

                if ju > j {
                    let (left, right) = ab.split_at_mut((j + 1) * ldab);
                    let l_col = &left[mult_start..mult_start + km];
                    for col in (j + 1)..=ju {
                        let rel_col = col - (j + 1);
                        let u_row = diag_row - (col - j);
                        let col_slice = &mut right[rel_col * ldab..rel_col * ldab + ldab];
                        let u_jk = col_slice[u_row];
                        if u_jk != 0.0 {
                            let target = &mut col_slice[u_row + 1..u_row + 1 + km];
                            for r in 0..km {
                                target[r] -= u_jk * l_col[r];
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// System dimension `nlev * m_lat`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Solve `A * X = B` in-place where `x` is stored in row-major `[n][nrhs]` layout.
    pub fn solve_interleaved(&self, x: &mut [f64], nrhs: usize) -> Result<(), KeError> {
        if nrhs == 0 {
            return Ok(());
        }
        if x.len() != self.n * nrhs {
            return Err(KeError::InvalidInput(
                "BandedLu solve buffer size mismatch".to_string(),
            ));
        }

        let n = self.n;
        let kl = self.kl;
        let ku = self.ku;
        let ldab = self.ldab;
        let diag_row = kl + ku;

        // Forward substitution: solve L * y = P * b
        for j in 0..n {
            let jp = self.ipiv[j] as usize;
            if jp != j {
                let (top, bot) = x.split_at_mut(jp * nrhs);
                let row_j = &mut top[j * nrhs..(j + 1) * nrhs];
                let row_jp = &mut bot[0..nrhs];
                row_j.swap_with_slice(row_jp);
            }

            let lm = kl.min(n - 1 - j);
            if lm > 0 {
                let (top, bot) = x.split_at_mut((j + 1) * nrhs);
                let x_j = &top[j * nrhs..(j + 1) * nrhs];
                let l_col = &self.ab[j * ldab + diag_row + 1..j * ldab + diag_row + 1 + lm];
                for r in 0..lm {
                    let mult = l_col[r];
                    if mult != 0.0 {
                        let dst = &mut bot[r * nrhs..(r + 1) * nrhs];
                        for c in 0..nrhs {
                            dst[c] -= mult * x_j[c];
                        }
                    }
                }
            }
        }

        // Back substitution: solve U * x = y
        for j in (0..n).rev() {
            let inv_d = 1.0 / self.ab[j * ldab + diag_row];
            let (top, bot) = x.split_at_mut(j * nrhs);
            let x_j = &mut bot[0..nrhs];
            for c in 0..nrhs {
                x_j[c] *= inv_d;
            }

            let lm = (kl + ku).min(j);
            if lm > 0 {
                let u_base = j * ldab + diag_row;
                for r in 1..=lm {
                    let u_val = self.ab[u_base - r];
                    if u_val != 0.0 {
                        let dst = &mut top[(j - r) * nrhs..(j - r + 1) * nrhs];
                        for c in 0..nrhs {
                            dst[c] -= u_val * x_j[c];
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Pack `(nlev, m_lat)` RHS slices into `[n][nrhs]` solver buffer (handling axis transposition).
    pub fn pack_rhs(&self, rhs_slices: &[&[f64]], buf: &mut [f64]) {
        let nrhs = rhs_slices.len();
        debug_assert_eq!(buf.len(), self.n * nrhs);

        if self.transposed {
            for i in 0..self.m_lat {
                for k in 0..self.nlev {
                    let src = k * self.m_lat + i;
                    let dst = (i * self.nlev + k) * nrhs;
                    for c in 0..nrhs {
                        buf[dst + c] = rhs_slices[c][src];
                    }
                }
            }
        } else {
            for idx in 0..self.n {
                let dst = idx * nrhs;
                for c in 0..nrhs {
                    buf[dst + c] = rhs_slices[c][idx];
                }
            }
        }
    }

    /// Unpack `[n][nrhs]` solution buffer back into `(nlev, m_lat)` output slices.
    pub fn unpack_solutions(&self, buf: &[f64], sol_slices: &mut [&mut [f64]]) {
        let nrhs = sol_slices.len();
        debug_assert_eq!(buf.len(), self.n * nrhs);

        if self.transposed {
            for i in 0..self.m_lat {
                for k in 0..self.nlev {
                    let dst = k * self.m_lat + i;
                    let src = (i * self.nlev + k) * nrhs;
                    for c in 0..nrhs {
                        sol_slices[c][dst] = buf[src + c];
                    }
                }
            }
        } else {
            for idx in 0..self.n {
                let src = idx * nrhs;
                for c in 0..nrhs {
                    sol_slices[c][idx] = buf[src + c];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::build_ke_stencil;

    fn verify_ax_equals_b(nlev: usize, nlat: usize, nrhs: usize) {
        let p: Vec<f64> = (0..nlev)
            .map(|k| 10000.0 + (k as f64) * (90000.0 / (nlev - 1) as f64))
            .collect();
        let phi: Vec<f64> = (0..nlat)
            .map(|i| (-75.0 + (i as f64) * (150.0 / (nlat - 1) as f64)).to_radians())
            .collect();

        let mut temp = vec![0.0; nlev * nlat];
        for k in 0..nlev {
            for i in 0..nlat {
                temp[k * nlat + i] =
                    215.0 + 70.0 * (k as f64 / (nlev - 1) as f64) + 15.0 * phi[i].cos();
            }
        }

        let (_, stencil) = build_ke_stencil(&temp, &p, &phi, 1).unwrap();
        let lu = BandedLu::factorize(&stencil).unwrap();

        let n = nlev * nlat;
        let rhs_vecs: Vec<Vec<f64>> = (0..nrhs)
            .map(|c| {
                (0..n)
                    .map(|idx| ((idx * (c + 3) + 7) as f64 * 0.13).sin() * 1e-3)
                    .collect()
            })
            .collect();
        let rhs_refs: Vec<&[f64]> = rhs_vecs.iter().map(|v| v.as_slice()).collect();

        let mut work = vec![0.0; n * nrhs];
        lu.pack_rhs(&rhs_refs, &mut work);
        lu.solve_interleaved(&mut work, nrhs).unwrap();

        let mut sol_vecs = vec![vec![0.0; n]; nrhs];
        let mut sol_refs: Vec<&mut [f64]> = sol_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
        lu.unpack_solutions(&work, &mut sol_refs);

        let mut ax = vec![0.0; n];
        for c in 0..nrhs {
            stencil.mul_vec(&sol_vecs[c], &mut ax);
            let mut err_sq = 0.0;
            let mut b_sq = 0.0;
            for idx in 0..n {
                let d = ax[idx] - rhs_vecs[c][idx];
                err_sq += d * d;
                b_sq += rhs_vecs[c][idx] * rhs_vecs[c][idx];
            }
            let rel_err = err_sq.sqrt() / b_sq.sqrt();
            assert!(
                rel_err < 1e-12,
                "nlev={nlev}, nlat={nlat}, rhs={c}, rel_err={rel_err:e}"
            );
        }
    }

    #[test]
    fn test_banded_lu_nlev_lt_nlat() {
        verify_ax_equals_b(17, 73, 1);
        verify_ax_equals_b(17, 73, 4);
        verify_ax_equals_b(17, 73, 5);
    }

    #[test]
    fn test_banded_lu_nlev_gt_nlat() {
        verify_ax_equals_b(25, 9, 1);
        verify_ax_equals_b(25, 9, 4);
        verify_ax_equals_b(25, 9, 5);
    }

    #[test]
    fn test_banded_lu_square() {
        verify_ax_equals_b(12, 12, 2);
    }

    #[test]
    fn test_banded_lu_size_limit() {
        let stencil = KeStencil::zeros(161, 161);
        assert_eq!(
            BandedLu::factorize(&stencil).unwrap_err(),
            KeError::SizeLimit
        );
    }
}
