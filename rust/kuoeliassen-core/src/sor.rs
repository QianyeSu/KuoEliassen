//! Successive Over-Relaxation (SOR) solvers:
//! 1. General `sor_solve_coo` (4-slot pre-scaled ELLPACK when degree <= 4, CSR fallback).
//! 2. Structured 5-point `SorKeSystem` / `sor_solve_ke` with pre-scaled zero-index stencil
//!    supporting both Lexicographic and unit-stride Split Red-Black sweeps.

use rayon::prelude::*;

use crate::operator::{build_ke_stencil, KeStencil};
use crate::KeError;

const CHECK_INTERVAL: usize = 50;
const DIAG_EPS: f64 = 1.0e-200;

/// Ordering strategy for the structured 5-point `SorKeSystem` solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SorOrdering {
    Lexicographic,
    RedBlack,
}

/// Output summary from `sor_solve_coo` and `sor_solve_ke`.
#[derive(Debug, Clone)]
pub struct SorOutput {
    pub solutions: Vec<f64>,
    pub iterations: Vec<i32>,
    pub residuals: Vec<f64>,
    pub status: Vec<i32>,
}

/// Internal matrix representation for `sor_solve_coo`.
enum CooMatrixForm {
    Ellpack4 {
        n: usize,
        cols: Vec<[u32; 4]>,
        vals: Vec<[f64; 4]>,
        w_inv_diag: Vec<f64>,
        scale_back: Vec<f64>,
    },
    Csr {
        n: usize,
        row_ptr: Vec<usize>,
        col_ind: Vec<usize>,
        vals: Vec<f64>,
        w_inv_diag: Vec<f64>,
    },
}

#[inline]
fn clamp_omega(omega: f64) -> f64 {
    if omega <= 0.0 || omega >= 2.0 || !omega.is_finite() {
        1.5
    } else {
        omega
    }
}

#[inline]
fn clamp_diag(d: f64) -> f64 {
    if d.abs() < DIAG_EPS {
        DIAG_EPS.copysign(d + DIAG_EPS)
    } else {
        d
    }
}

impl CooMatrixForm {
    fn from_coo(
        row_coo: &[i32],
        col_coo: &[i32],
        val_coo: &[f64],
        n: usize,
        nnz: usize,
        omega: f64,
    ) -> Self {
        let mut diag = vec![0.0; n];
        let mut off_counts = vec![0usize; n];

        for idx in 0..nnz {
            let r = row_coo[idx];
            let c = col_coo[idx];
            if r >= 0 && (r as usize) < n && c >= 0 && (c as usize) < n {
                let ru = r as usize;
                let cu = c as usize;
                if ru == cu {
                    diag[ru] += val_coo[idx];
                } else {
                    off_counts[ru] += 1;
                }
            }
        }

        let max_off = off_counts.iter().copied().max().unwrap_or(0);
        let mut w_inv_diag = Vec::with_capacity(n);
        let mut scale_back = Vec::with_capacity(n);
        for &d_raw in &diag {
            let d = clamp_diag(d_raw);
            w_inv_diag.push(omega / d);
            scale_back.push(d / omega);
        }

        if max_off <= 4 {
            let mut cols = vec![[0u32; 4]; n];
            let mut vals = vec![[0.0f64; 4]; n];
            let mut filled = vec![0usize; n];

            for idx in 0..nnz {
                let r = row_coo[idx];
                let c = col_coo[idx];
                if r >= 0 && (r as usize) < n && c >= 0 && (c as usize) < n {
                    let ru = r as usize;
                    let cu = c as usize;
                    if ru != cu {
                        let slot = filled[ru];
                        cols[ru][slot] = cu as u32;
                        vals[ru][slot] = val_coo[idx] * w_inv_diag[ru];
                        filled[ru] = slot + 1;
                    }
                }
            }

            Self::Ellpack4 {
                n,
                cols,
                vals,
                w_inv_diag,
                scale_back,
            }
        } else {
            let mut counts = vec![0usize; n];
            for idx in 0..nnz {
                let r = row_coo[idx];
                let c = col_coo[idx];
                if r >= 0 && (r as usize) < n && c >= 0 && (c as usize) < n {
                    counts[r as usize] += 1;
                }
            }
            let mut row_ptr = Vec::with_capacity(n + 1);
            row_ptr.push(0);
            for &cnt in &counts {
                row_ptr.push(row_ptr.last().unwrap() + cnt);
            }
            let total = *row_ptr.last().unwrap();
            let mut col_ind = vec![0usize; total];
            let mut vals = vec![0.0f64; total];
            let mut cursors = row_ptr[..n].to_vec();

            for idx in 0..nnz {
                let r = row_coo[idx];
                let c = col_coo[idx];
                if r >= 0 && (r as usize) < n && c >= 0 && (c as usize) < n {
                    let ru = r as usize;
                    let pos = cursors[ru];
                    col_ind[pos] = c as usize;
                    vals[pos] = val_coo[idx];
                    cursors[ru] = pos + 1;
                }
            }

            Self::Csr {
                n,
                row_ptr,
                col_ind,
                vals,
                w_inv_diag,
            }
        }
    }

    fn solve_single(
        &self,
        rhs_in: &[f64],
        omega: f64,
        tol: f64,
        max_iter: usize,
        sol_out: &mut [f64],
    ) -> (i32, f64, i32) {
        match self {
            Self::Ellpack4 {
                n,
                cols,
                vals,
                w_inv_diag,
                scale_back,
            } => solve_ellpack4(
                *n, cols, vals, w_inv_diag, scale_back, rhs_in, omega, tol, max_iter, sol_out,
            ),
            Self::Csr {
                n,
                row_ptr,
                col_ind,
                vals,
                w_inv_diag,
            } => solve_csr(
                *n, row_ptr, col_ind, vals, w_inv_diag, rhs_in, tol, max_iter, sol_out,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_ellpack4(
    n: usize,
    cols: &[[u32; 4]],
    vals: &[[f64; 4]],
    w_inv_diag: &[f64],
    scale_back: &[f64],
    rhs_in: &[f64],
    omega: f64,
    tol: f64,
    max_iter: usize,
    x: &mut [f64],
) -> (i32, f64, i32) {
    if n == 0 {
        return (0, 0.0, 0);
    }

    let mut b_scaled = vec![0.0; n];
    let mut bnorm_sq = 0.0;
    let mut has_nonzero = false;

    for i in 0..n {
        let mut v = rhs_in[i];
        if v.is_nan() {
            v = 0.0;
        } else if v.abs() > 1.0e-200 {
            has_nonzero = true;
            bnorm_sq += v * v;
        }
        b_scaled[i] = w_inv_diag[i] * v;
    }

    x.fill(0.0);
    if !has_nonzero {
        return (0, 0.0, 0);
    }

    let mut bnorm = bnorm_sq.sqrt();
    if bnorm < 1.0e-200 {
        bnorm = 1.0;
    }

    let one_minus_omega = 1.0 - omega;
    let mut last_res = 0.0;

    for it in 1..=max_iter {
        for i in 0..n {
            let c = cols[i];
            let v = vals[i];
            let sum = v[0] * x[c[0] as usize]
                + v[1] * x[c[1] as usize]
                + v[2] * x[c[2] as usize]
                + v[3] * x[c[3] as usize];
            x[i] = one_minus_omega * x[i] + b_scaled[i] - sum;
        }

        if it % CHECK_INTERVAL == 0 || it == max_iter {
            let mut rnorm_sq = 0.0;
            for i in 0..n {
                let c = cols[i];
                let v = vals[i];
                let sum = v[0] * x[c[0] as usize]
                    + v[1] * x[c[1] as usize]
                    + v[2] * x[c[2] as usize]
                    + v[3] * x[c[3] as usize];
                let r_i = (b_scaled[i] - omega * x[i] - sum) * scale_back[i];
                rnorm_sq += r_i * r_i;
            }
            last_res = rnorm_sq.sqrt() / bnorm;
            if last_res <= tol {
                return (it as i32, last_res, 0);
            }
        }
    }

    (max_iter as i32, last_res, 1)
}

#[allow(clippy::too_many_arguments)]
fn solve_csr(
    n: usize,
    row_ptr: &[usize],
    col_ind: &[usize],
    vals: &[f64],
    w_inv_diag: &[f64],
    rhs_in: &[f64],
    tol: f64,
    max_iter: usize,
    x: &mut [f64],
) -> (i32, f64, i32) {
    if n == 0 {
        return (0, 0.0, 0);
    }

    let mut b = vec![0.0; n];
    let mut bnorm_sq = 0.0;
    let mut has_nonzero = false;
    for i in 0..n {
        let mut v = rhs_in[i];
        if v.is_nan() {
            v = 0.0;
        } else if v.abs() > 1.0e-200 {
            has_nonzero = true;
            bnorm_sq += v * v;
        }
        b[i] = v;
    }

    x.fill(0.0);
    if !has_nonzero {
        return (0, 0.0, 0);
    }

    let mut bnorm = bnorm_sq.sqrt();
    if bnorm < 1.0e-200 {
        bnorm = 1.0;
    }

    let mut last_res = 0.0;
    for it in 1..=max_iter {
        for row in 0..n {
            let mut sigma = 0.0;
            for idx in row_ptr[row]..row_ptr[row + 1] {
                sigma += vals[idx] * x[col_ind[idx]];
            }
            x[row] += w_inv_diag[row] * (b[row] - sigma);
        }

        if it % CHECK_INTERVAL == 0 || it == max_iter {
            let mut rnorm_sq = 0.0;
            for row in 0..n {
                let mut sigma = 0.0;
                for idx in row_ptr[row]..row_ptr[row + 1] {
                    sigma += vals[idx] * x[col_ind[idx]];
                }
                let r = b[row] - sigma;
                rnorm_sq += r * r;
            }
            last_res = rnorm_sq.sqrt() / bnorm;
            if last_res <= tol {
                return (it as i32, last_res, 0);
            }
        }
    }

    (max_iter as i32, last_res, 1)
}

/// Solve `nrhs` linear systems `A * X = B` for a general 0-based COO matrix.
/// `rhs_col_major` has length `n * nrhs` where column `c` occupies `[c*n .. (c+1)*n]`.
#[allow(clippy::too_many_arguments)]
pub fn sor_solve_coo(
    row_coo: &[i32],
    col_coo: &[i32],
    val_coo: &[f64],
    rhs_col_major: &[f64],
    n: usize,
    nnz: usize,
    nrhs: usize,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> Result<SorOutput, KeError> {
    if row_coo.len() < nnz
        || col_coo.len() < nnz
        || val_coo.len() < nnz
        || rhs_col_major.len() != n * nrhs
    {
        return Err(KeError::InvalidInput(
            "sor_solve_coo input shape mismatch".to_string(),
        ));
    }

    if nrhs == 0 {
        return Ok(SorOutput {
            solutions: Vec::new(),
            iterations: Vec::new(),
            residuals: Vec::new(),
            status: Vec::new(),
        });
    }

    let omega_local = clamp_omega(omega);
    let tol_local = tol.max(1.0e-14);
    let max_iter_u = max_iter.max(1) as usize;

    let mat = CooMatrixForm::from_coo(row_coo, col_coo, val_coo, n, nnz, omega_local);

    let mut solutions = vec![0.0; n * nrhs];
    let mut iterations = vec![0i32; nrhs];
    let mut residuals = vec![0.0f64; nrhs];
    let mut status = vec![1i32; nrhs];

    if nrhs > 1 && n > 0 {
        solutions
            .par_chunks_exact_mut(n)
            .zip(rhs_col_major.par_chunks_exact(n))
            .zip(iterations.par_iter_mut())
            .zip(residuals.par_iter_mut())
            .zip(status.par_iter_mut())
            .for_each(|((((sol, rhs), it_out), res_out), st_out)| {
                let (it, res, st) = mat.solve_single(rhs, omega_local, tol_local, max_iter_u, sol);
                *it_out = it;
                *res_out = res;
                *st_out = st;
            });
    } else {
        for c in 0..nrhs {
            let rhs = &rhs_col_major[c * n..(c + 1) * n];
            let sol = &mut solutions[c * n..(c + 1) * n];
            let (it, res, st) = mat.solve_single(rhs, omega_local, tol_local, max_iter_u, sol);
            iterations[c] = it;
            residuals[c] = res;
            status[c] = st;
        }
    }

    Ok(SorOutput {
        solutions,
        iterations,
        residuals,
        status,
    })
}

/// Pre-scaled zero-index 5-point stencil system for fast structured SOR on `(nlev, m_lat)`.
#[derive(Debug, Clone)]
pub struct SorKeSystem {
    pub nlev: usize,
    pub m_lat: usize,
    pub omega: f64,
    c_up: Vec<f64>,
    c_down: Vec<f64>,
    c_north: Vec<f64>,
    c_south: Vec<f64>,
    w_inv_diag: Vec<f64>,
    scale_back: Vec<f64>,
    // Split Red-Black pre-scaled coefficients (active when RedBlack is invoked)
    row_stride: usize,
    red_len: Vec<usize>,
    black_len: Vec<usize>,
    rb_c_up: Vec<f64>,
    rb_c_down: Vec<f64>,
    rb_c_north: Vec<f64>,
    rb_c_south: Vec<f64>,
    rb_w_inv_diag: Vec<f64>,
    rb_scale_back: Vec<f64>,
}

impl SorKeSystem {
    /// Construct a pre-scaled structured 5-point SOR operator from a `KeStencil`.
    pub fn from_stencil(stencil: &KeStencil, omega: f64) -> Self {
        let n = stencil.nlev;
        let m = stencil.m_lat;
        let total = n * m;
        let omega_local = clamp_omega(omega);

        let mut c_up = Vec::with_capacity(total);
        let mut c_down = Vec::with_capacity(total);
        let mut c_north = Vec::with_capacity(total);
        let mut c_south = Vec::with_capacity(total);
        let mut w_inv_diag = Vec::with_capacity(total);
        let mut scale_back = Vec::with_capacity(total);

        for idx in 0..total {
            let d = clamp_diag(stencil.diag[idx]);
            let wi = omega_local / d;
            w_inv_diag.push(wi);
            scale_back.push(d / omega_local);
            c_up.push(wi * stencil.up[idx]);
            c_down.push(wi * stencil.down[idx]);
            c_north.push(wi * stencil.north[idx]);
            c_south.push(wi * stencil.south[idx]);
        }

        // Split parity layout for zero-gather unit-stride Red-Black sweeps:
        // Each color has (N + 2) rows of stride `row_stride`, with 1-col padding on left/right.
        let half_m = m.div_ceil(2);
        let row_stride = half_m + 2;
        let color_buf_len = (n + 2) * row_stride;
        let total_rb = 2 * color_buf_len;

        let mut rb_c_up = vec![0.0; total_rb];
        let mut rb_c_down = vec![0.0; total_rb];
        let mut rb_c_north = vec![0.0; total_rb];
        let mut rb_c_south = vec![0.0; total_rb];
        let mut rb_w_inv_diag = vec![0.0; total_rb];
        let mut rb_scale_back = vec![0.0; total_rb];
        let mut red_len = vec![0usize; n];
        let mut black_len = vec![0usize; n];

        for k in 0..n {
            let even_k = (k & 1) == 0;
            red_len[k] = if even_k { m.div_ceil(2) } else { m / 2 };
            black_len[k] = m - red_len[k];
            for i in 0..m {
                let src = k * m + i;
                let color = (k + i) & 1; // 0 = red, 1 = black
                let slot = (i >> 1) + 1;
                let dst = color * color_buf_len + (k + 1) * row_stride + slot;
                rb_c_up[dst] = c_up[src];
                rb_c_down[dst] = c_down[src];
                rb_c_north[dst] = c_north[src];
                rb_c_south[dst] = c_south[src];
                rb_w_inv_diag[dst] = w_inv_diag[src];
                rb_scale_back[dst] = scale_back[src];
            }
        }

        Self {
            nlev: n,
            m_lat: m,
            omega: omega_local,
            c_up,
            c_down,
            c_north,
            c_south,
            w_inv_diag,
            scale_back,
            row_stride,
            red_len,
            black_len,
            rb_c_up,
            rb_c_down,
            rb_c_north,
            rb_c_south,
            rb_w_inv_diag,
            rb_scale_back,
        }
    }

    /// Solve a single `(nlev, m_lat)` RHS vector using the default ordering (Red-Black).
    pub fn solve_single(
        &self,
        rhs: &[f64],
        tol: f64,
        max_iter: i32,
        sol: &mut [f64],
    ) -> (i32, f64, i32) {
        self.solve_single_with_ordering(rhs, tol, max_iter, SorOrdering::RedBlack, sol)
    }

    /// Solve a single `(nlev, m_lat)` RHS vector with the chosen sweep ordering.
    pub fn solve_single_with_ordering(
        &self,
        rhs: &[f64],
        tol: f64,
        max_iter: i32,
        ordering: SorOrdering,
        sol: &mut [f64],
    ) -> (i32, f64, i32) {
        match ordering {
            SorOrdering::Lexicographic => self.solve_lexicographic(rhs, tol, max_iter, sol),
            SorOrdering::RedBlack => self.solve_red_black(rhs, tol, max_iter, sol),
        }
    }

    fn solve_lexicographic(
        &self,
        rhs: &[f64],
        tol: f64,
        max_iter: i32,
        sol: &mut [f64],
    ) -> (i32, f64, i32) {
        let n = self.nlev;
        let m = self.m_lat;
        let total = n * m;
        let tol_local = tol.max(1.0e-14);
        let max_iter_u = max_iter.max(1) as usize;

        let mut b_scaled = vec![0.0; total];
        let mut bnorm_sq = 0.0;
        let mut has_nonzero = false;

        for idx in 0..total {
            let mut v = rhs[idx];
            if v.is_nan() {
                v = 0.0;
            } else if v.abs() > 1.0e-200 {
                has_nonzero = true;
                bnorm_sq += v * v;
            }
            b_scaled[idx] = self.w_inv_diag[idx] * v;
        }

        if !has_nonzero {
            sol.fill(0.0);
            return (0, 0.0, 0);
        }

        let mut bnorm = bnorm_sq.sqrt();
        if bnorm < 1.0e-200 {
            bnorm = 1.0;
        }

        let mut x_pad = vec![0.0; (n + 2) * m];
        let omega = self.omega;
        let one_minus_omega = 1.0 - omega;
        let mut last_res = 0.0;

        for it in 1..=max_iter_u {
            for idx in 0..total {
                let p = idx + m;
                let sum = self.c_down[idx] * x_pad[p - m]
                    + self.c_south[idx] * x_pad[p - 1]
                    + self.c_north[idx] * x_pad[p + 1]
                    + self.c_up[idx] * x_pad[p + m];
                x_pad[p] = one_minus_omega * x_pad[p] + b_scaled[idx] - sum;
            }

            if it % CHECK_INTERVAL == 0 || it == max_iter_u {
                let mut rnorm_sq = 0.0;
                for idx in 0..total {
                    let p = idx + m;
                    let sum = self.c_down[idx] * x_pad[p - m]
                        + self.c_south[idx] * x_pad[p - 1]
                        + self.c_north[idx] * x_pad[p + 1]
                        + self.c_up[idx] * x_pad[p + m];
                    let r = (b_scaled[idx] - omega * x_pad[p] - sum) * self.scale_back[idx];
                    rnorm_sq += r * r;
                }
                last_res = rnorm_sq.sqrt() / bnorm;
                if last_res <= tol_local {
                    sol.copy_from_slice(&x_pad[m..m + total]);
                    return (it as i32, last_res, 0);
                }
            }
        }

        sol.copy_from_slice(&x_pad[m..m + total]);
        (max_iter_u as i32, last_res, 1)
    }

    fn solve_red_black(
        &self,
        rhs: &[f64],
        tol: f64,
        max_iter: i32,
        sol: &mut [f64],
    ) -> (i32, f64, i32) {
        let n = self.nlev;
        let m = self.m_lat;
        let tol_local = tol.max(1.0e-14);
        let max_iter_u = max_iter.max(1) as usize;

        let stride = self.row_stride;
        let color_buf_len = (n + 2) * stride;

        let mut b_red = vec![0.0; color_buf_len];
        let mut b_black = vec![0.0; color_buf_len];
        let mut bnorm_sq = 0.0;
        let mut has_nonzero = false;

        for k in 0..n {
            for i in 0..m {
                let src = k * m + i;
                let mut v = rhs[src];
                if v.is_nan() {
                    v = 0.0;
                } else if v.abs() > 1.0e-200 {
                    has_nonzero = true;
                    bnorm_sq += v * v;
                }
                let color = (k + i) & 1;
                let slot = (i >> 1) + 1;
                let dst = (k + 1) * stride + slot;
                if color == 0 {
                    b_red[dst] = self.rb_w_inv_diag[dst] * v;
                } else {
                    b_black[dst] = self.rb_w_inv_diag[color_buf_len + dst] * v;
                }
            }
        }

        if !has_nonzero {
            sol.fill(0.0);
            return (0, 0.0, 0);
        }

        let mut bnorm = bnorm_sq.sqrt();
        if bnorm < 1.0e-200 {
            bnorm = 1.0;
        }

        let mut x_red = vec![0.0; color_buf_len];
        let mut x_black = vec![0.0; color_buf_len];

        let omega = self.omega;
        let one_minus_omega = 1.0 - omega;
        let mut last_res = 0.0;

        let red_up = &self.rb_c_up[..color_buf_len];
        let red_down = &self.rb_c_down[..color_buf_len];
        let red_north = &self.rb_c_north[..color_buf_len];
        let red_south = &self.rb_c_south[..color_buf_len];
        let red_sb = &self.rb_scale_back[..color_buf_len];

        let blk_up = &self.rb_c_up[color_buf_len..];
        let blk_down = &self.rb_c_down[color_buf_len..];
        let blk_north = &self.rb_c_north[color_buf_len..];
        let blk_south = &self.rb_c_south[color_buf_len..];
        let blk_sb = &self.rb_scale_back[color_buf_len..];

        for it in 1..=max_iter_u {
            // Sweep 1: Red points using unit-stride Black neighbor slices
            for k in 0..n {
                let len = self.red_len[k];
                let row = (k + 1) * stride + 1;
                let up_row = (k + 2) * stride + 1;
                let dn_row = k * stride + 1;
                let (s_off, n_off) = if (k & 1) == 0 {
                    (row - 1, row)
                } else {
                    (row, row + 1)
                };

                let xr = &mut x_red[row..row + len];
                let br = &b_red[row..row + len];
                let cu = &red_up[row..row + len];
                let cd = &red_down[row..row + len];
                let cn = &red_north[row..row + len];
                let cs = &red_south[row..row + len];
                let bu = &x_black[up_row..up_row + len];
                let bd = &x_black[dn_row..dn_row + len];
                let bs = &x_black[s_off..s_off + len];
                let bn = &x_black[n_off..n_off + len];

                for s in 0..len {
                    let sum = cd[s] * bd[s] + cs[s] * bs[s] + cn[s] * bn[s] + cu[s] * bu[s];
                    xr[s] = one_minus_omega * xr[s] + br[s] - sum;
                }
            }

            // Sweep 2: Black points using unit-stride Red neighbor slices
            for k in 0..n {
                let len = self.black_len[k];
                let row = (k + 1) * stride + 1;
                let up_row = (k + 2) * stride + 1;
                let dn_row = k * stride + 1;
                let (s_off, n_off) = if (k & 1) == 0 {
                    (row, row + 1)
                } else {
                    (row - 1, row)
                };

                let xb = &mut x_black[row..row + len];
                let bb = &b_black[row..row + len];
                let cu = &blk_up[row..row + len];
                let cd = &blk_down[row..row + len];
                let cn = &blk_north[row..row + len];
                let cs = &blk_south[row..row + len];
                let ru = &x_red[up_row..up_row + len];
                let rd = &x_red[dn_row..dn_row + len];
                let rs = &x_red[s_off..s_off + len];
                let rn = &x_red[n_off..n_off + len];

                for s in 0..len {
                    let sum = cd[s] * rd[s] + cs[s] * rs[s] + cn[s] * rn[s] + cu[s] * ru[s];
                    xb[s] = one_minus_omega * xb[s] + bb[s] - sum;
                }
            }

            if it % CHECK_INTERVAL == 0 || it == max_iter_u {
                let mut rnorm_sq = 0.0;
                for k in 0..n {
                    let len_r = self.red_len[k];
                    let row = (k + 1) * stride + 1;
                    let up_row = (k + 2) * stride + 1;
                    let dn_row = k * stride + 1;
                    let (s_off_r, n_off_r) = if (k & 1) == 0 {
                        (row - 1, row)
                    } else {
                        (row, row + 1)
                    };
                    for s in 0..len_r {
                        let sum = red_down[row + s] * x_black[dn_row + s]
                            + red_south[row + s] * x_black[s_off_r + s]
                            + red_north[row + s] * x_black[n_off_r + s]
                            + red_up[row + s] * x_black[up_row + s];
                        let r = (b_red[row + s] - omega * x_red[row + s] - sum) * red_sb[row + s];
                        rnorm_sq += r * r;
                    }

                    let len_b = self.black_len[k];
                    let (s_off_b, n_off_b) = if (k & 1) == 0 {
                        (row, row + 1)
                    } else {
                        (row - 1, row)
                    };
                    for s in 0..len_b {
                        let sum = blk_down[row + s] * x_red[dn_row + s]
                            + blk_south[row + s] * x_red[s_off_b + s]
                            + blk_north[row + s] * x_red[n_off_b + s]
                            + blk_up[row + s] * x_red[up_row + s];
                        let r =
                            (b_black[row + s] - omega * x_black[row + s] - sum) * blk_sb[row + s];
                        rnorm_sq += r * r;
                    }
                }
                last_res = rnorm_sq.sqrt() / bnorm;
                if last_res <= tol_local {
                    scatter_rb(&x_red, &x_black, n, m, stride, sol);
                    return (it as i32, last_res, 0);
                }
            }
        }

        scatter_rb(&x_red, &x_black, n, m, stride, sol);
        (max_iter_u as i32, last_res, 1)
    }
}

#[inline]
fn scatter_rb(
    x_red: &[f64],
    x_black: &[f64],
    nlev: usize,
    m_lat: usize,
    stride: usize,
    sol: &mut [f64],
) {
    for k in 0..nlev {
        let row = (k + 1) * stride + 1;
        let out_row = &mut sol[k * m_lat..(k + 1) * m_lat];
        let even_k = (k & 1) == 0;
        for (i, val) in out_row.iter_mut().enumerate() {
            let slot = i >> 1;
            let is_red = ((i & 1) == 0) == even_k;
            *val = if is_red {
                x_red[row + slot]
            } else {
                x_black[row + slot]
            };
        }
    }
}

/// Structured 5-point SOR solver for `(nlev, nlat, nrhs)` RHS fields.
/// `rhs_by_comp` is `[nrhs][nlev * nlat]` in C-contiguous `(nlev, nlat)` per component.
#[allow(clippy::too_many_arguments)]
pub fn sor_solve_ke(
    temp: &[f64],
    p: &[f64],
    phi: &[f64],
    rhs_by_comp: &[Vec<f64>],
    nlev: usize,
    nlat: usize,
    keep_poles: i32,
    omega: f64,
    tol: f64,
    max_iter: i32,
    ordering: SorOrdering,
) -> Result<SorOutput, KeError> {
    let nrhs = rhs_by_comp.len();
    if nrhs == 0 {
        return Ok(SorOutput {
            solutions: Vec::new(),
            iterations: Vec::new(),
            residuals: Vec::new(),
            status: Vec::new(),
        });
    }
    if p.len() != nlev || phi.len() != nlat || temp.len() != nlev * nlat {
        return Err(KeError::InvalidInput(
            "sor_solve_ke input shape mismatch".to_string(),
        ));
    }
    for r in rhs_by_comp {
        if r.len() != nlev * nlat {
            return Err(KeError::InvalidInput(
                "sor_solve_ke rhs slice shape mismatch".to_string(),
            ));
        }
    }

    let (geom, stencil) = build_ke_stencil(temp, p, phi, keep_poles)?;
    let sys = SorKeSystem::from_stencil(&stencil, omega);
    let m_lat = geom.m_lat;
    let j_start = geom.j_start;
    let n_sub = nlev * m_lat;
    let n_full = nlev * nlat;

    let mut solutions = vec![0.0; nrhs * n_full];
    let mut iterations = vec![0i32; nrhs];
    let mut residuals = vec![0.0f64; nrhs];
    let mut status = vec![1i32; nrhs];

    let solve_comp = |rhs_full: &[f64], sol_full: &mut [f64]| -> (i32, f64, i32) {
        let mut sub_rhs = Vec::with_capacity(n_sub);
        if m_lat == nlat {
            sub_rhs.extend_from_slice(rhs_full);
        } else {
            for k in 0..nlev {
                sub_rhs
                    .extend_from_slice(&rhs_full[k * nlat + j_start..k * nlat + j_start + m_lat]);
            }
        }
        let mut sub_sol = vec![0.0; n_sub];
        let res = sys.solve_single_with_ordering(&sub_rhs, tol, max_iter, ordering, &mut sub_sol);
        if m_lat == nlat {
            sol_full.copy_from_slice(&sub_sol);
        } else {
            sol_full.fill(0.0);
            for k in 0..nlev {
                sol_full[k * nlat + j_start..k * nlat + j_start + m_lat]
                    .copy_from_slice(&sub_sol[k * m_lat..(k + 1) * m_lat]);
            }
        }
        res
    };

    if nrhs > 1 {
        solutions
            .par_chunks_exact_mut(n_full)
            .zip(rhs_by_comp.par_iter())
            .zip(iterations.par_iter_mut())
            .zip(residuals.par_iter_mut())
            .zip(status.par_iter_mut())
            .for_each(|((((sol_full, rhs_full), it_o), res_o), st_o)| {
                let (it, r, st) = solve_comp(rhs_full, sol_full);
                *it_o = it;
                *res_o = r;
                *st_o = st;
            });
    } else {
        let (it, r, st) = solve_comp(&rhs_by_comp[0], &mut solutions[0..n_full]);
        iterations[0] = it;
        residuals[0] = r;
        status[0] = st;
    }

    Ok(SorOutput {
        solutions,
        iterations,
        residuals,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sor_coo_ellpack_and_nan_zero() {
        // 3x3 diagonally dominant tridiagonal matrix
        let n = 3;
        let row = [0, 0, 1, 1, 1, 2, 2];
        let col = [0, 1, 0, 1, 2, 1, 2];
        let val = [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0];

        // RHS 0: [3, 2, 3] -> x = [1, 1, 1]
        // RHS 1: all NaN -> zero solution, 0 iterations, status 0
        let rhs = [3.0, 2.0, 3.0, f64::NAN, f64::NAN, 0.0];
        let out = sor_solve_coo(&row, &col, &val, &rhs, n, row.len(), 2, 1.2, 1e-12, 1000).unwrap();

        assert_eq!(out.status, vec![0, 0]);
        assert_eq!(out.iterations[1], 0);
        for i in 0..3 {
            assert!((out.solutions[i] - 1.0).abs() < 1e-10);
            assert_eq!(out.solutions[3 + i], 0.0);
        }
    }

    #[test]
    fn test_sor_coo_csr_fallback_degree_gt4() {
        // Dense 6x6 SPD matrix (off-diag degree = 5 > 4 -> exercises CSR fallback)
        let n = 6;
        let mut row = Vec::new();
        let mut col = Vec::new();
        let mut val = Vec::new();
        for i in 0..n {
            for j in 0..n {
                row.push(i as i32);
                col.push(j as i32);
                val.push(if i == j { 12.0 } else { -1.0 });
            }
        }
        let rhs = vec![7.0; n]; // A * ones = (12 - 5) * 1 = 7
        let out = sor_solve_coo(&row, &col, &val, &rhs, n, row.len(), 1, 1.1, 1e-12, 2000).unwrap();
        assert_eq!(out.status[0], 0);
        for &v in &out.solutions {
            assert!((v - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_sor_ke_lexicographic_vs_red_black() {
        let nlev = 6;
        let nlat = 10;
        let p: Vec<f64> = (0..nlev).map(|k| 10000.0 + (k as f64) * 18000.0).collect();
        let phi: Vec<f64> = (0..nlat)
            .map(|i| (-60.0 + (i as f64) * (120.0 / (nlat - 1) as f64)).to_radians())
            .collect();
        let mut temp = vec![0.0; nlev * nlat];
        for k in 0..nlev {
            for i in 0..nlat {
                temp[k * nlat + i] = 220.0 + 15.0 * k as f64 + 10.0 * phi[i].cos();
            }
        }
        let rhs: Vec<f64> = (0..nlev * nlat)
            .map(|idx| (idx as f64 * 0.27).sin() * 1e-4)
            .collect();
        let rhs_list = vec![rhs.clone()];

        let lex = sor_solve_ke(
            &temp,
            &p,
            &phi,
            &rhs_list,
            nlev,
            nlat,
            1,
            1.6,
            1e-10,
            10000,
            SorOrdering::Lexicographic,
        )
        .unwrap();
        let rb = sor_solve_ke(
            &temp,
            &p,
            &phi,
            &rhs_list,
            nlev,
            nlat,
            1,
            1.6,
            1e-10,
            10000,
            SorOrdering::RedBlack,
        )
        .unwrap();

        assert_eq!(lex.status[0], 0);
        assert_eq!(rb.status[0], 0);
        let max_mag = lex
            .solutions
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
            .max(1.0);
        for idx in 0..nlev * nlat {
            assert!(
                (lex.solutions[idx] - rb.solutions[idx]).abs() / max_mag < 1e-7,
                "idx={idx}: lex={}, rb={}, max_mag={max_mag}",
                lex.solutions[idx],
                rb.solutions[idx]
            );
        }
    }
}
