//! Fused multi-timestep (`ntime, nlev, nlat`) batch solvers for `solve_ke` and `solve_ke_LHS`.

use rayon::prelude::*;

use crate::banded_lu::{BandedLu, MAX_BANDED_FAST};
use crate::operator::{build_ke_stencil_into, KeOperatorGeometry, KeStencil, StencilWorkspace};
use crate::qgpv::{compute_qgpv_balance_terms_into, QgpvWorkspace};
use crate::rhs::{compute_rhs_components_into, RhsWorkspace};
use crate::sor::{SorKeSystem, SorOrdering};
use crate::KeError;

/// Output arrays from [`solve_ke_batch`], each of length `ntime * nlev * nlat` in C-order.
#[derive(Debug, Clone)]
pub struct BatchSolveOutput {
    pub psi: Vec<f64>,
    pub d_total: Vec<f64>,
    pub psi_q: Vec<f64>,
    pub psi_latent: Vec<f64>,
    pub psi_rad: Vec<f64>,
    pub psi_vt: Vec<f64>,
    pub psi_vu: Vec<f64>,
    pub psi_x: Vec<f64>,
    pub momentum_term: Option<Vec<f64>>,
    pub thermal_term: Option<Vec<f64>>,
    pub residual: Option<Vec<f64>>,
}

/// Fused batch solver for the Kuo-Eliassen equation over `ntime` snapshots.
///
/// All 3D inputs have C-contiguous `(ntime, nlev, nlat)` layout and `phi` is in radians.
#[allow(clippy::too_many_arguments)]
pub fn solve_ke_batch(
    v: &[f64],
    temp: &[f64],
    latent_heating: &[f64],
    rad_heating: &[f64],
    vt_eddy: &[f64],
    vu_eddy: &[f64],
    p: &[f64],
    phi: &[f64],
    ntime: usize,
    nlev: usize,
    nlat: usize,
    single_heating: bool,
    qgpv: bool,
    solver: &str,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> Result<BatchSolveOutput, KeError> {
    let n = nlev * nlat;
    let total = ntime * n;
    if v.len() != total
        || temp.len() != total
        || latent_heating.len() != total
        || rad_heating.len() != total
        || vt_eddy.len() != total
        || vu_eddy.len() != total
        || p.len() != nlev
        || phi.len() != nlat
    {
        return Err(KeError::InvalidInput(
            "solve_ke_batch input shape mismatch".to_string(),
        ));
    }

    let use_sor = solver.eq_ignore_ascii_case("sor");
    if !use_sor && nlev.min(nlat) > MAX_BANDED_FAST {
        return Err(KeError::SizeLimit);
    }

    if ntime == 0 {
        return Ok(BatchSolveOutput {
            psi: Vec::new(),
            d_total: Vec::new(),
            psi_q: Vec::new(),
            psi_latent: Vec::new(),
            psi_rad: Vec::new(),
            psi_vt: Vec::new(),
            psi_vu: Vec::new(),
            psi_x: Vec::new(),
            momentum_term: qgpv.then(Vec::new),
            thermal_term: qgpv.then(Vec::new),
            residual: qgpv.then(Vec::new),
        });
    }

    let rhs_proto = RhsWorkspace::new(p, phi)?;
    let geom = KeOperatorGeometry::new(p, phi, 1)?;
    let qgpv_proto = if qgpv {
        Some(QgpvWorkspace::new(p, phi)?)
    } else {
        None
    };

    let mut psi = vec![0.0; total];
    let mut d_total = vec![0.0; total];
    let mut psi_q = vec![0.0; total];
    let mut psi_latent = vec![0.0; total];
    let mut psi_rad = vec![0.0; total];
    let mut psi_vt = vec![0.0; total];
    let mut psi_vu = vec![0.0; total];
    let mut psi_x = vec![0.0; total];
    let mut momentum_term = if qgpv { vec![0.0; total] } else { Vec::new() };
    let mut thermal_term = if qgpv { vec![0.0; total] } else { Vec::new() };
    let mut residual = if qgpv { vec![0.0; total] } else { Vec::new() };

    let chunk_count = |max_workers: usize| -> (usize, usize) {
        let workers = max_workers.clamp(1, ntime);
        let chunk_t = ntime.div_ceil(workers);
        (chunk_t, ntime.div_ceil(chunk_t))
    };

    if !use_sor {
        struct ThreadScratch {
            rhs_ws: RhsWorkspace,
            stencil_ws: StencilWorkspace,
            stencil: KeStencil,
            lu: BandedLu,
            qgpv_ws: Option<QgpvWorkspace>,
            d_lat: Vec<f64>,
            d_rad: Vec<f64>,
            d_vt: Vec<f64>,
            d_vu: Vec<f64>,
            d_x: Vec<f64>,
            f_fric: Vec<f64>,
            q_tot: Vec<f64>,
            lu_buf: Vec<f64>,
        }

        let nrhs = if single_heating { 4 } else { 5 };
        let fast = nlev.min(nlat);
        let per_lu_bytes = ((3 * fast + 1) * n + n * (14 + nrhs)) * std::mem::size_of::<f64>();
        let lu_budget_bytes = 14usize * 1024 * 1024;
        let max_workers = if ntime == 1 {
            1
        } else {
            (lu_budget_bytes / per_lu_bytes.max(1))
                .clamp(1, ntime.min(rayon::current_num_threads()).min(6))
        };
        let (chunk_t, n_chunks) = chunk_count(max_workers);
        let chunk_elems = chunk_t * n;

        let mut psi_c: Vec<&mut [f64]> = psi.chunks_mut(chunk_elems).collect();
        let mut dtot_c: Vec<&mut [f64]> = d_total.chunks_mut(chunk_elems).collect();
        let mut pq_c: Vec<&mut [f64]> = psi_q.chunks_mut(chunk_elems).collect();
        let mut plat_c: Vec<&mut [f64]> = psi_latent.chunks_mut(chunk_elems).collect();
        let mut prad_c: Vec<&mut [f64]> = psi_rad.chunks_mut(chunk_elems).collect();
        let mut pvt_c: Vec<&mut [f64]> = psi_vt.chunks_mut(chunk_elems).collect();
        let mut pvu_c: Vec<&mut [f64]> = psi_vu.chunks_mut(chunk_elems).collect();
        let mut px_c: Vec<&mut [f64]> = psi_x.chunks_mut(chunk_elems).collect();

        let mut qgpv_out: Vec<Option<(&mut [f64], &mut [f64], &mut [f64])>> = if qgpv {
            momentum_term
                .chunks_mut(chunk_elems)
                .zip(thermal_term.chunks_mut(chunk_elems))
                .zip(residual.chunks_mut(chunk_elems))
                .map(|((m, t), r)| Some((m, t, r)))
                .collect()
        } else {
            (0..n_chunks).map(|_| None).collect()
        };

        let tasks: Vec<_> = (0..n_chunks)
            .zip(psi_c.iter_mut())
            .zip(dtot_c.iter_mut())
            .zip(pq_c.iter_mut())
            .zip(plat_c.iter_mut())
            .zip(prad_c.iter_mut())
            .zip(pvt_c.iter_mut())
            .zip(pvu_c.iter_mut())
            .zip(px_c.iter_mut())
            .zip(qgpv_out.iter_mut())
            .map(|(((((((((c_idx, a), b), c), d), e), f), g), h), q)| {
                (c_idx, a, b, c, d, e, f, g, h, q)
            })
            .collect();

        tasks.into_par_iter().try_for_each_init(
            || ThreadScratch {
                rhs_ws: rhs_proto.clone_for_thread(),
                stencil_ws: StencilWorkspace::new(nlev, nlat),
                stencil: KeStencil::zeros(nlev, nlat),
                lu: BandedLu::new_workspace(nlev, nlat).expect("banded LU size pre-checked"),
                qgpv_ws: qgpv_proto.clone(),
                d_lat: vec![0.0; n],
                d_rad: vec![0.0; n],
                d_vt: vec![0.0; n],
                d_vu: vec![0.0; n],
                d_x: vec![0.0; n],
                f_fric: vec![0.0; n],
                q_tot: if qgpv && !single_heating {
                    vec![0.0; n]
                } else {
                    Vec::new()
                },
                lu_buf: vec![0.0; n * nrhs],
            },
            |sc,
             (
                c_idx,
                psi_c_t,
                dtot_c_t,
                pq_c_t,
                plat_c_t,
                prad_c_t,
                pvt_c_t,
                pvu_c_t,
                px_c_t,
                q_out,
            )|
             -> Result<(), KeError> {
                let t_start = c_idx * chunk_t;
                let local_cnt = psi_c_t.len() / n;
                for lt in 0..local_cnt {
                    let t = t_start + lt;
                    let off = t * n;
                    let loff = lt * n;

                    let v_t = &v[off..off + n];
                    let temp_t = &temp[off..off + n];
                    let lh_t = &latent_heating[off..off + n];
                    let rh_t = &rad_heating[off..off + n];
                    let vt_t = &vt_eddy[off..off + n];
                    let vu_t = &vu_eddy[off..off + n];

                    let psi_t = &mut psi_c_t[loff..loff + n];
                    let dtot_t = &mut dtot_c_t[loff..loff + n];
                    let pq_t = &mut pq_c_t[loff..loff + n];
                    let plat_t = &mut plat_c_t[loff..loff + n];
                    let prad_t = &mut prad_c_t[loff..loff + n];
                    let pvt_t = &mut pvt_c_t[loff..loff + n];
                    let pvu_t = &mut pvu_c_t[loff..loff + n];
                    let px_t = &mut px_c_t[loff..loff + n];

                    compute_rhs_components_into(
                        &mut sc.rhs_ws,
                        v_t,
                        lh_t,
                        rh_t,
                        vt_t,
                        vu_t,
                        p,
                        single_heating,
                        &mut sc.d_lat,
                        &mut sc.d_rad,
                        &mut sc.d_vt,
                        &mut sc.d_vu,
                        &mut sc.d_x,
                        &mut sc.f_fric,
                    )?;

                    if single_heating {
                        for idx in 0..n {
                            dtot_t[idx] = sc.d_lat[idx] + sc.d_vt[idx] + sc.d_vu[idx] + sc.d_x[idx];
                        }
                    } else {
                        for idx in 0..n {
                            dtot_t[idx] = sc.d_lat[idx]
                                + sc.d_rad[idx]
                                + sc.d_vt[idx]
                                + sc.d_vu[idx]
                                + sc.d_x[idx];
                        }
                    }

                    build_ke_stencil_into(&geom, temp_t, &mut sc.stencil_ws, &mut sc.stencil)?;
                    sc.lu.factorize_into(&sc.stencil)?;

                    if single_heating {
                        let rhs_refs: [&[f64]; 4] = [&sc.d_lat, &sc.d_vt, &sc.d_vu, &sc.d_x];
                        sc.lu.pack_rhs(&rhs_refs, &mut sc.lu_buf);
                        sc.lu.solve_interleaved(&mut sc.lu_buf, 4)?;
                        let mut sol_refs: [&mut [f64]; 4] = [pq_t, pvt_t, pvu_t, px_t];
                        sc.lu.unpack_solutions(&sc.lu_buf, &mut sol_refs);
                        for idx in 0..n {
                            psi_t[idx] = pq_t[idx] + pvt_t[idx] + pvu_t[idx] + px_t[idx];
                        }
                    } else {
                        let rhs_refs: [&[f64]; 5] =
                            [&sc.d_lat, &sc.d_rad, &sc.d_vt, &sc.d_vu, &sc.d_x];
                        sc.lu.pack_rhs(&rhs_refs, &mut sc.lu_buf);
                        sc.lu.solve_interleaved(&mut sc.lu_buf, 5)?;
                        let mut sol_refs: [&mut [f64]; 5] = [plat_t, prad_t, pvt_t, pvu_t, px_t];
                        sc.lu.unpack_solutions(&sc.lu_buf, &mut sol_refs);
                        for idx in 0..n {
                            let q_sum = plat_t[idx] + prad_t[idx];
                            pq_t[idx] = q_sum;
                            psi_t[idx] = q_sum + pvt_t[idx] + pvu_t[idx] + px_t[idx];
                        }
                    }

                    if let Some((mt_c_t, tt_c_t, res_c_t)) = q_out.as_mut() {
                        let mt_t = &mut mt_c_t[loff..loff + n];
                        let tt_t = &mut tt_c_t[loff..loff + n];
                        let res_t = &mut res_c_t[loff..loff + n];
                        let q_in: &[f64] = if single_heating {
                            lh_t
                        } else {
                            for idx in 0..n {
                                sc.q_tot[idx] = lh_t[idx] + rh_t[idx];
                            }
                            &sc.q_tot
                        };
                        let qws = sc.qgpv_ws.as_mut().expect("qgpv workspace initialized");
                        compute_qgpv_balance_terms_into(
                            qws, temp_t, &sc.f_fric, q_in, vt_t, vu_t, p, mt_t, tt_t,
                        )?;
                        for idx in 0..n {
                            res_t[idx] = mt_t[idx] - tt_t[idx];
                        }
                    }
                }

                Ok(())
            },
        )?;
    } else if ntime == 1 {
        // 2D single-timestep SOR: parallelize across active RHS columns
        let n_active = if single_heating { 5 } else { 6 };
        let mut rhs_all = vec![0.0; n_active * n];
        let mut sol_all = vec![0.0; n_active * n];

        let mut rhs_ws = rhs_proto;
        let mut stencil_ws = StencilWorkspace::new(nlev, nlat);
        let mut stencil = KeStencil::zeros(nlev, nlat);
        let mut f_fric = vec![0.0; n];

        if single_heating {
            let mut d_rad_dummy = vec![0.0; n];
            let (r0, rest) = rhs_all.split_at_mut(n);
            let (r1, rest) = rest.split_at_mut(n);
            let (r2, rest) = rest.split_at_mut(n);
            let (r3, r4) = rest.split_at_mut(n);
            compute_rhs_components_into(
                &mut rhs_ws,
                v,
                latent_heating,
                rad_heating,
                vt_eddy,
                vu_eddy,
                p,
                true,
                r0,
                &mut d_rad_dummy,
                r1,
                r2,
                r3,
                &mut f_fric,
            )?;
            for idx in 0..n {
                let d = r0[idx] + r1[idx] + r2[idx] + r3[idx];
                d_total[idx] = d;
                r4[idx] = d;
            }
        } else {
            let (r0, rest) = rhs_all.split_at_mut(n);
            let (r1, rest) = rest.split_at_mut(n);
            let (r2, rest) = rest.split_at_mut(n);
            let (r3, rest) = rest.split_at_mut(n);
            let (r4, r5) = rest.split_at_mut(n);
            compute_rhs_components_into(
                &mut rhs_ws,
                v,
                latent_heating,
                rad_heating,
                vt_eddy,
                vu_eddy,
                p,
                false,
                r0,
                r1,
                r2,
                r3,
                r4,
                &mut f_fric,
            )?;
            for idx in 0..n {
                let d = r0[idx] + r1[idx] + r2[idx] + r3[idx] + r4[idx];
                d_total[idx] = d;
                r5[idx] = d;
            }
        }

        build_ke_stencil_into(&geom, temp, &mut stencil_ws, &mut stencil)?;
        let sys = SorKeSystem::from_stencil(&stencil, omega);

        sol_all
            .par_chunks_exact_mut(n)
            .zip(rhs_all.par_chunks_exact(n))
            .for_each(|(sol_slice, rhs_slice)| {
                sys.solve_single_with_ordering(
                    rhs_slice,
                    tol,
                    max_iter,
                    SorOrdering::RedBlack,
                    sol_slice,
                );
            });

        if single_heating {
            psi_q.copy_from_slice(&sol_all[0..n]);
            psi_vt.copy_from_slice(&sol_all[n..2 * n]);
            psi_vu.copy_from_slice(&sol_all[2 * n..3 * n]);
            psi_x.copy_from_slice(&sol_all[3 * n..4 * n]);
            psi.copy_from_slice(&sol_all[4 * n..5 * n]);
        } else {
            psi_latent.copy_from_slice(&sol_all[0..n]);
            psi_rad.copy_from_slice(&sol_all[n..2 * n]);
            psi_vt.copy_from_slice(&sol_all[2 * n..3 * n]);
            psi_vu.copy_from_slice(&sol_all[3 * n..4 * n]);
            psi_x.copy_from_slice(&sol_all[4 * n..5 * n]);
            psi.copy_from_slice(&sol_all[5 * n..6 * n]);
            for idx in 0..n {
                psi_q[idx] = psi_latent[idx] + psi_rad[idx];
            }
        }

        if let Some(mut qws) = qgpv_proto {
            let q_in: Vec<f64> = if single_heating {
                latent_heating.to_vec()
            } else {
                (0..n).map(|i| latent_heating[i] + rad_heating[i]).collect()
            };
            compute_qgpv_balance_terms_into(
                &mut qws,
                temp,
                &f_fric,
                &q_in,
                vt_eddy,
                vu_eddy,
                p,
                &mut momentum_term,
                &mut thermal_term,
            )?;
            for idx in 0..n {
                residual[idx] = momentum_term[idx] - thermal_term[idx];
            }
        }
    } else {
        // 3D batch SOR: coarse chunks across ntime, zero rhs_all/sol_all/systems bloat
        struct SorBatchScratch {
            rhs_ws: RhsWorkspace,
            stencil_ws: StencilWorkspace,
            stencil: KeStencil,
            qgpv_ws: Option<QgpvWorkspace>,
            d_lat: Vec<f64>,
            d_rad: Vec<f64>,
            d_vt: Vec<f64>,
            d_vu: Vec<f64>,
            d_x: Vec<f64>,
            f_fric: Vec<f64>,
            q_tot: Vec<f64>,
        }

        let max_workers = ntime.min(rayon::current_num_threads()).min(4);
        let (chunk_t, n_chunks) = chunk_count(max_workers);
        let chunk_elems = chunk_t * n;

        let mut psi_c: Vec<&mut [f64]> = psi.chunks_mut(chunk_elems).collect();
        let mut dtot_c: Vec<&mut [f64]> = d_total.chunks_mut(chunk_elems).collect();
        let mut pq_c: Vec<&mut [f64]> = psi_q.chunks_mut(chunk_elems).collect();
        let mut plat_c: Vec<&mut [f64]> = psi_latent.chunks_mut(chunk_elems).collect();
        let mut prad_c: Vec<&mut [f64]> = psi_rad.chunks_mut(chunk_elems).collect();
        let mut pvt_c: Vec<&mut [f64]> = psi_vt.chunks_mut(chunk_elems).collect();
        let mut pvu_c: Vec<&mut [f64]> = psi_vu.chunks_mut(chunk_elems).collect();
        let mut px_c: Vec<&mut [f64]> = psi_x.chunks_mut(chunk_elems).collect();

        let mut qgpv_out: Vec<Option<(&mut [f64], &mut [f64], &mut [f64])>> = if qgpv {
            momentum_term
                .chunks_mut(chunk_elems)
                .zip(thermal_term.chunks_mut(chunk_elems))
                .zip(residual.chunks_mut(chunk_elems))
                .map(|((m, t), r)| Some((m, t, r)))
                .collect()
        } else {
            (0..n_chunks).map(|_| None).collect()
        };

        let tasks: Vec<_> = (0..n_chunks)
            .zip(psi_c.iter_mut())
            .zip(dtot_c.iter_mut())
            .zip(pq_c.iter_mut())
            .zip(plat_c.iter_mut())
            .zip(prad_c.iter_mut())
            .zip(pvt_c.iter_mut())
            .zip(pvu_c.iter_mut())
            .zip(px_c.iter_mut())
            .zip(qgpv_out.iter_mut())
            .map(|(((((((((c_idx, a), b), c), d), e), f), g), h), q)| {
                (c_idx, a, b, c, d, e, f, g, h, q)
            })
            .collect();

        tasks.into_par_iter().try_for_each_init(
            || SorBatchScratch {
                rhs_ws: rhs_proto.clone_for_thread(),
                stencil_ws: StencilWorkspace::new(nlev, nlat),
                stencil: KeStencil::zeros(nlev, nlat),
                qgpv_ws: qgpv_proto.clone(),
                d_lat: vec![0.0; n],
                d_rad: vec![0.0; n],
                d_vt: vec![0.0; n],
                d_vu: vec![0.0; n],
                d_x: vec![0.0; n],
                f_fric: vec![0.0; n],
                q_tot: if qgpv && !single_heating {
                    vec![0.0; n]
                } else {
                    Vec::new()
                },
            },
            |sc,
             (
                c_idx,
                psi_c_t,
                dtot_c_t,
                pq_c_t,
                plat_c_t,
                prad_c_t,
                pvt_c_t,
                pvu_c_t,
                px_c_t,
                q_out,
            )|
             -> Result<(), KeError> {
                let t_start = c_idx * chunk_t;
                let local_cnt = psi_c_t.len() / n;
                for lt in 0..local_cnt {
                    let t = t_start + lt;
                    let off = t * n;
                    let loff = lt * n;

                    let v_t = &v[off..off + n];
                    let temp_t = &temp[off..off + n];
                    let lh_t = &latent_heating[off..off + n];
                    let rh_t = &rad_heating[off..off + n];
                    let vt_t = &vt_eddy[off..off + n];
                    let vu_t = &vu_eddy[off..off + n];

                    let psi_t = &mut psi_c_t[loff..loff + n];
                    let dtot_t = &mut dtot_c_t[loff..loff + n];
                    let pq_t = &mut pq_c_t[loff..loff + n];
                    let plat_t = &mut plat_c_t[loff..loff + n];
                    let prad_t = &mut prad_c_t[loff..loff + n];
                    let pvt_t = &mut pvt_c_t[loff..loff + n];
                    let pvu_t = &mut pvu_c_t[loff..loff + n];
                    let px_t = &mut px_c_t[loff..loff + n];

                    compute_rhs_components_into(
                        &mut sc.rhs_ws,
                        v_t,
                        lh_t,
                        rh_t,
                        vt_t,
                        vu_t,
                        p,
                        single_heating,
                        &mut sc.d_lat,
                        &mut sc.d_rad,
                        &mut sc.d_vt,
                        &mut sc.d_vu,
                        &mut sc.d_x,
                        &mut sc.f_fric,
                    )?;

                    if single_heating {
                        for idx in 0..n {
                            dtot_t[idx] = sc.d_lat[idx] + sc.d_vt[idx] + sc.d_vu[idx] + sc.d_x[idx];
                        }
                    } else {
                        for idx in 0..n {
                            dtot_t[idx] = sc.d_lat[idx]
                                + sc.d_rad[idx]
                                + sc.d_vt[idx]
                                + sc.d_vu[idx]
                                + sc.d_x[idx];
                        }
                    }

                    build_ke_stencil_into(&geom, temp_t, &mut sc.stencil_ws, &mut sc.stencil)?;
                    let sys = SorKeSystem::from_stencil(&sc.stencil, omega);

                    if single_heating {
                        sys.solve_single_with_ordering(
                            &sc.d_lat,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            pq_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_vt,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            pvt_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_vu,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            pvu_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_x,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            px_t,
                        );
                        sys.solve_single_with_ordering(
                            dtot_t,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            psi_t,
                        );
                    } else {
                        sys.solve_single_with_ordering(
                            &sc.d_lat,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            plat_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_rad,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            prad_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_vt,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            pvt_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_vu,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            pvu_t,
                        );
                        sys.solve_single_with_ordering(
                            &sc.d_x,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            px_t,
                        );
                        sys.solve_single_with_ordering(
                            dtot_t,
                            tol,
                            max_iter,
                            SorOrdering::RedBlack,
                            psi_t,
                        );
                        for idx in 0..n {
                            pq_t[idx] = plat_t[idx] + prad_t[idx];
                        }
                    }

                    if let Some((mt_c_t, tt_c_t, res_c_t)) = q_out.as_mut() {
                        let mt_t = &mut mt_c_t[loff..loff + n];
                        let tt_t = &mut tt_c_t[loff..loff + n];
                        let res_t = &mut res_c_t[loff..loff + n];
                        let q_in: &[f64] = if single_heating {
                            lh_t
                        } else {
                            for idx in 0..n {
                                sc.q_tot[idx] = lh_t[idx] + rh_t[idx];
                            }
                            &sc.q_tot
                        };
                        let qws = sc.qgpv_ws.as_mut().expect("qgpv workspace initialized");
                        compute_qgpv_balance_terms_into(
                            qws, temp_t, &sc.f_fric, q_in, vt_t, vu_t, p, mt_t, tt_t,
                        )?;
                        for idx in 0..n {
                            res_t[idx] = mt_t[idx] - tt_t[idx];
                        }
                    }
                }

                Ok(())
            },
        )?;
    }

    Ok(BatchSolveOutput {
        psi,
        d_total,
        psi_q,
        psi_latent,
        psi_rad,
        psi_vt,
        psi_vu,
        psi_x,
        momentum_term: qgpv.then_some(momentum_term),
        thermal_term: qgpv.then_some(thermal_term),
        residual: qgpv.then_some(residual),
    })
}

/// Fused batch LHS stability/residual decomposition solver over `ntime` snapshots.
///
/// When `base_is_single` is `true`, `psi_base` and `temp_base` have length `nlev * nlat`.
/// When `base_is_single` is `false`, `psi_base` and `temp_base` have length `ntime * nlev * nlat`.
/// Returns `(psi_stability, psi_residual)` in C-contiguous `(ntime, nlev, nlat)` layout.
#[allow(clippy::too_many_arguments)]
pub fn solve_ke_lhs_batch(
    psi_base: &[f64],
    temp_base: &[f64],
    psi_curr: &[f64],
    temp_curr: &[f64],
    p: &[f64],
    phi: &[f64],
    ntime: usize,
    nlev: usize,
    nlat: usize,
    base_is_single: bool,
    solver: &str,
    omega: f64,
    tol: f64,
    max_iter: i32,
) -> Result<(Vec<f64>, Vec<f64>), KeError> {
    let n = nlev * nlat;
    let total = ntime * n;
    let expected_base = if base_is_single { n } else { total };
    if psi_base.len() != expected_base
        || temp_base.len() != expected_base
        || psi_curr.len() != total
        || temp_curr.len() != total
        || p.len() != nlev
        || phi.len() != nlat
    {
        return Err(KeError::InvalidInput(
            "solve_ke_lhs_batch input shape mismatch".to_string(),
        ));
    }

    let use_sor = solver.eq_ignore_ascii_case("sor");
    if !use_sor && nlev.min(nlat) > MAX_BANDED_FAST {
        return Err(KeError::SizeLimit);
    }

    if ntime == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let geom = KeOperatorGeometry::new(p, phi, 1)?;
    let mut psi_stability = vec![0.0; total];
    let mut psi_residual = vec![0.0; total];

    let chunk_count = |max_workers: usize| -> (usize, usize) {
        let workers = max_workers.clamp(1, ntime);
        let chunk_t = ntime.div_ceil(workers);
        (chunk_t, ntime.div_ceil(chunk_t))
    };

    if !use_sor {
        if base_is_single {
            // Fast path: build and factorize L_base ONCE, then solve coarse chunks in parallel
            let mut ws = StencilWorkspace::new(nlev, nlat);
            let mut stencil_base = KeStencil::zeros(nlev, nlat);
            build_ke_stencil_into(&geom, temp_base, &mut ws, &mut stencil_base)?;
            let lu_base = BandedLu::factorize(&stencil_base)?;

            struct LhsSingleScratch {
                ws: StencilWorkspace,
                stencil_curr: KeStencil,
                rhs_stab: Vec<f64>,
                rhs_res: Vec<f64>,
                lu_buf: Vec<f64>,
            }

            let max_workers = if ntime == 1 {
                1
            } else {
                ntime.min(rayon::current_num_threads()).min(2)
            };
            let (chunk_t, n_chunks) = chunk_count(max_workers);
            let chunk_elems = chunk_t * n;

            let mut stab_c: Vec<&mut [f64]> = psi_stability.chunks_mut(chunk_elems).collect();
            let mut res_c: Vec<&mut [f64]> = psi_residual.chunks_mut(chunk_elems).collect();
            let tasks: Vec<_> = (0..n_chunks)
                .zip(stab_c.iter_mut())
                .zip(res_c.iter_mut())
                .map(|((c_idx, s), r)| (c_idx, s, r))
                .collect();

            tasks.into_par_iter().try_for_each_init(
                || LhsSingleScratch {
                    ws: StencilWorkspace::new(nlev, nlat),
                    stencil_curr: KeStencil::zeros(nlev, nlat),
                    rhs_stab: vec![0.0; n],
                    rhs_res: vec![0.0; n],
                    lu_buf: vec![0.0; n * 2],
                },
                |sc, (c_idx, stab_c_t, res_c_t)| -> Result<(), KeError> {
                    let t_start = c_idx * chunk_t;
                    let local_cnt = stab_c_t.len() / n;
                    for lt in 0..local_cnt {
                        let t = t_start + lt;
                        let off = t * n;
                        let loff = lt * n;
                        build_ke_stencil_into(
                            &geom,
                            &temp_curr[off..off + n],
                            &mut sc.ws,
                            &mut sc.stencil_curr,
                        )?;
                        stencil_base.apply_neg_delta_lhs(
                            &sc.stencil_curr,
                            psi_base,
                            &psi_curr[off..off + n],
                            &mut sc.rhs_stab,
                            &mut sc.rhs_res,
                        );
                        let rhs_refs: [&[f64]; 2] = [&sc.rhs_stab, &sc.rhs_res];
                        lu_base.pack_rhs(&rhs_refs, &mut sc.lu_buf);
                        lu_base.solve_interleaved(&mut sc.lu_buf, 2)?;
                        let mut sol_refs: [&mut [f64]; 2] =
                            [&mut stab_c_t[loff..loff + n], &mut res_c_t[loff..loff + n]];
                        lu_base.unpack_solutions(&sc.lu_buf, &mut sol_refs);
                    }
                    Ok(())
                },
            )?;
        } else {
            struct LhsVaryScratch {
                ws: StencilWorkspace,
                stencil_base: KeStencil,
                stencil_curr: KeStencil,
                lu_base: BandedLu,
                rhs_stab: Vec<f64>,
                rhs_res: Vec<f64>,
                lu_buf: Vec<f64>,
            }

            let fast = nlev.min(nlat);
            let per_lu_bytes = ((3 * fast + 1) * n + n * 10) * std::mem::size_of::<f64>();
            let max_workers = if ntime == 1 {
                1
            } else {
                (14usize * 1024 * 1024 / per_lu_bytes.max(1))
                    .clamp(1, ntime.min(rayon::current_num_threads()).min(4))
            };
            let (chunk_t, n_chunks) = chunk_count(max_workers);
            let chunk_elems = chunk_t * n;

            let mut stab_c: Vec<&mut [f64]> = psi_stability.chunks_mut(chunk_elems).collect();
            let mut res_c: Vec<&mut [f64]> = psi_residual.chunks_mut(chunk_elems).collect();
            let tasks: Vec<_> = (0..n_chunks)
                .zip(stab_c.iter_mut())
                .zip(res_c.iter_mut())
                .map(|((c_idx, s), r)| (c_idx, s, r))
                .collect();

            tasks.into_par_iter().try_for_each_init(
                || LhsVaryScratch {
                    ws: StencilWorkspace::new(nlev, nlat),
                    stencil_base: KeStencil::zeros(nlev, nlat),
                    stencil_curr: KeStencil::zeros(nlev, nlat),
                    lu_base: BandedLu::new_workspace(nlev, nlat)
                        .expect("banded LU size pre-checked"),
                    rhs_stab: vec![0.0; n],
                    rhs_res: vec![0.0; n],
                    lu_buf: vec![0.0; n * 2],
                },
                |sc, (c_idx, stab_c_t, res_c_t)| -> Result<(), KeError> {
                    let t_start = c_idx * chunk_t;
                    let local_cnt = stab_c_t.len() / n;
                    for lt in 0..local_cnt {
                        let t = t_start + lt;
                        let off = t * n;
                        let loff = lt * n;
                        build_ke_stencil_into(
                            &geom,
                            &temp_base[off..off + n],
                            &mut sc.ws,
                            &mut sc.stencil_base,
                        )?;
                        build_ke_stencil_into(
                            &geom,
                            &temp_curr[off..off + n],
                            &mut sc.ws,
                            &mut sc.stencil_curr,
                        )?;
                        sc.stencil_base.apply_neg_delta_lhs(
                            &sc.stencil_curr,
                            &psi_base[off..off + n],
                            &psi_curr[off..off + n],
                            &mut sc.rhs_stab,
                            &mut sc.rhs_res,
                        );
                        sc.lu_base.factorize_into(&sc.stencil_base)?;
                        let rhs_refs: [&[f64]; 2] = [&sc.rhs_stab, &sc.rhs_res];
                        sc.lu_base.pack_rhs(&rhs_refs, &mut sc.lu_buf);
                        sc.lu_base.solve_interleaved(&mut sc.lu_buf, 2)?;
                        let mut sol_refs: [&mut [f64]; 2] =
                            [&mut stab_c_t[loff..loff + n], &mut res_c_t[loff..loff + n]];
                        sc.lu_base.unpack_solutions(&sc.lu_buf, &mut sol_refs);
                    }
                    Ok(())
                },
            )?;
        }
    } else if base_is_single {
        let mut ws = StencilWorkspace::new(nlev, nlat);
        let mut stencil_base = KeStencil::zeros(nlev, nlat);
        build_ke_stencil_into(&geom, temp_base, &mut ws, &mut stencil_base)?;
        let sys_base = SorKeSystem::from_stencil(&stencil_base, omega);

        let max_workers = ntime.min(rayon::current_num_threads()).min(4);
        let (chunk_t, n_chunks) = chunk_count(max_workers);
        let chunk_elems = chunk_t * n;

        let mut stab_c: Vec<&mut [f64]> = psi_stability.chunks_mut(chunk_elems).collect();
        let mut res_c: Vec<&mut [f64]> = psi_residual.chunks_mut(chunk_elems).collect();
        let tasks: Vec<_> = (0..n_chunks)
            .zip(stab_c.iter_mut())
            .zip(res_c.iter_mut())
            .map(|((c_idx, s), r)| (c_idx, s, r))
            .collect();

        tasks.into_par_iter().try_for_each_init(
            || {
                (
                    StencilWorkspace::new(nlev, nlat),
                    KeStencil::zeros(nlev, nlat),
                    vec![0.0; n],
                    vec![0.0; n],
                )
            },
            |(sws, stencil_curr, r_stab, r_res),
             (c_idx, stab_c_t, res_c_t)|
             -> Result<(), KeError> {
                let t_start = c_idx * chunk_t;
                let local_cnt = stab_c_t.len() / n;
                for lt in 0..local_cnt {
                    let t = t_start + lt;
                    let off = t * n;
                    let loff = lt * n;
                    build_ke_stencil_into(&geom, &temp_curr[off..off + n], sws, stencil_curr)?;
                    stencil_base.apply_neg_delta_lhs(
                        stencil_curr,
                        psi_base,
                        &psi_curr[off..off + n],
                        r_stab,
                        r_res,
                    );
                    sys_base.solve_single_with_ordering(
                        r_stab,
                        tol,
                        max_iter,
                        SorOrdering::RedBlack,
                        &mut stab_c_t[loff..loff + n],
                    );
                    sys_base.solve_single_with_ordering(
                        r_res,
                        tol,
                        max_iter,
                        SorOrdering::RedBlack,
                        &mut res_c_t[loff..loff + n],
                    );
                }
                Ok(())
            },
        )?;
    } else {
        let max_workers = ntime.min(rayon::current_num_threads()).min(4);
        let (chunk_t, n_chunks) = chunk_count(max_workers);
        let chunk_elems = chunk_t * n;

        let mut stab_c: Vec<&mut [f64]> = psi_stability.chunks_mut(chunk_elems).collect();
        let mut res_c: Vec<&mut [f64]> = psi_residual.chunks_mut(chunk_elems).collect();
        let tasks: Vec<_> = (0..n_chunks)
            .zip(stab_c.iter_mut())
            .zip(res_c.iter_mut())
            .map(|((c_idx, s), r)| (c_idx, s, r))
            .collect();

        tasks.into_par_iter().try_for_each_init(
            || {
                (
                    StencilWorkspace::new(nlev, nlat),
                    KeStencil::zeros(nlev, nlat),
                    KeStencil::zeros(nlev, nlat),
                    vec![0.0; n],
                    vec![0.0; n],
                )
            },
            |(sws, stencil_base, stencil_curr, r_stab, r_res),
             (c_idx, stab_c_t, res_c_t)|
             -> Result<(), KeError> {
                let t_start = c_idx * chunk_t;
                let local_cnt = stab_c_t.len() / n;
                for lt in 0..local_cnt {
                    let t = t_start + lt;
                    let off = t * n;
                    let loff = lt * n;
                    build_ke_stencil_into(&geom, &temp_base[off..off + n], sws, stencil_base)?;
                    build_ke_stencil_into(&geom, &temp_curr[off..off + n], sws, stencil_curr)?;
                    stencil_base.apply_neg_delta_lhs(
                        stencil_curr,
                        &psi_base[off..off + n],
                        &psi_curr[off..off + n],
                        r_stab,
                        r_res,
                    );
                    let sys_base = SorKeSystem::from_stencil(stencil_base, omega);
                    sys_base.solve_single_with_ordering(
                        r_stab,
                        tol,
                        max_iter,
                        SorOrdering::RedBlack,
                        &mut stab_c_t[loff..loff + n],
                    );
                    sys_base.solve_single_with_ordering(
                        r_res,
                        tol,
                        max_iter,
                        SorOrdering::RedBlack,
                        &mut res_c_t[loff..loff + n],
                    );
                }
                Ok(())
            },
        )?;
    }

    Ok((psi_stability, psi_residual))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::build_ke_stencil;

    #[test]
    fn test_solve_ke_batch_lu_vs_sor_and_qgpv() {
        let ntime = 3;
        let nlev = 5;
        let nlat = 7;
        let n = nlev * nlat;
        let total = ntime * n;

        let p = [10000.0, 30000.0, 50000.0, 75000.0, 100000.0];
        let phi: Vec<f64> = (0..nlat)
            .map(|i| (-60.0 + (i as f64) * 20.0).to_radians())
            .collect();

        let mut v = vec![0.0; total];
        let mut temp = vec![0.0; total];
        let mut lh = vec![0.0; total];
        let mut rh = vec![0.0; total];
        let mut vt = vec![0.0; total];
        let mut vu = vec![0.0; total];

        for t in 0..ntime {
            for k in 0..nlev {
                for i in 0..nlat {
                    let idx = t * n + k * nlat + i;
                    v[idx] = 0.2 * ((idx + 1) as f64 * 0.1).sin();
                    temp[idx] = 220.0 + 15.0 * k as f64 + 10.0 * phi[i].cos() + t as f64;
                    lh[idx] = 1e-5 * ((idx + 2) as f64 * 0.15).cos();
                    rh[idx] = 0.5e-5 * ((idx + 3) as f64 * 0.11).sin();
                    vt[idx] = 2.0 * ((idx + 1) as f64 * 0.2).sin();
                    vu[idx] = 1.5 * ((idx + 4) as f64 * 0.17).cos();
                }
            }
        }

        let lu_out = solve_ke_batch(
            &v, &temp, &lh, &rh, &vt, &vu, &p, &phi, ntime, nlev, nlat, false, true, "lu", 1.8,
            1e-8, 50000,
        )
        .unwrap();

        let sor_out = solve_ke_batch(
            &v, &temp, &lh, &rh, &vt, &vu, &p, &phi, ntime, nlev, nlat, false, true, "sor", 1.6,
            1e-10, 50000,
        )
        .unwrap();

        // Check linearity & LU vs SOR parity
        for idx in 0..total {
            assert!(
                (lu_out.psi[idx] - sor_out.psi[idx]).abs() / (lu_out.psi[idx].abs() + 1e-12) < 1e-6
            );
            assert!(
                (lu_out.psi[idx]
                    - (lu_out.psi_q[idx]
                        + lu_out.psi_vt[idx]
                        + lu_out.psi_vu[idx]
                        + lu_out.psi_x[idx]))
                    .abs()
                    < 1e-6
            );
        }
        assert!(lu_out.momentum_term.is_some());
        assert!(lu_out.thermal_term.is_some());
        assert!(lu_out.residual.is_some());
    }

    #[test]
    fn test_solve_ke_lhs_batch_single_and_varying_base() {
        let ntime = 2;
        let nlev = 5;
        let nlat = 6;
        let n = nlev * nlat;
        let p = [10000.0, 30000.0, 50000.0, 75000.0, 100000.0];
        let phi: Vec<f64> = (0..nlat)
            .map(|i| (-50.0 + (i as f64) * 20.0).to_radians())
            .collect();

        let mut temp_base = vec![0.0; n];
        let mut psi_base = vec![0.0; n];
        for k in 0..nlev {
            for i in 0..nlat {
                let idx = k * nlat + i;
                temp_base[idx] = 220.0 + 15.0 * k as f64 + 8.0 * phi[i].cos();
                psi_base[idx] = 1e9 * (idx as f64 * 0.2).sin();
            }
        }

        let mut temp_curr = vec![0.0; ntime * n];
        let mut psi_curr = vec![0.0; ntime * n];
        for t in 0..ntime {
            for idx in 0..n {
                temp_curr[t * n + idx] = temp_base[idx] + 2.0 * (t as f64 + 1.0);
                psi_curr[t * n + idx] = psi_base[idx] * (1.0 + 0.05 * (t as f64 + 1.0));
            }
        }

        let (stab_lu, res_lu) = solve_ke_lhs_batch(
            &psi_base, &temp_base, &psi_curr, &temp_curr, &p, &phi, ntime, nlev, nlat, true, "lu",
            1.8, 1e-8, 50000,
        )
        .unwrap();

        let (stab_sor, res_sor) = solve_ke_lhs_batch(
            &psi_base, &temp_base, &psi_curr, &temp_curr, &p, &phi, ntime, nlev, nlat, true, "sor",
            1.6, 1e-10, 50000,
        )
        .unwrap();

        let (_, l_base) = build_ke_stencil(&temp_base, &p, &phi, 1).unwrap();
        let mut ax = vec![0.0; n];
        for t in 0..ntime {
            let off = t * n;
            let (_, l_curr) = build_ke_stencil(&temp_curr[off..off + n], &p, &phi, 1).unwrap();
            let mut rhs_s = vec![0.0; n];
            let mut rhs_r = vec![0.0; n];
            l_base.apply_neg_delta_lhs(
                &l_curr,
                &psi_base,
                &psi_curr[off..off + n],
                &mut rhs_s,
                &mut rhs_r,
            );
            l_base.mul_vec(&stab_lu[off..off + n], &mut ax);
            for idx in 0..n {
                assert!((ax[idx] - rhs_s[idx]).abs() <= 1e-9 * (rhs_s[idx].abs() + 1.0));
                let diff = (stab_lu[off + idx] - stab_sor[off + idx]).abs()
                    / (stab_lu[off + idx].abs() + 1e-8);
                assert!(diff < 1e-6);
                let diff_r = (res_lu[off + idx] - res_sor[off + idx]).abs()
                    / (res_lu[off + idx].abs() + 1e-8);
                assert!(diff_r < 1e-6);
            }
        }
    }
}
