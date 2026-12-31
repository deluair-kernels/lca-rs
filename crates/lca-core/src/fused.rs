//! Cache-blocked, bounds-check-free fused single-pass E + next-M Gaussian EM kernels.
use super::*;

impl<'a> Engine<'a> {
    /// Single-pass fused E + next-M Gaussian EM using rayon's persistent thread pool,
    /// bounds-check-free zipped iterators, packed lower-triangular `L^{-1}`, and the exact
    /// centered ANOVA scatter identity (Total SS - Between SS for EEI/EEE).
    pub(crate) fn run_normal_complete_fused(
        mut self,
        values: &[f64],
        cov: Cov,
        o: Options,
        external_init: Option<&[f64]>,
        validate_ext: bool,
    ) -> std::result::Result<Fit, &'static str> {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n = self.s.n;
        let n_eff = self.s.n_eff;
        let obs_w = self.s.weights.as_deref();
        let shared = cov.shared();
        let full = cov.full();
        let half_d_ln_tau = 0.5 * d as f64 * std::f64::consts::TAU.ln();
        let tri = d * (d + 1) / 2;

        let single_thread = std::env::var("LCA_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            == Some(1);
        let use_par = self.parallel_rows && !single_thread && n >= 4_096;
        let chunk_rows = if use_par {
            (n / (rayon::current_num_threads() * 4)).clamp(512, 1_024)
        } else {
            n
        };

        // Iteration 1 M-step (fused with responsibility validation when validate_ext is true)
        let init_post = external_init.unwrap_or(&self.f.posterior);
        let (init_mass, init_sum_x) = if use_par {
            values
                .par_chunks(chunk_rows * d)
                .zip(init_post.par_chunks(chunk_rows * k))
                .enumerate()
                .map(|(ci, (vc, pc))| {
                    let base = ci * chunk_rows;
                    let w_slice = obs_w.map(|ws| &ws[base..(base + vc.len() / d)]);
                    let mut m = vec![0.0; k];
                    let mut sx = vec![0.0; k * d];
                    for (i, (x, r)) in vc.chunks_exact(d).zip(pc.chunks_exact(k)).enumerate() {
                        if validate_ext {
                            let mut s_r = 0.0;
                            for &v in r {
                                if !v.is_finite() || v < 0.0 {
                                    return Err("invalid initial responsibilities");
                                }
                                s_r += v;
                            }
                            if (s_r - 1.0).abs() > 1e-9 {
                                return Err("invalid initial responsibilities");
                            }
                        }
                        let wi = w_slice.map_or(1.0, |ws| ws[i]);
                        for ((mh, sx_h), &rv) in m.iter_mut().zip(sx.chunks_exact_mut(d)).zip(r) {
                            let wr = wi * rv;
                            *mh += wr;
                            for (dst, &xj) in sx_h.iter_mut().zip(x) {
                                *dst = wr.mul_add(xj, *dst);
                            }
                        }
                    }
                    Ok((m, sx))
                })
                .try_reduce(
                    || (vec![0.0; k], vec![0.0; k * d]),
                    |(mut m1, mut s1), (m2, s2)| {
                        for (a, b) in m1.iter_mut().zip(m2) {
                            *a += b;
                        }
                        for (a, b) in s1.iter_mut().zip(s2) {
                            *a += b;
                        }
                        Ok((m1, s1))
                    },
                )?
        } else {
            let mut m = vec![0.0; k];
            let mut sx = vec![0.0; k * d];
            for (i, (x, r)) in values
                .chunks_exact(d)
                .zip(init_post.chunks_exact(k))
                .enumerate()
            {
                if validate_ext {
                    let mut s_r = 0.0;
                    for &v in r {
                        if !v.is_finite() || v < 0.0 {
                            return Err("invalid initial responsibilities");
                        }
                        s_r += v;
                    }
                    if (s_r - 1.0).abs() > 1e-9 {
                        return Err("invalid initial responsibilities");
                    }
                }
                let wi = obs_w.map_or(1.0, |ws| ws[i]);
                for ((mh, sx_h), &rv) in m.iter_mut().zip(sx.chunks_exact_mut(d)).zip(r) {
                    let wr = wi * rv;
                    *mh += wr;
                    for (dst, &xj) in sx_h.iter_mut().zip(x) {
                        *dst = wr.mul_add(xj, *dst);
                    }
                }
            }
            (m, sx)
        };

        // Exact global sample mean `shift` from iter-1 sums (zero extra pass)
        let mut shift = vec![0.0; d];
        for h in 0..k {
            if init_mass[h] < 1e-10 {
                return Err("degenerate start");
            }
            for (sj, &val) in shift.iter_mut().zip(&init_sum_x[h * d..(h + 1) * d]) {
                *sj += val;
            }
        }
        let inv_n_eff = 1.0 / n_eff;
        for s_j in &mut shift {
            *s_j *= inv_n_eff;
        }

        let ss_len = if shared {
            if full { tri } else { d }
        } else if full {
            k * tri
        } else {
            k * d
        };

        let init_ss = {
            let acc_chunk = |vc: &[f64], pc: &[f64], w_slice: Option<&[f64]>| -> Vec<f64> {
                let mut acc = vec![0.0; ss_len];
                let mut dx = [0.0; 16];
                let mut dx_dyn = if d > 16 { vec![0.0; d] } else { Vec::new() };
                for (i, (x, r)) in vc.chunks_exact(d).zip(pc.chunks_exact(k)).enumerate() {
                    let wi = w_slice.map_or(1.0, |ws| ws[i]);
                    let dxs: &mut [f64] = if d <= 16 { &mut dx[..d] } else { &mut dx_dyn };
                    for ((dj, &xj), &sj) in dxs.iter_mut().zip(x).zip(&shift) {
                        *dj = xj - sj;
                    }
                    if shared {
                        if !full {
                            for (a, &dj) in acc.iter_mut().zip(dxs.iter()) {
                                *a = (dj * dj).mul_add(wi, *a);
                            }
                        } else {
                            let mut idx = 0;
                            for a in 0..d {
                                let wa = wi * dxs[a];
                                for &dxb in &dxs[..=a] {
                                    acc[idx] = wa.mul_add(dxb, acc[idx]);
                                    idx += 1;
                                }
                            }
                        }
                    } else if !full {
                        for (dst, &rv) in acc.chunks_exact_mut(d).zip(r) {
                            let wr = wi * rv;
                            for (a, &dj) in dst.iter_mut().zip(dxs.iter()) {
                                *a = (dj * dj).mul_add(wr, *a);
                            }
                        }
                    } else {
                        for (dst, &rv) in acc.chunks_exact_mut(tri).zip(r) {
                            let wr = wi * rv;
                            let mut idx = 0;
                            for a in 0..d {
                                let wra = wr * dxs[a];
                                for &dxb in &dxs[..=a] {
                                    dst[idx] = wra.mul_add(dxb, dst[idx]);
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
                acc
            };
            if use_par {
                values
                    .par_chunks(chunk_rows * d)
                    .zip(init_post.par_chunks(chunk_rows * k))
                    .enumerate()
                    .map(|(ci, (vc, pc))| {
                        let base = ci * chunk_rows;
                        let w_slice = obs_w.map(|ws| &ws[base..(base + vc.len() / d)]);
                        acc_chunk(vc, pc, w_slice)
                    })
                    .reduce(
                        || vec![0.0; ss_len],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                            a
                        },
                    )
            } else {
                acc_chunk(values, init_post, obs_w)
            }
        };

        let total_ss = if shared { init_ss.clone() } else { Vec::new() };
        let mut cur_mass = init_mass;
        let mut cur_sum_dx = init_sum_x;
        for (sx_h, &mh) in cur_sum_dx.chunks_exact_mut(d).zip(&cur_mass) {
            for (v, &sj) in sx_h.iter_mut().zip(&shift) {
                *v -= mh * sj;
            }
        }
        let mut cur_ss = init_ss;

        #[allow(clippy::too_many_arguments)]
        let update_params = |mass: &[f64],
                             sum_dx: &[f64],
                             ss: &[f64],
                             weights_out: &mut [f64],
                             means_out: &mut [f64],
                             cov_out: &mut [f64],
                             inv_var_out: &mut [f64],
                             chol_out: &mut [f64],
                             inv_chol_out: &mut [f64],
                             const_out: &mut [f64]|
         -> bool {
            let mut dmu = vec![0.0; k * d];
            for h in 0..k {
                if mass[h] < 1e-10 {
                    return false;
                }
                weights_out[h] = mass[h] * inv_n_eff;
                let inv_m = 1.0 / mass[h];
                for j in 0..d {
                    let dm = sum_dx[h * d + j] * inv_m;
                    dmu[h * d + j] = dm;
                    means_out[h * d + j] = shift[j] + dm;
                }
            }
            cov_out.fill(0.0);
            if !full {
                if shared {
                    let mut logdet = 0.0;
                    for j in 0..d {
                        let mut between = 0.0;
                        for h in 0..k {
                            let dm = dmu[h * d + j];
                            between = (dm * dm).mul_add(mass[h], between);
                        }
                        let v = (total_ss[j] - between).max(0.0) * inv_n_eff + o.ridge;
                        if !v.is_finite() || v <= 0.0 {
                            return false;
                        }
                        cov_out[j * d + j] = v;
                        inv_var_out[j] = 1.0 / v;
                        logdet += v.ln();
                    }
                    for h in 0..k {
                        const_out[h] = weights_out[h].ln() - half_d_ln_tau - 0.5 * logdet;
                    }
                } else {
                    for h in 0..k {
                        let inv_m = 1.0 / mass[h];
                        let mut logdet = 0.0;
                        for j in 0..d {
                            let dm = dmu[h * d + j];
                            let v = (ss[h * d + j] * inv_m - dm * dm).max(0.0) + o.ridge;
                            if !v.is_finite() || v <= 0.0 {
                                return false;
                            }
                            cov_out[h * d * d + j * d + j] = v;
                            inv_var_out[h * d + j] = 1.0 / v;
                            logdet += v.ln();
                        }
                        const_out[h] = weights_out[h].ln() - half_d_ln_tau - 0.5 * logdet;
                    }
                }
            } else if shared {
                let mut idx = 0;
                for a in 0..d {
                    for b in 0..=a {
                        let mut between = 0.0;
                        for h in 0..k {
                            between = (dmu[h * d + a] * dmu[h * d + b]).mul_add(mass[h], between);
                        }
                        let v = (total_ss[idx] - between) * inv_n_eff;
                        cov_out[a * d + b] = v;
                        cov_out[b * d + a] = v;
                        idx += 1;
                    }
                    cov_out[a * d + a] += o.ridge;
                }
                if !cholesky_and_inv(
                    &cov_out[..d * d],
                    d,
                    &mut chol_out[..d * d],
                    &mut inv_chol_out[..d * d],
                ) {
                    return false;
                }
                let logdet: f64 = (0..d).map(|i| chol_out[i * d + i].ln()).sum();
                for h in 0..k {
                    const_out[h] = weights_out[h].ln() - half_d_ln_tau - logdet;
                }
            } else {
                for h in 0..k {
                    let inv_m = 1.0 / mass[h];
                    let a_mat = &mut cov_out[h * d * d..(h + 1) * d * d];
                    let mut idx = 0;
                    for a in 0..d {
                        for b in 0..=a {
                            let v = ss[h * tri + idx] * inv_m - dmu[h * d + a] * dmu[h * d + b];
                            a_mat[a * d + b] = v;
                            a_mat[b * d + a] = v;
                            idx += 1;
                        }
                        a_mat[a * d + a] += o.ridge;
                    }
                    let ch = &mut chol_out[h * d * d..(h + 1) * d * d];
                    let ic = &mut inv_chol_out[h * d * d..(h + 1) * d * d];
                    if !cholesky_and_inv(a_mat, d, ch, ic) {
                        return false;
                    }
                    let logdet: f64 = (0..d).map(|i| ch[i * d + i].ln()).sum();
                    const_out[h] = weights_out[h].ln() - half_d_ln_tau - logdet;
                }
            }
            true
        };

        let next_ss_len = if shared {
            0
        } else if full {
            k * tri
        } else {
            k * d
        };

        let blocks = if shared { 1 } else { k };
        let mut packed_ic = vec![0.0; blocks * tri];

        for iter in 1..=o.iterations {
            if !update_params(
                &cur_mass,
                &cur_sum_dx,
                &cur_ss,
                &mut self.f.weights,
                &mut self.f.means,
                &mut self.f.covariance,
                &mut self.inv_var,
                &mut self.chol,
                &mut self.inv_chol,
                &mut self.constant,
            ) {
                return Err("degenerate start");
            }
            if full {
                for b_idx in 0..blocks {
                    let src = &self.inv_chol[b_idx * d * d..(b_idx + 1) * d * d];
                    let dst = &mut packed_ic[b_idx * tri..(b_idx + 1) * tri];
                    let mut idx = 0;
                    for a in 0..d {
                        for b in 0..=a {
                            dst[idx] = src[a * d + b];
                            idx += 1;
                        }
                    }
                }
            }

            let need_next_m = iter < o.iterations;
            let means = &self.f.means;
            let constant = &self.constant;
            let inv_var = &self.inv_var;
            let packed_ic_ref = &packed_ic;
            let shift_ref = &shift;

            let fused_chunk = |vc: &[f64],
                               w_slice: Option<&[f64]>|
             -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
                let mut ll_sum = 0.0;
                let mut m_acc = if need_next_m {
                    vec![0.0; k]
                } else {
                    Vec::new()
                };
                let mut sx_acc = if need_next_m {
                    vec![0.0; k * d]
                } else {
                    Vec::new()
                };
                let mut ss_acc = if need_next_m {
                    vec![0.0; next_ss_len]
                } else {
                    Vec::new()
                };

                let mut r_stack = [0.0; 16];
                let mut r_dyn = if k > 16 { vec![0.0; k] } else { Vec::new() };
                let r: &mut [f64] = if k <= 16 {
                    &mut r_stack[..k]
                } else {
                    &mut r_dyn
                };
                let mut diff_stack = [0.0; 16];
                let mut diff_dyn = if d > 16 { vec![0.0; d] } else { Vec::new() };
                let diff: &mut [f64] = if d <= 16 {
                    &mut diff_stack[..d]
                } else {
                    &mut diff_dyn
                };
                let mut dx_stack = [0.0; 16];
                let mut dx_dyn = if d > 16 { vec![0.0; d] } else { Vec::new() };
                let dx: &mut [f64] = if d <= 16 {
                    &mut dx_stack[..d]
                } else {
                    &mut dx_dyn
                };
                let mut outer_stack = [0.0; 136];
                let mut outer_dyn = if !shared && full && tri > 136 {
                    vec![0.0; tri]
                } else {
                    Vec::new()
                };
                let outer: &mut [f64] = if tri <= 136 {
                    &mut outer_stack[..tri]
                } else {
                    &mut outer_dyn
                };

                for (i, x) in vc.chunks_exact(d).enumerate() {
                    let wi = w_slice.map_or(1.0, |ws| ws[i]);

                    let mut mx = f64::NEG_INFINITY;
                    if !full {
                        if shared {
                            for ((rv, &ch), mu_h) in
                                r.iter_mut().zip(constant.iter()).zip(means.chunks_exact(d))
                            {
                                let mut q = 0.0;
                                for ((&xj, &mj), &ivj) in x.iter().zip(mu_h).zip(inv_var.iter()) {
                                    let dj = xj - mj;
                                    q = (dj * dj).mul_add(ivj, q);
                                }
                                let lv = ch - 0.5 * q;
                                *rv = lv;
                                if lv > mx {
                                    mx = lv;
                                }
                            }
                        } else {
                            for (((rv, &ch), mu_h), iv_h) in r
                                .iter_mut()
                                .zip(constant.iter())
                                .zip(means.chunks_exact(d))
                                .zip(inv_var.chunks_exact(d))
                            {
                                let mut q = 0.0;
                                for ((&xj, &mj), &ivj) in x.iter().zip(mu_h).zip(iv_h) {
                                    let dj = xj - mj;
                                    q = (dj * dj).mul_add(ivj, q);
                                }
                                let lv = ch - 0.5 * q;
                                *rv = lv;
                                if lv > mx {
                                    mx = lv;
                                }
                            }
                        }
                    } else {
                        for (h, ((rv, &ch), mu_h)) in r
                            .iter_mut()
                            .zip(constant.iter())
                            .zip(means.chunks_exact(d))
                            .enumerate()
                        {
                            let ic = if shared {
                                &packed_ic_ref[..tri]
                            } else {
                                &packed_ic_ref[h * tri..(h + 1) * tri]
                            };
                            for (dj, (&xj, &mj)) in diff.iter_mut().zip(x.iter().zip(mu_h)) {
                                *dj = xj - mj;
                            }
                            let mut q = 0.0;
                            let mut idx = 0;
                            for a in 0..d {
                                let row_len = a + 1;
                                let mut z = 0.0;
                                for (&ic_v, &db) in
                                    ic[idx..idx + row_len].iter().zip(&diff[..row_len])
                                {
                                    z = ic_v.mul_add(db, z);
                                }
                                idx += row_len;
                                q = z.mul_add(z, q);
                            }
                            let lv = ch - 0.5 * q;
                            *rv = lv;
                            if lv > mx {
                                mx = lv;
                            }
                        }
                    }
                    let mut z = 0.0;
                    for rv in r.iter_mut() {
                        *rv = (*rv - mx).exp();
                        z += *rv;
                    }
                    ll_sum += wi * (mx + z.ln());
                    if need_next_m {
                        let inv_z = wi / z;
                        for (dj, (&xj, &sj)) in dx.iter_mut().zip(x.iter().zip(shift_ref)) {
                            *dj = xj - sj;
                        }
                        if shared {
                            for ((mh, dst_x), &rv) in m_acc
                                .iter_mut()
                                .zip(sx_acc.chunks_exact_mut(d))
                                .zip(r.iter())
                            {
                                let wr = rv * inv_z;
                                *mh += wr;
                                for (a, &dxj) in dst_x.iter_mut().zip(dx.iter()) {
                                    *a = wr.mul_add(dxj, *a);
                                }
                            }
                        } else if !full {
                            for (((mh, dst_x), dst_s), &rv) in m_acc
                                .iter_mut()
                                .zip(sx_acc.chunks_exact_mut(d))
                                .zip(ss_acc.chunks_exact_mut(d))
                                .zip(r.iter())
                            {
                                let wr = rv * inv_z;
                                *mh += wr;
                                for ((ax, as2), &dxj) in
                                    dst_x.iter_mut().zip(dst_s.iter_mut()).zip(dx.iter())
                                {
                                    *ax = wr.mul_add(dxj, *ax);
                                    *as2 = (dxj * dxj).mul_add(wr, *as2);
                                }
                            }
                        } else {
                            let mut out_iter = outer.iter_mut();
                            for a in 0..d {
                                let dxa = dx[a];
                                for &dxb in &dx[..=a] {
                                    if let Some(slot) = out_iter.next() {
                                        *slot = dxa * dxb;
                                    }
                                }
                            }
                            for (((mh, dst_x), dst_s), &rv) in m_acc
                                .iter_mut()
                                .zip(sx_acc.chunks_exact_mut(d))
                                .zip(ss_acc.chunks_exact_mut(tri))
                                .zip(r.iter())
                            {
                                let wr = rv * inv_z;
                                *mh += wr;
                                for (ax, &dxj) in dst_x.iter_mut().zip(dx.iter()) {
                                    *ax = wr.mul_add(dxj, *ax);
                                }
                                for (as2, &ov) in dst_s.iter_mut().zip(outer.iter()) {
                                    *as2 = wr.mul_add(ov, *as2);
                                }
                            }
                        }
                    }
                }
                (ll_sum, m_acc, sx_acc, ss_acc)
            };

            let (ll, next_m, next_sx, next_ss) = if use_par {
                values
                    .par_chunks(chunk_rows * d)
                    .enumerate()
                    .map(|(ci, vc)| {
                        let base = ci * chunk_rows;
                        let w_slice = obs_w.map(|ws| &ws[base..(base + vc.len() / d)]);
                        fused_chunk(vc, w_slice)
                    })
                    .reduce(
                        || {
                            (
                                0.0,
                                if need_next_m {
                                    vec![0.0; k]
                                } else {
                                    Vec::new()
                                },
                                if need_next_m {
                                    vec![0.0; k * d]
                                } else {
                                    Vec::new()
                                },
                                if need_next_m {
                                    vec![0.0; next_ss_len]
                                } else {
                                    Vec::new()
                                },
                            )
                        },
                        |(l1, mut m1, mut x1, mut s1), (l2, m2, x2, s2)| {
                            for (a, b) in m1.iter_mut().zip(m2) {
                                *a += b;
                            }
                            for (a, b) in x1.iter_mut().zip(x2) {
                                *a += b;
                            }
                            for (a, b) in s1.iter_mut().zip(s2) {
                                *a += b;
                            }
                            (l1 + l2, m1, x1, s1)
                        },
                    )
            } else {
                fused_chunk(values, obs_w)
            };

            if !ll.is_finite() {
                return Err("degenerate start");
            }
            self.f.converged = (ll - self.f.loglik).abs() <= o.tol * (1.0 + ll.abs());
            self.f.loglik = ll;
            self.f.iterations = iter;
            if self.f.converged || !need_next_m {
                break;
            }
            cur_mass = next_m;
            cur_sum_dx = next_sx;
            cur_ss = next_ss;
        }

        // Single final pass: write posterior AND compute classification entropy & AvePP simultaneously
        let means = &self.f.means;
        let constant = &self.constant;
        let inv_var = &self.inv_var;
        let packed_ic_ref = &packed_ic;
        let eval_post_chunk =
            |vc: &[f64], pc: &mut [f64], w_slice: Option<&[f64]>| -> (f64, Vec<f64>, Vec<f64>) {
                let mut neg_ent = 0.0;
                let mut avepp = vec![0.0; k * k];
                let mut mode_mass = vec![0.0; k];
                let mut diff_stack = [0.0; 16];
                let mut diff_dyn = if d > 16 { vec![0.0; d] } else { Vec::new() };
                for (i, (x, r)) in vc.chunks_exact(d).zip(pc.chunks_exact_mut(k)).enumerate() {
                    let wi = w_slice.map_or(1.0, |ws| ws[i]);
                    let diff: &mut [f64] = if d <= 16 {
                        &mut diff_stack[..d]
                    } else {
                        &mut diff_dyn
                    };
                    let mut mx = f64::NEG_INFINITY;
                    if !full {
                        for (h, ((rv, &ch), mu_h)) in r
                            .iter_mut()
                            .zip(constant.iter())
                            .zip(means.chunks_exact(d))
                            .enumerate()
                        {
                            let iv_h = if shared {
                                &inv_var[0..d]
                            } else {
                                &inv_var[h * d..(h + 1) * d]
                            };
                            let mut q = 0.0;
                            for ((&xj, &mj), &ivj) in x.iter().zip(mu_h).zip(iv_h) {
                                let dj = xj - mj;
                                q = (dj * dj).mul_add(ivj, q);
                            }
                            let lv = ch - 0.5 * q;
                            *rv = lv;
                            if lv > mx {
                                mx = lv;
                            }
                        }
                    } else {
                        for (h, ((rv, &ch), mu_h)) in r
                            .iter_mut()
                            .zip(constant.iter())
                            .zip(means.chunks_exact(d))
                            .enumerate()
                        {
                            let ic = if shared {
                                &packed_ic_ref[..tri]
                            } else {
                                &packed_ic_ref[h * tri..(h + 1) * tri]
                            };
                            for (dj, (&xj, &mj)) in diff.iter_mut().zip(x.iter().zip(mu_h)) {
                                *dj = xj - mj;
                            }
                            let mut q = 0.0;
                            let mut idx = 0;
                            for a in 0..d {
                                let row_len = a + 1;
                                let mut z = 0.0;
                                for (&ic_v, &db) in
                                    ic[idx..idx + row_len].iter().zip(&diff[..row_len])
                                {
                                    z = ic_v.mul_add(db, z);
                                }
                                idx += row_len;
                                q = z.mul_add(z, q);
                            }
                            let lv = ch - 0.5 * q;
                            *rv = lv;
                            if lv > mx {
                                mx = lv;
                            }
                        }
                    }
                    let mut z = 0.0;
                    for rv in r.iter_mut() {
                        *rv = (*rv - mx).exp();
                        z += *rv;
                    }
                    let inv_z = 1.0 / z;
                    let mut mode = 0;
                    let mut best_p = -1.0;
                    for (h, rv) in r.iter_mut().enumerate() {
                        *rv *= inv_z;
                        let p = *rv;
                        if p > best_p {
                            best_p = p;
                            mode = h;
                        }
                        if p > 0.0 {
                            neg_ent -= wi * p * p.ln();
                        }
                    }
                    mode_mass[mode] += wi;
                    for (a_slot, &p) in avepp[mode * k..(mode + 1) * k].iter_mut().zip(r.iter()) {
                        *a_slot += wi * p;
                    }
                }
                (neg_ent, avepp, mode_mass)
            };

        let (neg_ent, mut avepp, mode_mass) = if use_par {
            values
                .par_chunks(chunk_rows * d)
                .zip(self.f.posterior.par_chunks_mut(chunk_rows * k))
                .enumerate()
                .map(|(ci, (vc, pc))| {
                    let base = ci * chunk_rows;
                    let w_slice = obs_w.map(|ws| &ws[base..(base + vc.len() / d)]);
                    eval_post_chunk(vc, pc, w_slice)
                })
                .reduce(
                    || (0.0, vec![0.0; k * k], vec![0.0; k]),
                    |(e1, mut a1, mut m1), (e2, a2, m2)| {
                        for (x, y) in a1.iter_mut().zip(a2) {
                            *x += y;
                        }
                        for (x, y) in m1.iter_mut().zip(m2) {
                            *x += y;
                        }
                        (e1 + e2, a1, m1)
                    },
                )
        } else {
            eval_post_chunk(values, &mut self.f.posterior, obs_w)
        };

        for a in 0..k {
            if mode_mass[a] > 0.0 {
                let inv = 1.0 / mode_mass[a];
                for h in 0..k {
                    avepp[a * k + h] *= inv;
                }
            }
        }
        finalize_fit_scalars(&mut self.f, self.s, neg_ent, avepp);
        Ok(self.f)
    }
}
