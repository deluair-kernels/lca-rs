//! Adjacent-K model comparisons: LR, Vuong-Lo-Mendell-Rubin (VLMR), Adjusted LMR-LRT
//! with analytical score vectors, and parallel parametric Bootstrap LRT (BLRT).
use super::*;

fn draw(r: &mut StdRng, p: impl Iterator<Item = f64>) -> usize {
    let mut u = r.random::<f64>();
    let mut last = 0;
    for (i, w) in p.enumerate() {
        last = i;
        u -= w;
        if u <= 0.0 {
            break;
        }
    }
    last
}

/// Simulate a parametric bootstrap dataset from `f`, preserving missingness mask and weights.
fn simulate(s: &Sample, f: &Fit, r: &mut StdRng) -> Sample {
    let mut out = s.clone();
    let k = f.weights.len();
    let d = s.d;
    match &mut out.data {
        Data::Cat { codes, offset, .. } => {
            for x in codes.chunks_exact_mut(d) {
                let h = draw(r, f.weights.iter().copied());
                for (j, a) in x.iter_mut().enumerate() {
                    if *a != MISSING_CODE {
                        *a = offset[j]
                            + draw(
                                r,
                                (offset[j]..offset[j + 1]).map(|l| f.probabilities[l * k + h]),
                            );
                    }
                }
            }
            out.patterns = Patterns::group(codes, d, out.weights.as_deref());
        }
        Data::Normal { values, cov, .. } => {
            let blocks = if cov.shared() { 1 } else { k };
            let mut chols = vec![0.0; blocks * d * d];
            let mut inv_dummy = vec![0.0; d * d];
            for b in 0..blocks {
                let a = &f.covariance[b * d * d..(b + 1) * d * d];
                let ch = &mut chols[b * d * d..(b + 1) * d * d];
                let _ = cholesky_and_inv(a, d, ch, &mut inv_dummy);
            }
            let mut z = vec![0.0; d];
            for x in values.chunks_exact_mut(d) {
                let h = draw(r, f.weights.iter().copied());
                let b = if cov.shared() { 0 } else { h * d * d };
                for zi in &mut z {
                    *zi = r.sample::<f64, _>(StandardNormal);
                }
                for (i, v) in x.iter_mut().enumerate() {
                    if !v.is_nan() {
                        *v = f.means[h * d + i]
                            + (0..=i).map(|j| chols[b + i * d + j] * z[j]).sum::<f64>();
                    }
                }
            }
        }
    }
    out
}

/// Perturb free parameter coordinate `j` by `t` on a parameter vector inside `Engine`.
fn perturb(e: &mut Engine, mut j: usize, t: f64) {
    let f = &mut e.f;
    let k = f.weights.len();
    let d = e.s.d;
    if j < k - 1 {
        f.weights[j] += t;
        f.weights[k - 1] -= t;
        return;
    }
    j -= k - 1;
    match &e.s.data {
        Data::Cat { offset, .. } => {
            for pair in offset.windows(2) {
                let count = (pair[1] - pair[0] - 1) * k;
                if j < count {
                    f.probabilities[pair[0] * k + j] += t;
                    f.probabilities[(pair[1] - 1) * k + j % k] -= t;
                    return;
                }
                j -= count;
            }
        }
        Data::Normal { cov, .. } => {
            if j < k * d {
                f.means[j] += t;
                return;
            }
            j -= k * d;
            for a in f.covariance.chunks_exact_mut(d * d) {
                for i in 0..d {
                    for l in (if cov.full() { 0 } else { i })..=i {
                        if j == 0 {
                            a[i * d + l] += t;
                            if l != i {
                                a[l * d + i] += t;
                            }
                            return;
                        }
                        j -= 1;
                    }
                }
            }
        }
    }
}

/// Evaluate analytical per-row score matrix `(rows x p_total)` and weighted score sum `VecD(p_total)`.
/// For complete/grouped LCA, rows correspond to unique patterns weighted by `counts`.
fn analytical_scores(
    s: &Sample,
    f: &Fit,
    active_cols: &[usize],
) -> Option<(Mat<f64>, VecD<f64>, Vec<f64>)> {
    let k = f.weights.len();
    let d = s.d;
    let p_total = f.parameters;
    let p_act = active_cols.len();

    let mut e = Engine::new(s, k, s.patterns.is_some(), false);
    e.f.weights.copy_from_slice(&f.weights);
    e.f.probabilities.copy_from_slice(&f.probabilities);
    e.f.means.copy_from_slice(&f.means);
    e.f.covariance.copy_from_slice(&f.covariance);
    let ll = e.expect();
    if !ll.is_finite() {
        return None;
    }

    match &s.data {
        Data::Cat {
            codes,
            offset,
            has_missing: _,
        } => {
            let (row_codes, row_w, rows) = match &s.patterns {
                Some(pat) => (pat.codes.as_slice(), pat.counts.clone(), pat.counts.len()),
                None => (
                    codes.as_slice(),
                    s.weights.clone().unwrap_or_else(|| vec![1.0; s.n]),
                    s.n,
                ),
            };
            let mut full_row = vec![0.0; p_total];
            let mut scores = Mat::<f64>::zeros(rows, p_act);
            let mut sum_s = VecD::<f64>::zeros(p_act);

            for (row_idx, (x, r)) in row_codes
                .chunks_exact(d)
                .zip(e.f.posterior[..rows * k].chunks_exact(k))
                .enumerate()
            {
                full_row.fill(0.0);
                // Mixing weights
                for h in 0..k - 1 {
                    full_row[h] = r[h] / f.weights[h] - r[k - 1] / f.weights[k - 1];
                }
                let mut col_off = k - 1;
                for (item_j, pair) in offset.windows(2).enumerate() {
                    let lo = pair[0];
                    let hi = pair[1];
                    let last_code = hi - 1;
                    let code = x[item_j];
                    let n_free = hi - lo - 1;
                    if code != MISSING_CODE {
                        if code == last_code {
                            for l in 0..n_free {
                                for h in 0..k {
                                    full_row[col_off + l * k + h] =
                                        -r[h] / f.probabilities[last_code * k + h];
                                }
                            }
                        } else {
                            let l = code - lo;
                            for h in 0..k {
                                full_row[col_off + l * k + h] =
                                    r[h] / f.probabilities[code * k + h];
                            }
                        }
                    }
                    col_off += n_free * k;
                }
                let wi = row_w[row_idx];
                for (a_idx, &orig_col) in active_cols.iter().enumerate() {
                    let v = full_row[orig_col];
                    scores[(row_idx, a_idx)] = v;
                    sum_s[a_idx] += wi * v;
                }
            }
            Some((scores, sum_s, row_w))
        }
        Data::Normal {
            values,
            cov,
            has_missing,
        } => {
            if *has_missing {
                // Fall back to clean numerical scores for incomplete Gaussian mixtures
                return None;
            }
            let n = s.n;
            let blocks = if cov.shared() { 1 } else { k };
            let mut inv_sig = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let sig = Mat::from_row_slice(d, d, &f.covariance[b * d * d..(b + 1) * d * d]);
                inv_sig.push(sig.cholesky()?.inverse());
            }
            let row_w = s.weights.clone().unwrap_or_else(|| vec![1.0; n]);
            let mut full_row = vec![0.0; p_total];
            let mut scores = Mat::<f64>::zeros(n, p_act);
            let mut sum_s = VecD::<f64>::zeros(p_act);
            let mut u_buf = vec![0.0; d];
            let mut diff = vec![0.0; d];

            for (row_idx, (x, r)) in values
                .chunks_exact(d)
                .zip(e.f.posterior.chunks_exact(k))
                .enumerate()
            {
                full_row.fill(0.0);
                for h in 0..k - 1 {
                    full_row[h] = r[h] / f.weights[h] - r[k - 1] / f.weights[k - 1];
                }
                let cov_base = k - 1 + k * d;
                let block_params = if cov.full() { d * (d + 1) / 2 } else { d };
                for h in 0..k {
                    let b_idx = if cov.shared() { 0 } else { h };
                    let inv = &inv_sig[b_idx];
                    for j in 0..d {
                        diff[j] = x[j] - f.means[h * d + j];
                    }
                    for i in 0..d {
                        let mut acc = 0.0;
                        for j in 0..d {
                            acc += inv[(i, j)] * diff[j];
                        }
                        u_buf[i] = acc;
                        full_row[k - 1 + h * d + i] = r[h] * acc;
                    }
                    let mut c_off = cov_base + b_idx * block_params;
                    for i in 0..d {
                        for l in (if cov.full() { 0 } else { i })..=i {
                            let val = if i == l {
                                0.5 * r[h] * (u_buf[i] * u_buf[i] - inv[(i, i)])
                            } else {
                                r[h] * (u_buf[i] * u_buf[l] - inv[(i, l)])
                            };
                            full_row[c_off] += val;
                            c_off += 1;
                        }
                    }
                }
                let wi = row_w[row_idx];
                for (a_idx, &orig_col) in active_cols.iter().enumerate() {
                    let v = full_row[orig_col];
                    scores[(row_idx, a_idx)] = v;
                    sum_s[a_idx] += wi * v;
                }
            }
            Some((scores, sum_s, row_w))
        }
    }
}

/// Active interior parameter indices & local perturbation scales.
fn active_coordinates(s: &Sample, f: &Fit, step: f64) -> Option<(Vec<usize>, Vec<f64>)> {
    let k = f.weights.len();
    let d = s.d;
    let p = f.parameters;
    let mut scale = vec![1.0; p];
    let mut active = Vec::with_capacity(p);

    if f.weights.iter().any(|&v| v <= 2.0 * step) {
        return None;
    }
    for j in 0..k - 1 {
        active.push(j);
    }

    match &s.data {
        Data::Cat { offset, .. } => {
            let mut col = k - 1;
            for pair in offset.windows(2) {
                let lo = pair[0];
                let hi = pair[1];
                let last_code = hi - 1;
                let n_free = hi - lo - 1;
                for l in 0..n_free {
                    for h in 0..k {
                        let p_cell = f.probabilities[(lo + l) * k + h];
                        let p_last = f.probabilities[last_code * k + h];
                        if p_cell > 2.0 * step && p_last > 2.0 * step {
                            active.push(col);
                        }
                        col += 1;
                    }
                }
            }
        }
        Data::Normal { cov, .. } => {
            let mut j = k - 1;
            for h in 0..k {
                let start = if cov.shared() { 0 } else { h * d * d };
                for i in 0..d {
                    scale[j] = f.covariance[start + i * d + i].sqrt().max(1e-6);
                    active.push(j);
                    j += 1;
                }
            }
            for a in f.covariance.chunks_exact(d * d) {
                for i in 0..d {
                    for l in (if cov.full() { 0 } else { i })..=i {
                        scale[j] = (a[i * d + i].sqrt() * a[l * d + l].sqrt()).max(1e-6);
                        active.push(j);
                        j += 1;
                    }
                }
            }
        }
    }
    if active.is_empty() {
        return None;
    }
    Some((active, scale))
}

/// Compute per-row analytical scores (scaled by sqrt(weight)) and inverse observed information `I^{-1}`.
fn information(s: &Sample, f: &Fit) -> Option<(Mat<f64>, Mat<f64>)> {
    let step = 1e-5;
    let (active, scale) = active_coordinates(s, f, step)?;
    let p_act = active.len();

    let (mut scores, _, row_w) = analytical_scores(s, f, &active)?;
    let mut info = Mat::<f64>::zeros(p_act, p_act);
    let mut f_tmp = f.clone();

    for (ai, &orig_i) in active.iter().enumerate() {
        let h_step = step * scale[orig_i];
        // +h
        f_tmp.weights.copy_from_slice(&f.weights);
        f_tmp.probabilities.copy_from_slice(&f.probabilities);
        f_tmp.means.copy_from_slice(&f.means);
        f_tmp.covariance.copy_from_slice(&f.covariance);
        let mut e_tmp = Engine::new(s, f.weights.len(), false, false);
        e_tmp.f = f_tmp.clone();
        perturb(&mut e_tmp, orig_i, h_step);
        let (_, sp, _) = analytical_scores(s, &e_tmp.f, &active)?;

        // -h
        e_tmp.f.weights.copy_from_slice(&f.weights);
        e_tmp.f.probabilities.copy_from_slice(&f.probabilities);
        e_tmp.f.means.copy_from_slice(&f.means);
        e_tmp.f.covariance.copy_from_slice(&f.covariance);
        perturb(&mut e_tmp, orig_i, -h_step);
        let (_, sm, _) = analytical_scores(s, &e_tmp.f, &active)?;

        // Observed information I = -dS / dtheta
        let col = (&sm - &sp) / (2.0 * h_step);
        info.set_column(ai, &col);
    }
    let info = (&info + info.transpose()) * 0.5;
    if !info.iter().all(|x| x.is_finite()) {
        return None;
    }
    let inv_info = info.cholesky()?.inverse();
    // Weight each score row by sqrt(w_i) so Z^T Z = sum_i w_i s_i s_i^T
    for (r_idx, &wi) in row_w.iter().enumerate() {
        let sw = wi.sqrt();
        for c_idx in 0..p_act {
            scores[(r_idx, c_idx)] *= sw;
        }
    }
    Some((scores, inv_info))
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub lr: f64,
    pub adjusted_lr: f64,
    pub vlmr_p: Option<f64>,
    pub lmr_p: Option<f64>,
    pub blrt_p: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub fit: Fit,
    pub comparison: Option<Comparison>,
}

fn lmr_pvalues(
    s: &Sample,
    a: &Fit,
    b: &Fit,
    raw_lr: f64,
    adjusted_lr: f64,
    seed: u64,
) -> Option<(f64, f64)> {
    let (x, h) = information(s, a)?;
    let (y, g) = information(s, b)?;
    let p = x.ncols();
    let q = y.ncols();
    let rows = x.nrows();
    let mut z = Mat::zeros(rows, p + q);
    z.columns_mut(0, p).copy_from(&x);
    z.columns_mut(p, q).copy_from(&y);
    let mut w = Mat::zeros(p + q, p + q);
    w.view_mut((0, 0), (p, p)).copy_from(&(-h));
    w.view_mut((p, p), (q, q)).copy_from(&g);
    let eig = (z.transpose() * z).symmetric_eigen();
    let root = eig.eigenvectors * Mat::from_diagonal(&eig.eigenvalues.map(|v| v.max(0.0).sqrt()));
    let lambda = (root.transpose() * w * root).symmetric_eigenvalues();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut hits_vlmr = 0usize;
    let mut hits_adj = 0usize;
    const DRAWS: usize = 20_000;
    for _ in 0..DRAWS {
        let draw_val: f64 = lambda
            .iter()
            .map(|&l| l * rng.sample::<f64, _>(StandardNormal).powi(2))
            .sum();
        if draw_val >= raw_lr {
            hits_vlmr += 1;
        }
        if draw_val >= adjusted_lr {
            hits_adj += 1;
        }
    }
    Some((
        (hits_vlmr + 1) as f64 / (DRAWS + 1) as f64,
        (hits_adj + 1) as f64 / (DRAWS + 1) as f64,
    ))
}

fn bootstrap_fit(s: &Sample, k: usize, o: Options) -> Result<Fit> {
    let f = fit(s, k, o)?;
    if f.converged {
        return Ok(f);
    }
    initialized(
        s,
        k,
        Options {
            iterations: o.iterations.saturating_mul(20),
            ..o
        },
        &f.posterior,
    )
}

/// Enumerate models for `K = 1..=max` with adjacent-K VLMR, Adjusted LMR-LRT, and parallel BLRT.
pub fn enumerate(s: &Sample, max: usize, o: Options, replicates: usize) -> Result<Vec<Model>> {
    validate(s, max, o)?;
    let mut models: Vec<Model> = Vec::with_capacity(max);
    for k in 1..=max {
        let b = fit(s, k, o)?;
        let comparison = if let Some(last) = models.last() {
            let a = &last.fit;
            let lr = 2.0 * (b.loglik - a.loglik);
            let adjusted_lr =
                lr / (1.0 + 1.0 / ((b.parameters - a.parameters) as f64 * s.n_eff.ln()));
            let ok = a.converged && b.converged && lr >= 0.0;
            let (vlmr_p, lmr_p) = if ok {
                match lmr_pvalues(s, a, &b, lr, adjusted_lr, o.seed) {
                    Some((vp, ap)) => (Some(vp), Some(ap)),
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            let blrt_p = if replicates == 0 || !ok {
                None
            } else {
                let hits = (0..replicates)
                    .into_par_iter()
                    .map(|i| {
                        let mut r = StdRng::seed_from_u64(
                            o.seed.wrapping_add(i as u64).wrapping_add(1 << 48),
                        );
                        let data = simulate(s, a, &mut r);
                        let opts = Options {
                            seed: r.random(),
                            ..o
                        };
                        let low = bootstrap_fit(&data, k - 1, opts)?;
                        let high = bootstrap_fit(&data, k, opts)?;
                        if !low.converged || !high.converged || high.loglik + 1e-6 < low.loglik {
                            return Err("unresolved bootstrap fit, increase starts or iterations");
                        }
                        Ok(usize::from(2.0 * (high.loglik - low.loglik) >= lr))
                    })
                    .sum::<Result<usize>>()?;
                Some((hits + 1) as f64 / (replicates as f64 + 1.0))
            };
            Some(Comparison {
                lr,
                adjusted_lr,
                vlmr_p,
                lmr_p,
                blrt_p,
            })
        } else {
            None
        };
        models.push(Model { fit: b, comparison });
    }
    Ok(models)
}
