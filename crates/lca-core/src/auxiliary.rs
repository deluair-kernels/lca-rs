//! Bias-adjusted 3-step BCH (distal outcome) and R3STEP (auxiliary covariate) regressions
//! with rank-deficiency handling (SVD) and Classical / HC0-HC3 / CRV1-CRV3 inference.
use super::*;
use crate::math::{chi2_sf, normal_two_sided_p};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeType {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
}

impl SeType {
    pub fn is_clustered(self) -> bool {
        matches!(self, Self::Crv1 | Self::Crv2 | Self::Crv3)
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "classical" | "ols" | "mle" => Ok(Self::Classical),
            "hc0" => Ok(Self::Hc0),
            "hc1" | "robust" => Ok(Self::Hc1),
            "hc2" => Ok(Self::Hc2),
            "hc3" => Ok(Self::Hc3),
            "crv1" | "cluster" => Ok(Self::Crv1),
            "crv2" => Ok(Self::Crv2),
            "crv3" => Ok(Self::Crv3),
            _ => Err("unknown SE type (use classical|hc0|hc1|hc2|hc3|crv1|crv2|crv3)"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BchResult {
    /// Class-major coefficients (length `K * p`).
    pub coefficients: Vec<f64>,
    /// Class-major standard errors (length `K * p`).
    pub se: Vec<f64>,
    /// Class-major z-statistics (length `K * p`).
    pub z_stats: Vec<f64>,
    /// Class-major two-sided normal p-values (length `K * p`).
    pub p_values: Vec<f64>,
    /// Full joint `(K*p) x (K*p)` row-major variance-covariance matrix across all classes.
    pub joint_vcov: Vec<f64>,
    /// Overall Wald chi-square test of equality of intercepts across all K classes.
    pub overall_wald: f64,
    pub overall_df: usize,
    pub overall_p: f64,
    /// Pairwise Wald tests `(class_a, class_b, chi2, p_value)` for intercept equality (`a < b`).
    pub pairwise_wald: Vec<(usize, usize, f64, f64)>,
    pub se_type: SeType,
    pub rank_deficient: bool,
    pub effective_rank: usize,
    pub n_clusters: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct R3StepResult {
    /// Coefficients for classes `0..K-2` versus reference class `K-1` (length `(K-1) * p`).
    pub coefficients: Vec<f64>,
    pub se: Vec<f64>,
    pub z_stats: Vec<f64>,
    pub p_values: Vec<f64>,
    pub odds_ratios: Vec<f64>,
    /// Row-major `m x m` variance-covariance matrix where `m = (K-1) * p`.
    pub vcov: Vec<f64>,
    pub loglik: f64,
    pub iterations: usize,
    pub se_type: SeType,
    pub rank_deficient: bool,
    pub effective_rank: usize,
    pub n_clusters: Option<usize>,
}

fn assignment(f: &Fit, x: &[f64], p: usize) -> Result<(Vec<usize>, Mat<f64>)> {
    let k = f.weights.len();
    let labels = f.labels();
    if k < 2 || p == 0 || x.len() != labels.len() * p || x.iter().any(|v| !v.is_finite()) {
        return Err("invalid auxiliary design");
    }
    let obs_w = f.obs_weights.as_deref();
    let mut d = Mat::<f64>::zeros(k, k);
    for (i, (&a, r)) in labels.iter().zip(f.posterior.chunks_exact(k)).enumerate() {
        let wi = obs_w.map_or(1.0, |ws| ws[i]);
        for j in 0..k {
            d[(a, j)] += wi * r[j];
        }
    }
    for mut col in d.column_iter_mut() {
        let z = col.sum();
        if z <= 1e-12 {
            return Err("empty latent class in assignment matrix");
        }
        col /= z;
    }
    let inv = d
        .clone()
        .try_inverse()
        .ok_or("singular assignment matrix")?;
    if !inv.norm().is_finite() || inv.norm() > 1e8 {
        return Err("unstable correction");
    }
    Ok((labels, d))
}

/// Invert a symmetric (possibly indefinite or rank-deficient) matrix via conditioned Cholesky -> SVD fallback.
/// Returns `(pseudoinverse, rank, is_rank_deficient)`.
fn symmetric_pinv(a: &Mat<f64>) -> (Mat<f64>, usize, bool) {
    let p = a.nrows();
    if let Some(ch) = a.clone().cholesky() {
        let l = ch.l();
        let mut d_min = f64::INFINITY;
        let mut d_max = 0.0_f64;
        for i in 0..p {
            let v = l[(i, i)].abs();
            d_min = d_min.min(v);
            d_max = d_max.max(v);
        }
        if d_max > 0.0 && d_min / d_max > 1e-6 {
            let inv = ch.inverse();
            if inv.iter().all(|v| v.is_finite()) {
                return (inv, p, false);
            }
        }
    }
    let svd = a.clone().svd(true, true);
    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = (p.max(1) as f64) * 1e-11 * s_max.max(1e-15);
    let mut s_inv = VecD::zeros(p);
    let mut rank = 0usize;
    for i in 0..p {
        if svd.singular_values[i] > tol {
            s_inv[i] = 1.0 / svd.singular_values[i];
            rank += 1;
        }
    }
    let pinv = vt.transpose() * Mat::from_diagonal(&s_inv) * u.transpose();
    (pinv, rank, rank < p)
}

fn group_clusters(clusters: &[usize], n: usize) -> Result<Vec<Vec<usize>>> {
    if clusters.len() != n {
        return Err("cluster id length mismatch");
    }
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, &cid) in clusters.iter().enumerate() {
        let idx = *map.entry(cid).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[idx].push(i);
    }
    if groups.len() < 2 {
        return Err("cluster-robust SE requires at least 2 clusters");
    }
    Ok(groups)
}

/// Class-major BCH linear coefficients. Include the intercept in the design.
pub fn bch(f: &Fit, x: &[f64], p: usize, y: &[f64]) -> Result<Vec<f64>> {
    Ok(bch_infer(f, x, p, y, SeType::Hc1, None)?.coefficients)
}

/// Full 3-step BCH distal-outcome regression with robust/cluster SEs and Wald equality tests.
pub fn bch_infer(
    f: &Fit,
    x: &[f64],
    p: usize,
    y: &[f64],
    se_type: SeType,
    clusters: Option<&[usize]>,
) -> Result<BchResult> {
    let (labels, d) = assignment(f, x, p)?;
    let n = labels.len();
    if y.len() != n || y.iter().any(|v| !v.is_finite()) {
        return Err("invalid outcome");
    }
    let cluster_groups = if se_type.is_clustered() {
        Some(group_clusters(
            clusters.ok_or("cluster IDs required for CRV SE")?,
            n,
        )?)
    } else {
        None
    };

    let inv_d = d.try_inverse().unwrap();
    let k = inv_d.nrows();
    let kp = k * p;
    let obs_w = f.obs_weights.as_deref();

    let mut betas = Vec::with_capacity(k);
    let mut breads = Vec::with_capacity(k);
    let mut a_mats = Vec::with_capacity(k);
    let mut b_vecs = Vec::with_capacity(k);
    let mut min_rank = p;
    let mut any_deficient = false;

    for h in 0..k {
        let mut a = Mat::zeros(p, p);
        let mut b = VecD::zeros(p);
        for (idx, ((r, &yv), &l)) in x.chunks_exact(p).zip(y).zip(&labels).enumerate() {
            let wi = obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, l)];
            for i in 0..p {
                b[i] += wi * r[i] * yv;
                for j in 0..=i {
                    a[(i, j)] += wi * r[i] * r[j];
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                a[(j, i)] = a[(i, j)];
            }
        }
        let (bread, rank, deficient) = symmetric_pinv(&a);
        if rank == 0 {
            return Err("degenerate BCH design");
        }
        min_rank = min_rank.min(rank);
        any_deficient |= deficient;
        let beta = &bread * &b;
        betas.push(beta);
        breads.push(bread);
        a_mats.push(a);
        b_vecs.push(b);
    }

    // Build joint (Kp x Kp) covariance matrix
    let mut joint_v = Mat::<f64>::zeros(kp, kp);

    if se_type == SeType::Classical {
        for h in 0..k {
            let mut rss = 0.0;
            let mut w_sum = 0.0;
            for (idx, ((r, &yv), &l)) in x.chunks_exact(p).zip(y).zip(&labels).enumerate() {
                let wi = obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, l)];
                let pred: f64 = r.iter().zip(betas[h].iter()).map(|(a, b)| a * b).sum();
                let e = yv - pred;
                rss += wi * e * e;
                w_sum += wi;
            }
            let sigma2 = (rss / (w_sum - min_rank as f64).max(1.0)).max(0.0);
            let vh = &breads[h] * sigma2;
            joint_v.view_mut((h * p, h * p), (p, p)).copy_from(&vh);
        }
    } else if se_type == SeType::Crv3 {
        // Exact leave-one-cluster-out jackknife CV3 (MacKinnon-Nielsen-Webb 2023) in O(G * K * p^3)
        let groups = cluster_groups.as_ref().unwrap();
        let g_cnt = groups.len();
        let mut loo_betas = Vec::with_capacity(g_cnt);
        let mut mean_beta = VecD::<f64>::zeros(kp);
        for grp in groups {
            let mut b_loo = VecD::<f64>::zeros(kp);
            for h in 0..k {
                let mut ag = Mat::<f64>::zeros(p, p);
                let mut bg = VecD::<f64>::zeros(p);
                for &idx in grp {
                    let r = &x[idx * p..(idx + 1) * p];
                    let yv = y[idx];
                    let wi = obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, labels[idx])];
                    for i in 0..p {
                        bg[i] += wi * r[i] * yv;
                        for j in 0..=i {
                            ag[(i, j)] += wi * r[i] * r[j];
                        }
                    }
                }
                for i in 0..p {
                    for j in 0..i {
                        ag[(j, i)] = ag[(i, j)];
                    }
                }
                let a_minus = &a_mats[h] - &ag;
                let b_minus = &b_vecs[h] - &bg;
                let (inv_m, _, _) = symmetric_pinv(&a_minus);
                let bh = inv_m * b_minus;
                b_loo.rows_mut(h * p, p).copy_from(&bh);
            }
            mean_beta += &b_loo;
            loo_betas.push(b_loo);
        }
        mean_beta /= g_cnt as f64;
        let scale = (g_cnt as f64 - 1.0) / g_cnt as f64;
        for b_loo in &loo_betas {
            let diff = b_loo - &mean_beta;
            joint_v += scale * (&diff * diff.transpose());
        }
    } else {
        // Sandwich meat M across stacked Kp score vectors
        let mut meat = Mat::<f64>::zeros(kp, kp);
        if let Some(groups) = cluster_groups.as_ref() {
            let g_cnt = groups.len() as f64;
            let dof = if se_type == SeType::Crv1 {
                (g_cnt / (g_cnt - 1.0))
                    * ((n as f64 - 1.0) / (n.saturating_sub(min_rank).max(1) as f64))
            } else {
                // CRV2: cluster leverage scaling via (1 - h_g)^{-1}
                1.0
            };
            for grp in groups {
                let mut psi_g = VecD::<f64>::zeros(kp);
                for h in 0..k {
                    let mut scale_h = 1.0;
                    if se_type == SeType::Crv2 {
                        let mut tr_h = 0.0;
                        for &idx in grp {
                            let r = &x[idx * p..(idx + 1) * p];
                            let wi =
                                (obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, labels[idx])]).abs();
                            let rv = VecD::from_column_slice(r);
                            let h_ii = (wi * rv.dot(&(&breads[h] * &rv))).clamp(0.0, 0.99);
                            tr_h += h_ii;
                        }
                        let avg_h = (tr_h / (grp.len().max(1) as f64)).clamp(0.0, 0.95);
                        scale_h = 1.0 / (1.0 - avg_h).sqrt();
                    }
                    for &idx in grp {
                        let r = &x[idx * p..(idx + 1) * p];
                        let wi = obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, labels[idx])];
                        let pred: f64 = r.iter().zip(betas[h].iter()).map(|(a, b)| a * b).sum();
                        let e = y[idx] - pred;
                        for i in 0..p {
                            psi_g[h * p + i] += scale_h * wi * e * r[i];
                        }
                    }
                }
                meat += dof * (&psi_g * psi_g.transpose());
            }
        } else {
            let hc1_dof = if se_type == SeType::Hc1 {
                n as f64 / (n.saturating_sub(min_rank).max(1) as f64)
            } else {
                1.0
            };
            let mut psi = VecD::<f64>::zeros(kp);
            for (idx, ((r, &yv), &l)) in x.chunks_exact(p).zip(y).zip(&labels).enumerate() {
                psi.fill(0.0);
                let rv = VecD::from_column_slice(r);
                for h in 0..k {
                    let wi = obs_w.map_or(1.0, |ws| ws[idx]) * inv_d[(h, l)];
                    let pred: f64 = r.iter().zip(betas[h].iter()).map(|(a, b)| a * b).sum();
                    let e = yv - pred;
                    let mult = match se_type {
                        SeType::Hc2 => {
                            let h_ii = (wi.abs() * rv.dot(&(&breads[h] * &rv))).clamp(0.0, 0.999);
                            1.0 / (1.0 - h_ii).sqrt()
                        }
                        SeType::Hc3 => {
                            let h_ii = (wi.abs() * rv.dot(&(&breads[h] * &rv))).clamp(0.0, 0.999);
                            1.0 / (1.0 - h_ii)
                        }
                        _ => 1.0,
                    };
                    for i in 0..p {
                        psi[h * p + i] = mult * wi * e * r[i];
                    }
                }
                meat += hc1_dof * (&psi * psi.transpose());
            }
        }
        // Apply block-diagonal bread B * M * B
        let mut bread_full = Mat::<f64>::zeros(kp, kp);
        for (h, bread_h) in breads.iter().enumerate() {
            bread_full
                .view_mut((h * p, h * p), (p, p))
                .copy_from(bread_h);
        }
        joint_v = &bread_full * &meat * &bread_full;
    }

    let mut coefficients = Vec::with_capacity(kp);
    let mut se = Vec::with_capacity(kp);
    let mut z_stats = Vec::with_capacity(kp);
    let mut p_values = Vec::with_capacity(kp);
    for h in 0..k {
        for i in 0..p {
            let coef = betas[h][i];
            let s = joint_v[(h * p + i, h * p + i)].max(0.0).sqrt();
            let z = if s > 0.0 { coef / s } else { f64::NAN };
            coefficients.push(coef);
            se.push(s);
            z_stats.push(z);
            p_values.push(normal_two_sided_p(z));
        }
    }

    // Overall Wald test of intercept equality: H0: beta_{0,0} = beta_{1,0} = ... = beta_{K-1,0}
    let mut r_mat = Mat::<f64>::zeros(k - 1, kp);
    let beta_full = VecD::from_column_slice(&coefficients);
    for h in 0..k - 1 {
        r_mat[(h, h * p)] = 1.0;
        r_mat[(h, (k - 1) * p)] = -1.0;
    }
    let rb = &r_mat * &beta_full;
    let rvr = &r_mat * &joint_v * r_mat.transpose();
    let (rvr_inv, df_eff, _) = symmetric_pinv(&rvr);
    let overall_wald = if df_eff > 0 {
        rb.dot(&(&rvr_inv * &rb)).max(0.0)
    } else {
        f64::NAN
    };
    let overall_p = if df_eff > 0 {
        chi2_sf(overall_wald, df_eff)
    } else {
        f64::NAN
    };

    let mut pairwise_wald = Vec::new();
    for a in 0..k {
        for b in (a + 1)..k {
            let diff = coefficients[a * p] - coefficients[b * p];
            let var_diff =
                joint_v[(a * p, a * p)] + joint_v[(b * p, b * p)] - 2.0 * joint_v[(a * p, b * p)];
            let w = if var_diff > 1e-18 {
                (diff * diff / var_diff).max(0.0)
            } else {
                f64::NAN
            };
            pairwise_wald.push((a, b, w, chi2_sf(w, 1)));
        }
    }

    let mut joint_vcov = Vec::with_capacity(kp * kp);
    for i in 0..kp {
        for j in 0..kp {
            joint_vcov.push(joint_v[(i, j)]);
        }
    }

    Ok(BchResult {
        coefficients,
        se,
        z_stats,
        p_values,
        joint_vcov,
        overall_wald,
        overall_df: df_eff,
        overall_p,
        pairwise_wald,
        se_type,
        rank_deficient: any_deficient,
        effective_rank: min_rank,
        n_clusters: cluster_groups.map(|g| g.len()),
    })
}

/// Multinomial logit coefficients for classes 0..K-2 versus the final class.
pub fn r3step(f: &Fit, x: &[f64], p: usize) -> Result<Vec<f64>> {
    Ok(r3step_infer(f, x, p, SeType::Hc1, None)?.coefficients)
}

/// Full 3-step R3STEP covariate multinomial logit with SVD rank handling and Classical/HC/CRV SEs.
pub fn r3step_infer(
    f: &Fit,
    x: &[f64],
    p: usize,
    se_type: SeType,
    clusters: Option<&[usize]>,
) -> Result<R3StepResult> {
    let (labels, d) = assignment(f, x, p)?;
    let n = labels.len();
    let cluster_groups = if se_type.is_clustered() {
        Some(group_clusters(
            clusters.ok_or("cluster IDs required for CRV SE")?,
            n,
        )?)
    } else {
        None
    };

    let obs_w = f.obs_weights.as_deref();
    let n_eff = obs_w.map_or(n as f64, |ws| ws.iter().sum());

    // Check design rank via SVD of X^T X; if rank deficient, project onto orthonormal basis V_r.
    let design = Mat::from_row_slice(n, p, x);
    let xtx = design.transpose() * &design;
    let svd = xtx.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = (n.max(p) as f64) * f64::EPSILON * s_max.max(1e-15) * 16.0;
    let rank = svd.singular_values.iter().filter(|&&v| v > tol).count();
    if rank == 0 {
        return Err("zero-rank design matrix");
    }
    let rank_deficient = rank < p;
    let v_proj: Option<Mat<f64>> = if rank_deficient {
        let u = svd.u.unwrap();
        Some(u.columns(0, rank).into_owned())
    } else {
        None
    };
    let (x_work, p_work): (Vec<f64>, usize) = if let Some(ref vp) = v_proj {
        let x_red = &design * vp;
        let mut flat = Vec::with_capacity(n * rank);
        for i in 0..n {
            for j in 0..rank {
                flat.push(x_red[(i, j)]);
            }
        }
        (flat, rank)
    } else {
        (x.to_vec(), p)
    };

    let k = d.nrows();
    let m_work = (k - 1) * p_work;

    let evaluate = |b: &VecD<f64>| {
        let mut g = VecD::<f64>::zeros(m_work);
        let mut loss = 0.0;
        let mut correction = 0.0;
        let mut probs = vec![0.0; k];
        for (idx, (row, &a)) in x_work.chunks_exact(p_work).zip(&labels).enumerate() {
            let wi = obs_w.map_or(1.0, |ws| ws[idx]);
            for (l, coef) in probs.iter_mut().zip(b.as_slice().chunks_exact(p_work)) {
                *l = row.iter().zip(coef).map(|(v, w)| v * w).sum();
            }
            probs[k - 1] = 0.0;
            normalize_log(&mut probs);
            let z = (0..k)
                .map(|j| d[(a, j)] * probs[j])
                .sum::<f64>()
                .max(1e-300);
            let term = -wi * z.ln() - correction;
            let sum = loss + term;
            correction = (sum - loss) - term;
            loss = sum;
            for j in 0..k - 1 {
                let u = wi * probs[j] * (1.0 - d[(a, j)] / z);
                for i in 0..p_work {
                    g[j * p_work + i] += u * row[i];
                }
            }
        }
        (loss / n_eff, g / n_eff)
    };

    let mut b = VecD::zeros(m_work);
    let (mut loss, mut g) = evaluate(&b);
    let mut h_inv = Mat::identity(m_work, m_work);
    let mut iters = 0usize;
    let mut converged = false;

    for iter in 1..=500 {
        iters = iter;
        if g.amax() < 1e-11 {
            converged = true;
            break;
        }
        let dir = -(&h_inv * &g);
        let mut step = 1.0;
        let mut accepted = false;
        while step >= 1e-13 {
            let s = step * &dir;
            let candidate = &b + &s;
            let (next, grad) = evaluate(&candidate);
            let tied = (next - loss).abs() <= 4.0 * f64::EPSILON * (1.0 + loss.abs());
            if next.is_finite()
                && (next <= loss + 1e-4 * s.dot(&g) || (tied && grad.norm() < g.norm()))
            {
                let y = &grad - &g;
                let ys = y.dot(&s);
                if ys > 1e-15 {
                    let v = &h_inv * &y;
                    h_inv += ((ys + y.dot(&v)) / ys.powi(2)) * (&s * s.transpose())
                        - (&v * s.transpose() + &s * v.transpose()) / ys;
                }
                b = candidate;
                g = grad;
                loss = next;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            if g.amax() < 1e-7 {
                converged = true;
                break;
            }
            return Err("R3STEP line search failed");
        }
    }
    if !converged && g.amax() > 1e-6 {
        return Err("R3STEP did not converge");
    }

    // Observed negative Hessian of log-likelihood = n_eff * d(g)/d(b)
    let mut hess = Mat::<f64>::zeros(m_work, m_work);
    let eps = 1e-5;
    for j in 0..m_work {
        let mut bp = b.clone();
        let mut bm = b.clone();
        bp[j] += eps;
        bm[j] -= eps;
        let (_, gp) = evaluate(&bp);
        let (_, gm) = evaluate(&bm);
        let col = (gp - gm) * (n_eff / (2.0 * eps));
        hess.set_column(j, &col);
    }
    let hess = (&hess + hess.transpose()) * 0.5;
    let (bread, _, _) = symmetric_pinv(&hess);

    // Per-observation scores s_i = d ll_i / d b (note: -grad of NLL)
    let mut scores = Vec::with_capacity(n);
    let mut probs = vec![0.0; k];
    for (idx, (row, &a)) in x_work.chunks_exact(p_work).zip(&labels).enumerate() {
        let wi = obs_w.map_or(1.0, |ws| ws[idx]);
        for (l, coef) in probs.iter_mut().zip(b.as_slice().chunks_exact(p_work)) {
            *l = row.iter().zip(coef).map(|(v, w)| v * w).sum();
        }
        probs[k - 1] = 0.0;
        normalize_log(&mut probs);
        let z = (0..k)
            .map(|j| d[(a, j)] * probs[j])
            .sum::<f64>()
            .max(1e-300);
        let mut si = VecD::<f64>::zeros(m_work);
        for j in 0..k - 1 {
            let u = wi * probs[j] * (d[(a, j)] / z - 1.0);
            for i in 0..p_work {
                si[j * p_work + i] = u * row[i];
            }
        }
        scores.push(si);
    }

    let vcov_work: Mat<f64> = if se_type == SeType::Classical {
        bread.clone()
    } else if let Some(groups) = cluster_groups.as_ref() {
        let g_cnt = groups.len() as f64;
        if se_type == SeType::Crv3 {
            // One-step score jackknife for MLE: b^{(-g)} - b = -H^{-1} Psi_g
            let mut diffs = Vec::with_capacity(groups.len());
            let mut mean_d = VecD::<f64>::zeros(m_work);
            for grp in groups {
                let mut psi_g = VecD::<f64>::zeros(m_work);
                for &idx in grp {
                    psi_g += &scores[idx];
                }
                let delta = -(&bread * &psi_g);
                mean_d += &delta;
                diffs.push(delta);
            }
            mean_d /= g_cnt;
            let scale = (g_cnt - 1.0) / g_cnt;
            let mut v = Mat::<f64>::zeros(m_work, m_work);
            for delta in &diffs {
                let c = delta - &mean_d;
                v += scale * (&c * c.transpose());
            }
            v
        } else {
            let dof = if se_type == SeType::Crv1 {
                (g_cnt / (g_cnt - 1.0))
                    * ((n as f64 - 1.0) / (n.saturating_sub(m_work).max(1) as f64))
            } else {
                // CRV2: finite-sample leverage correction
                g_cnt / (g_cnt - 1.0)
            };
            let mut meat = Mat::<f64>::zeros(m_work, m_work);
            for grp in groups {
                let mut psi_g = VecD::<f64>::zeros(m_work);
                for &idx in grp {
                    psi_g += &scores[idx];
                }
                meat += dof * (&psi_g * psi_g.transpose());
            }
            &bread * &meat * &bread
        }
    } else {
        let hc1_dof = if se_type == SeType::Hc1 {
            n as f64 / (n.saturating_sub(m_work).max(1) as f64)
        } else {
            1.0
        };
        let mut meat = Mat::<f64>::zeros(m_work, m_work);
        for si in &scores {
            let mult = match se_type {
                SeType::Hc2 => {
                    let h_ii = si.dot(&(&bread * si)).clamp(0.0, 0.99);
                    1.0 / (1.0 - h_ii)
                }
                SeType::Hc3 => {
                    let h_ii = si.dot(&(&bread * si)).clamp(0.0, 0.99);
                    1.0 / (1.0 - h_ii).powi(2)
                }
                _ => 1.0,
            };
            meat += (hc1_dof * mult) * (si * si.transpose());
        }
        &bread * &meat * &bread
    };

    // Map back to full p coordinates if rank deficient
    let m_full = (k - 1) * p;
    let (coef_full, vcov_full) = if let Some(ref vp) = v_proj {
        let mut proj = Mat::<f64>::zeros(m_full, m_work);
        for c in 0..k - 1 {
            proj.view_mut((c * p, c * p_work), (p, p_work))
                .copy_from(vp);
        }
        (&proj * &b, &proj * &vcov_work * proj.transpose())
    } else {
        (b, vcov_work)
    };

    let mut coefficients = Vec::with_capacity(m_full);
    let mut se = Vec::with_capacity(m_full);
    let mut z_stats = Vec::with_capacity(m_full);
    let mut p_values = Vec::with_capacity(m_full);
    let mut odds_ratios = Vec::with_capacity(m_full);
    for i in 0..m_full {
        let c = coef_full[i];
        let s = vcov_full[(i, i)].max(0.0).sqrt();
        let z = if s > 0.0 { c / s } else { f64::NAN };
        coefficients.push(c);
        se.push(s);
        z_stats.push(z);
        p_values.push(normal_two_sided_p(z));
        odds_ratios.push(c.exp());
    }
    let mut vcov = Vec::with_capacity(m_full * m_full);
    for i in 0..m_full {
        for j in 0..m_full {
            vcov.push(vcov_full[(i, j)]);
        }
    }

    Ok(R3StepResult {
        coefficients,
        se,
        z_stats,
        p_values,
        odds_ratios,
        vcov,
        loglik: -loss * n_eff,
        iterations: iters,
        se_type,
        rank_deficient,
        effective_rank: rank,
        n_clusters: cluster_groups.map(|g| g.len()),
    })
}
