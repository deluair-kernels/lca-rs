use super::*;

fn draw(r: &mut StdRng, p: impl Iterator<Item = f64>) -> usize {
    let mut u = r.random::<f64>();
    let mut last = 0;
    for (i, w) in p.enumerate() {
        last = i;
        u -= w;
        if u <= 0. {
            break;
        }
    }
    last
}
fn simulate(s: &Sample, f: &Fit, r: &mut StdRng) -> Sample {
    let mut out = s.clone();
    let k = f.weights.len();
    let d = s.d;
    match &mut out.data {
        Data::Cat { codes, offset } => {
            for x in codes.chunks_exact_mut(d) {
                let h = draw(r, f.weights.iter().copied());
                for (j, a) in x.iter_mut().enumerate() {
                    *a = offset[j]
                        + draw(
                            r,
                            (offset[j]..offset[j + 1]).map(|l| f.probabilities[l * k + h]),
                        )
                }
            }
            out.patterns = Patterns::group(codes, d);
        }
        Data::Normal { values, cov } => {
            let mut e = Engine::new(s, k);
            e.f.covariance.copy_from_slice(&f.covariance);
            e.f.weights.copy_from_slice(&f.weights);
            e.expect();
            let mut z = vec![0.; d];
            for x in values.chunks_exact_mut(d) {
                let h = draw(r, f.weights.iter().copied());
                let b = if cov.shared() { 0 } else { h * d * d };
                for (i, v) in x.iter_mut().enumerate() {
                    z[i] = r.sample::<f64, _>(StandardNormal);
                    *v = f.means[h * d + i]
                        + (0..=i).map(|j| e.chol[b + i * d + j] * z[j]).sum::<f64>()
                }
            }
        }
    }
    out
}

// Free coordinates: omit the last cell of each simplex, use lower covariance triangles.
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
                j -= count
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
                                a[l * d + i] += t
                            }
                            return;
                        }
                        j -= 1
                    }
                }
            }
        }
    }
}
fn information(s: &Sample, f: &Fit) -> Option<(Mat<f64>, Mat<f64>)> {
    let p = f.parameters;
    let mut e = Engine::new(s, f.weights.len());
    e.f = f.clone();
    let mut scores = Mat::zeros(s.n, p);
    let mut info = Mat::zeros(p, p);
    let step = 1e-4;
    // Differentiate in locally scaled units to avoid subtractive cancellation.
    let mut scale = vec![1.; p];
    if let Data::Normal { cov, .. } = s.data {
        let d = s.d;
        let mut j = f.weights.len() - 1;
        for h in 0..f.weights.len() {
            let start = if cov.shared() { 0 } else { h * d * d };
            for i in 0..d {
                scale[j] = f.covariance[start + i * d + i].sqrt();
                j += 1
            }
        }
        for a in f.covariance.chunks_exact(d * d) {
            for i in 0..d {
                for l in (if cov.full() { 0 } else { i })..=i {
                    scale[j] = a[i * d + i].sqrt() * a[l * d + l].sqrt();
                    j += 1
                }
            }
        }
    }
    if f.probabilities
        .iter()
        .chain(&f.weights)
        .any(|&v| v <= 2. * step)
    {
        return None;
    }
    let mut eval = |i, j, a, b| {
        e.f.weights.copy_from_slice(&f.weights);
        e.f.means.copy_from_slice(&f.means);
        e.f.probabilities.copy_from_slice(&f.probabilities);
        e.f.covariance.copy_from_slice(&f.covariance);
        perturb(&mut e, i, a * scale[i]);
        perturb(&mut e, j, b * scale[j]);
        e.expect();
        VecD::from_column_slice(&e.ll)
    };
    let base = eval(0, 0, 0., 0.);
    for i in 0..p {
        let hi = eval(i, i, step, 0.);
        let lo = eval(i, i, -step, 0.);
        scores.set_column(i, &((&hi - &lo) / (2. * step)));
        info[(i, i)] = (2. * &base - hi - lo).sum() / step.powi(2);
        for j in 0..i {
            let diff = eval(i, j, step, -step) + eval(i, j, -step, step)
                - eval(i, j, step, step)
                - eval(i, j, -step, -step);
            info[(i, j)] = diff.sum() / (4. * step.powi(2));
            info[(j, i)] = info[(i, j)]
        }
    }
    if !info.iter().all(|x| x.is_finite()) {
        return None;
    }
    Some((scores, info.cholesky()?.inverse()))
}
#[derive(Debug)]
pub struct Comparison {
    pub lr: f64,
    pub adjusted_lr: f64,
    pub lmr_p: Option<f64>,
    pub blrt_p: Option<f64>,
}
#[derive(Debug)]
pub struct Model {
    pub fit: Fit,
    pub comparison: Option<Comparison>,
}
fn lmr(s: &Sample, a: &Fit, b: &Fit, observed: f64, seed: u64) -> Option<f64> {
    let (x, h) = information(s, a)?;
    let (y, g) = information(s, b)?;
    let p = a.parameters;
    let q = b.parameters;
    let mut z = Mat::zeros(s.n, p + q);
    z.columns_mut(0, p).copy_from(&x);
    z.columns_mut(p, q).copy_from(&y);
    let mut w = Mat::zeros(p + q, p + q);
    w.view_mut((0, 0), (p, p)).copy_from(&(-h));
    w.view_mut((p, p), (q, q)).copy_from(&g);
    let eig = (z.transpose() * z).symmetric_eigen();
    let root = eig.eigenvectors * Mat::from_diagonal(&eig.eigenvalues.map(|v| v.max(0.).sqrt()));
    let lambda = (root.transpose() * w * root).symmetric_eigenvalues();
    let mut rng = StdRng::seed_from_u64(seed);
    let hits = (0..20000)
        .filter(|_| {
            lambda
                .iter()
                .map(|l| l * rng.sample::<f64, _>(StandardNormal).powi(2))
                .sum::<f64>()
                >= observed
        })
        .count();
    Some((hits + 1) as f64 / 20001.)
}
fn bootstrap_fit(s: &Sample, k: usize, o: Options) -> Result<Fit> {
    let f = fit(s, k, o)?;
    if f.converged {
        return Ok(f);
    }
    // Null samples can approach a boundary slowly. Continue the winning start.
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
pub fn enumerate(s: &Sample, max: usize, o: Options, replicates: usize) -> Result<Vec<Model>> {
    validate(s, max, o)?;
    let mut models: Vec<Model> = Vec::new();
    for k in 1..=max {
        let b = fit(s, k, o)?;
        let comparison = if let Some(last) = models.last() {
            let a = &last.fit;
            let lr = 2. * (b.loglik - a.loglik);
            let adjusted_lr =
                lr / (1. + 1. / ((b.parameters - a.parameters) as f64 * (s.n as f64).ln()));
            let ok = a.converged && b.converged && lr >= 0.;
            let lmr_p = if ok {
                lmr(s, a, &b, adjusted_lr, o.seed)
            } else {
                None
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
                        Ok(usize::from(2. * (high.loglik - low.loglik) >= lr))
                    })
                    .sum::<Result<usize>>()?;
                Some((hits + 1) as f64 / (replicates as f64 + 1.))
            };
            Some(Comparison {
                lr,
                adjusted_lr,
                lmr_p,
                blrt_p,
            })
        } else {
            None
        };
        models.push(Model { fit: b, comparison })
    }
    Ok(models)
}
