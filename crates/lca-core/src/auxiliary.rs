use super::*;

fn assignment(f: &Fit, x: &[f64], p: usize) -> Result<(Vec<usize>, Mat<f64>)> {
    let k = f.weights.len();
    let labels = f.labels();
    if k < 2 || p == 0 || x.len() != labels.len() * p || x.iter().any(|v| !v.is_finite()) {
        return Err("invalid auxiliary design");
    }
    let mut d = Mat::<f64>::zeros(k, k);
    for (&a, r) in labels.iter().zip(f.posterior.chunks_exact(k)) {
        for j in 0..k {
            d[(a, j)] += r[j]
        }
    }
    for mut col in d.column_iter_mut() {
        let z = col.sum();
        col /= z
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
/// Class-major linear coefficients. Include the intercept in the design.
pub fn bch(f: &Fit, x: &[f64], p: usize, y: &[f64]) -> Result<Vec<f64>> {
    let (labels, d) = assignment(f, x, p)?;
    if y.len() != labels.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("invalid outcome");
    }
    let inv = d.try_inverse().unwrap();
    let mut out = Vec::new();
    for h in 0..inv.nrows() {
        let mut a = Mat::zeros(p, p);
        let mut b = VecD::zeros(p);
        for ((r, &v), &l) in x.chunks_exact(p).zip(y).zip(&labels) {
            let w = inv[(h, l)];
            for i in 0..p {
                b[i] += w * r[i] * v;
                for j in 0..p {
                    a[(i, j)] += w * r[i] * r[j]
                }
            }
        }
        let beta = a.cholesky().ok_or("nonpositive BCH design")?.solve(&b);
        out.extend_from_slice(beta.as_slice())
    }
    Ok(out)
}
/// Multinomial logit coefficients for classes 0..K-2 versus the final class.
pub fn r3step(f: &Fit, x: &[f64], p: usize) -> Result<Vec<f64>> {
    let (labels, d) = assignment(f, x, p)?;
    let design = Mat::from_row_slice(labels.len(), p, x);
    if (design.transpose() * design).cholesky().is_none() {
        return Err("rank deficient design");
    }
    let k = d.nrows();
    let m = (k - 1) * p;
    let n = labels.len() as f64;
    let evaluate = |b: &VecD<f64>| {
        let mut g = VecD::<f64>::zeros(m);
        let mut loss = 0.;
        let mut correction = 0.;
        let mut probs = vec![0.; k];
        for (row, &a) in x.chunks_exact(p).zip(&labels) {
            for (l, coef) in probs.iter_mut().zip(b.as_slice().chunks_exact(p)) {
                *l = row.iter().zip(coef).map(|(v, w)| v * w).sum()
            }
            probs[k - 1] = 0.;
            normalize_log(&mut probs);
            let z = (0..k).map(|j| d[(a, j)] * probs[j]).sum::<f64>();
            let term = -z.ln() - correction;
            let sum = loss + term;
            correction = (sum - loss) - term;
            loss = sum;
            for j in 0..k - 1 {
                let u = probs[j] * (1. - d[(a, j)] / z);
                for i in 0..p {
                    g[j * p + i] += u * row[i]
                }
            }
        }
        (loss / n, g / n)
    };
    let mut b = VecD::zeros(m);
    let (mut loss, mut g) = evaluate(&b);
    let mut h = Mat::identity(m, m);
    for _ in 0..500 {
        if g.amax() < 1e-11 {
            return Ok(b.as_slice().to_vec());
        }
        let dir = -(&h * &g);
        let mut step = 1.;
        loop {
            let s = step * &dir;
            let candidate = &b + &s;
            let (next, grad) = evaluate(&candidate);
            // Close to the optimum the predicted decrease can be below one ulp.
            let tied = (next - loss).abs() <= 4. * f64::EPSILON * (1. + loss.abs());
            if next <= loss + 1e-4 * s.dot(&g) || (tied && grad.norm() < g.norm()) {
                let y = &grad - &g;
                let ys = y.dot(&s);
                if ys > 1e-15 {
                    let v = &h * &y;
                    h += ((ys + y.dot(&v)) / ys.powi(2)) * (&s * s.transpose())
                        - (&v * s.transpose() + &s * v.transpose()) / ys
                }
                b = candidate;
                g = grad;
                loss = next;
                break;
            }
            step *= 0.5;
            if step < 1e-13 {
                return Err("R3STEP line search failed");
            }
        }
    }
    Err("R3STEP did not converge")
}
