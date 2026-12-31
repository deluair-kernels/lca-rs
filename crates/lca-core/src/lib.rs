//! Latent Class Analysis (LCA), Latent Profile Analysis (LPA), SPSS TwoStep clustering,
//! model selection (BIC, SABIC, ICL, VLMR/LMR-LRT, parallel BLRT), and 3-step BCH/R3STEP inference.
use nalgebra::{DMatrix as Mat, DVector as VecD};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;

mod auxiliary;
mod fused;
mod inference;
pub mod math;
mod tree;

pub use auxiliary::*;
pub use inference::*;
pub use tree::*;

pub type Result<T> = std::result::Result<T, &'static str>;

/// Sentinel value denoting a missing categorical item in FIML LCA.
pub const MISSING_CODE: usize = usize::MAX;

/// Row-count threshold above which single-fit Gaussian E/M steps fan out across CPU threads.
const PARALLEL_ROW_THRESHOLD: usize = 8_192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cov {
    EEI,
    VVI,
    EEE,
    VVV,
}

impl Cov {
    pub fn shared(self) -> bool {
        matches!(self, Self::EEI | Self::EEE)
    }
    pub fn full(self) -> bool {
        matches!(self, Self::EEE | Self::VVV)
    }
}

#[derive(Clone)]
pub(crate) enum Data {
    Cat {
        codes: Vec<usize>,
        offset: Vec<usize>,
        has_missing: bool,
    },
    Normal {
        values: Vec<f64>,
        cov: Cov,
        has_missing: bool,
    },
}

#[derive(Clone)]
pub(crate) struct Patterns {
    pub(crate) codes: Vec<usize>,
    pub(crate) index: Vec<usize>,
    pub(crate) counts: Vec<f64>,
}

impl Patterns {
    fn group(codes: &[usize], d: usize, weights: Option<&[f64]>) -> Option<Self> {
        let mut map = std::collections::HashMap::new();
        let mut unique = Vec::new();
        let mut index = Vec::with_capacity(codes.len() / d);
        let mut counts = Vec::new();
        for (row_idx, row) in codes.chunks_exact(d).enumerate() {
            let w = weights.map_or(1.0, |ws| ws[row_idx]);
            let id = *map.entry(row).or_insert_with(|| {
                unique.extend_from_slice(row);
                counts.push(0.0);
                counts.len() - 1
            });
            index.push(id);
            counts[id] += w;
        }
        (counts.len() * 2 <= index.len()).then_some(Self {
            codes: unique,
            index,
            counts,
        })
    }
}

#[derive(Clone)]
pub struct Sample {
    pub(crate) patterns: Option<Patterns>,
    pub(crate) data: Data,
    pub(crate) weights: Option<Vec<f64>>,
    pub(crate) n_eff: f64,
    pub(crate) n: usize,
    pub(crate) d: usize,
}

impl Sample {
    /// Complete-case categorical sample with compact 0-based codes per item.
    pub fn categorical(mut codes: Vec<usize>, levels: &[usize]) -> Result<Self> {
        let d = levels.len();
        if d == 0 || codes.is_empty() || !codes.len().is_multiple_of(d) {
            return Err("invalid categorical dimensions");
        }
        let offset = build_offsets(levels)?;
        for (i, x) in codes.iter_mut().enumerate() {
            if *x >= levels[i % d] {
                return Err("category out of range");
            }
            *x += offset[i % d];
        }
        let n = codes.len() / d;
        Ok(Self {
            patterns: Patterns::group(&codes, d, None),
            weights: None,
            n_eff: n as f64,
            n,
            d,
            data: Data::Cat {
                codes,
                offset,
                has_missing: false,
            },
        })
    }

    /// Categorical sample supporting MAR missing values (`None`) estimated via FIML.
    pub fn categorical_with_missing(codes: Vec<Option<usize>>, levels: &[usize]) -> Result<Self> {
        let d = levels.len();
        if d == 0 || codes.is_empty() || !codes.len().is_multiple_of(d) {
            return Err("invalid categorical dimensions");
        }
        let offset = build_offsets(levels)?;
        let n = codes.len() / d;
        let mut flat = Vec::with_capacity(codes.len());
        let mut has_missing = false;
        for row in codes.chunks_exact(d) {
            let mut observed = 0usize;
            for (j, &cell) in row.iter().enumerate() {
                match cell {
                    Some(v) => {
                        if v >= levels[j] {
                            return Err("category out of range");
                        }
                        flat.push(v + offset[j]);
                        observed += 1;
                    }
                    None => {
                        has_missing = true;
                        flat.push(MISSING_CODE);
                    }
                }
            }
            if observed == 0 {
                return Err("observation has all items missing");
            }
        }
        Ok(Self {
            patterns: Patterns::group(&flat, d, None),
            weights: None,
            n_eff: n as f64,
            n,
            d,
            data: Data::Cat {
                codes: flat,
                offset,
                has_missing,
            },
        })
    }

    /// Complete-case Gaussian sample (rejects NaN or infinite values).
    pub fn gaussian(values: Vec<f64>, d: usize, cov: Cov) -> Result<Self> {
        if d == 0
            || values.is_empty()
            || !values.len().is_multiple_of(d)
            || values.iter().any(|v| !v.is_finite())
        {
            return Err("invalid Gaussian matrix");
        }
        let n = values.len() / d;
        Ok(Self {
            patterns: None,
            weights: None,
            n_eff: n as f64,
            n,
            d,
            data: Data::Normal {
                values,
                cov,
                has_missing: false,
            },
        })
    }

    /// Gaussian sample supporting MAR missing values (`f64::NAN`) estimated via FIML.
    pub fn gaussian_with_missing(values: Vec<f64>, d: usize, cov: Cov) -> Result<Self> {
        if d == 0 || values.is_empty() || !values.len().is_multiple_of(d) {
            return Err("invalid Gaussian matrix");
        }
        let mut has_missing = false;
        for row in values.chunks_exact(d) {
            let mut observed = 0usize;
            for &v in row {
                if v.is_nan() {
                    has_missing = true;
                } else if !v.is_finite() {
                    return Err("infinite value in Gaussian matrix");
                } else {
                    observed += 1;
                }
            }
            if observed == 0 {
                return Err("observation has all variables missing");
            }
        }
        let n = values.len() / d;
        Ok(Self {
            patterns: None,
            weights: None,
            n_eff: n as f64,
            n,
            d,
            data: Data::Normal {
                values,
                cov,
                has_missing,
            },
        })
    }

    /// Attach non-negative sampling or frequency weights (`sum(weights) > 0`).
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
        if weights.len() != self.n || weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err("invalid observation weights");
        }
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err("weights must sum to a positive number");
        }
        if let Data::Cat { ref codes, .. } = self.data {
            self.patterns = Patterns::group(codes, self.d, Some(&weights));
        }
        self.n_eff = total;
        self.weights = Some(weights);
        Ok(self)
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn d(&self) -> usize {
        self.d
    }

    pub fn n_effective(&self) -> f64 {
        self.n_eff
    }

    pub fn has_missing(&self) -> bool {
        match &self.data {
            Data::Cat { has_missing, .. } | Data::Normal { has_missing, .. } => *has_missing,
        }
    }

    pub(crate) fn parameters(&self, k: usize) -> usize {
        let d = self.d;
        k - 1
            + match &self.data {
                Data::Cat { offset, .. } => k * (offset[d] - d),
                Data::Normal { cov, .. } => {
                    k * d
                        + (if cov.shared() { 1 } else { k })
                            * (if cov.full() { d * (d + 1) / 2 } else { d })
                }
            }
    }
}

fn build_offsets(levels: &[usize]) -> Result<Vec<usize>> {
    let mut offset = Vec::with_capacity(levels.len() + 1);
    offset.push(0usize);
    for &l in levels {
        if l < 2 {
            return Err("need at least two levels per item");
        }
        offset.push(
            offset
                .last()
                .unwrap()
                .checked_add(l)
                .ok_or("level overflow")?,
        );
    }
    Ok(offset)
}

/// Z-score standardize a row-major matrix in place (ignoring NaN entries), returning `(means, stds)`.
pub fn standardize_matrix(values: &mut [f64], d: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if d == 0 || values.is_empty() || !values.len().is_multiple_of(d) {
        return Err("invalid matrix dimensions");
    }
    let mut means = vec![0.0; d];
    let mut counts = vec![0.0; d];
    for row in values.chunks_exact(d) {
        for j in 0..d {
            if row[j].is_finite() {
                means[j] += row[j];
                counts[j] += 1.0;
            }
        }
    }
    for j in 0..d {
        if counts[j] < 2.0 {
            return Err("insufficient non-missing values to standardize");
        }
        means[j] /= counts[j];
    }
    let mut stds = vec![0.0; d];
    for row in values.chunks_exact(d) {
        for j in 0..d {
            if row[j].is_finite() {
                let diff = row[j] - means[j];
                stds[j] += diff * diff;
            }
        }
    }
    for j in 0..d {
        let var = stds[j] / (counts[j] - 1.0);
        if !var.is_finite() || var <= 0.0 {
            return Err("constant continuous column cannot be standardized");
        }
        stds[j] = var.sqrt();
    }
    for row in values.chunks_exact_mut(d) {
        for j in 0..d {
            if row[j].is_finite() {
                row[j] = (row[j] - means[j]) / stds[j];
            }
        }
    }
    Ok((means, stds))
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub starts: usize,
    pub iterations: usize,
    pub tol: f64,
    pub ridge: f64,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            starts: 500,
            iterations: 1000,
            tol: 1e-8,
            ridge: 1e-6,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub weights: Vec<f64>,
    pub posterior: Vec<f64>,
    pub probabilities: Vec<f64>,
    pub means: Vec<f64>,
    pub covariance: Vec<f64>,
    pub loglik: f64,
    pub parameters: usize,
    pub aic: f64,
    pub aic3: f64,
    pub caic: f64,
    pub bic: f64,
    pub sabic: f64,
    pub icl: f64,
    pub entropy: f64,
    /// K x K row-major average latent class posterior probability matrix (row = assigned mode, col = latent class).
    pub avepp: Vec<f64>,
    pub min_class_prop: f64,
    pub n_effective: f64,
    pub iterations: usize,
    pub converged: bool,
    pub(crate) obs_weights: Option<Vec<f64>>,
}

impl Fit {
    pub fn labels(&self) -> Vec<usize> {
        self.posterior
            .chunks_exact(self.weights.len())
            .map(argmax)
            .collect()
    }

    /// Diagonal entries of the AvePP matrix (class-specific classification precision; > 0.80 is good).
    pub fn avepp_diagonal(&self) -> Vec<f64> {
        let k = self.weights.len();
        (0..k).map(|h| self.avepp[h * k + h]).collect()
    }
}

#[inline]
pub(crate) fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    let mut best_v = x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

#[inline]
pub(crate) fn normalize_log(x: &mut [f64]) -> f64 {
    let max = x[argmax(x)];
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x {
        *v *= inv;
    }
    max + sum.ln()
}

/// Factor symmetric positive-definite `a` (d x d row-major) into lower triangular `chol`
/// and compute lower triangular `inv_chol = L^{-1}`. Returns `None` if non-PD.
pub(crate) fn cholesky_and_inv(a: &[f64], d: usize, chol: &mut [f64], inv: &mut [f64]) -> bool {
    chol.fill(0.0);
    for i in 0..d {
        for j in 0..=i {
            let mut v = a[i * d + j];
            for t in 0..j {
                v -= chol[i * d + t] * chol[j * d + t];
            }
            if i == j {
                if !v.is_finite() || v <= 0.0 {
                    return false;
                }
                chol[i * d + i] = v.sqrt();
            } else {
                chol[i * d + j] = v / chol[j * d + j];
            }
        }
    }
    inv.fill(0.0);
    for i in 0..d {
        let diag = 1.0 / chol[i * d + i];
        inv[i * d + i] = diag;
        for j in 0..i {
            let mut s = 0.0;
            for t in j..i {
                s = chol[i * d + t].mul_add(inv[t * d + j], s);
            }
            inv[i * d + j] = -s * diag;
        }
    }
    true
}

pub(crate) struct Engine<'a> {
    pub(crate) grouped: bool,
    pub(crate) parallel_rows: bool,
    pub(crate) s: &'a Sample,
    pub(crate) f: Fit,
    pub(crate) mass: Vec<f64>,
    pub(crate) item_mass: Vec<f64>,
    pub(crate) chol: Vec<f64>,
    pub(crate) inv_chol: Vec<f64>,
    pub(crate) inv_var: Vec<f64>,
    pub(crate) work: Vec<f64>,
    pub(crate) constant: Vec<f64>,
    pub(crate) ll: Vec<f64>,
    initialized_params: bool,
}

impl<'a> Engine<'a> {
    pub(crate) fn new(s: &'a Sample, k: usize, grouped_init: bool, parallel_rows: bool) -> Self {
        let d = s.d;
        let rows = if grouped_init {
            s.patterns.as_ref().map_or(s.n, |p| p.counts.len())
        } else {
            s.n
        };
        let (p, m, c, iv, im) = match &s.data {
            Data::Cat {
                offset,
                has_missing,
                ..
            } => (offset[d] * k, 0, 0, 0, if *has_missing { d * k } else { 0 }),
            Data::Normal { cov, .. } => {
                let blocks = if cov.shared() { 1 } else { k };
                let c_sz = d * d * blocks;
                let iv_sz = if !cov.full() { d * blocks } else { 0 };
                (0, k * d, c_sz, iv_sz, 0)
            }
        };
        Self {
            grouped: grouped_init && s.patterns.is_some(),
            parallel_rows,
            s,
            f: Fit {
                weights: vec![0.0; k],
                posterior: vec![0.0; rows * k],
                probabilities: vec![0.0; p],
                means: vec![0.0; m],
                covariance: vec![0.0; c],
                loglik: f64::NEG_INFINITY,
                parameters: s.parameters(k),
                aic: 0.0,
                aic3: 0.0,
                caic: 0.0,
                bic: 0.0,
                sabic: 0.0,
                icl: 0.0,
                entropy: 0.0,
                avepp: vec![0.0; k * k],
                min_class_prop: 0.0,
                n_effective: s.n_eff,
                iterations: 0,
                converged: false,
                obs_weights: None,
            },
            mass: vec![0.0; k],
            item_mass: vec![0.0; im],
            chol: vec![0.0; c],
            inv_chol: vec![0.0; c],
            inv_var: vec![0.0; iv],
            work: vec![0.0; d],
            constant: vec![0.0; k],
            ll: vec![0.0; rows],
            initialized_params: false,
        }
    }

    /// Validate and maximize directly from an external ungrouped `posterior` in ONE pass.
    fn maximize_from_external(
        &mut self,
        posterior: &[f64],
        ridge: f64,
        validate_rows: bool,
    ) -> std::result::Result<bool, &'static str> {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n = self.s.n;
        let n_eff = self.s.n_eff;
        let obs_w = self.s.weights.as_deref();
        match &self.s.data {
            Data::Cat {
                codes,
                offset,
                has_missing,
            } => {
                let p_len = offset[d] * k;
                self.mass.fill(0.0);
                let p = &mut self.f.probabilities;
                p.fill(0.0);
                if *has_missing {
                    self.item_mass.fill(0.0);
                    for (row_idx, (x, r)) in codes
                        .chunks_exact(d)
                        .zip(posterior.chunks_exact(k))
                        .enumerate()
                    {
                        if validate_rows {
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
                        let wi = obs_w.map_or(1.0, |ws| ws[row_idx]);
                        for (m, &rv) in self.mass.iter_mut().zip(r) {
                            *m = wi.mul_add(rv, *m);
                        }
                        for (j_item, &code) in x.iter().enumerate() {
                            if code != MISSING_CODE {
                                let im = &mut self.item_mass[j_item * k..][..k];
                                let pr = &mut p[code * k..][..k];
                                for ((im_h, pr_h), &rv) in im.iter_mut().zip(pr.iter_mut()).zip(r) {
                                    let wr = wi * rv;
                                    *im_h += wr;
                                    *pr_h += wr;
                                }
                            }
                        }
                    }
                    for h in 0..k {
                        if self.mass[h] < 1e-10 {
                            return Ok(false);
                        }
                        self.f.weights[h] = self.mass[h] / n_eff;
                    }
                    for j_item in 0..d {
                        let lo = offset[j_item];
                        let hi = offset[j_item + 1];
                        let n_lev = (hi - lo) as f64;
                        for h in 0..k {
                            let im = self.item_mass[j_item * k + h];
                            if im > 1e-12 {
                                let inv = 1.0 / im;
                                for c in lo..hi {
                                    p[c * k + h] *= inv;
                                }
                            } else {
                                for c in lo..hi {
                                    p[c * k + h] = 1.0 / n_lev;
                                }
                            }
                        }
                    }
                } else {
                    let single_thread = std::env::var("LCA_THREADS")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        == Some(1);
                    if self.parallel_rows && !single_thread && obs_w.is_none() && n >= 32_768 {
                        let chunk = (n / (rayon::current_num_threads() * 2)).clamp(1_024, 8_192);
                        let res: std::result::Result<(Vec<f64>, Vec<f64>), &'static str> = codes
                            .par_chunks(chunk * d)
                            .zip(posterior.par_chunks(chunk * k))
                            .map(|(cc, pc)| {
                                let mut m = vec![0.0; k];
                                let mut pr_acc = vec![0.0; p_len];
                                for (x, r) in cc.chunks_exact(d).zip(pc.chunks_exact(k)) {
                                    if validate_rows {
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
                                    for (mh, &rv) in m.iter_mut().zip(r) {
                                        *mh += rv;
                                    }
                                    for &j in x {
                                        let pr = &mut pr_acc[j * k..][..k];
                                        for (a, &rv) in pr.iter_mut().zip(r) {
                                            *a += rv;
                                        }
                                    }
                                }
                                Ok((m, pr_acc))
                            })
                            .try_reduce(
                                || (vec![0.0; k], vec![0.0; p_len]),
                                |(mut m1, mut p1), (m2, p2)| {
                                    for (a, b) in m1.iter_mut().zip(m2) {
                                        *a += b;
                                    }
                                    for (a, b) in p1.iter_mut().zip(p2) {
                                        *a += b;
                                    }
                                    Ok((m1, p1))
                                },
                            );
                        let (m_tot, p_tot) = res?;
                        self.mass.copy_from_slice(&m_tot);
                        p.copy_from_slice(&p_tot);
                    } else if let Some(ws) = obs_w {
                        for (row_idx, (x, r)) in codes
                            .chunks_exact(d)
                            .zip(posterior.chunks_exact(k))
                            .enumerate()
                        {
                            if validate_rows {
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
                            let wi = ws[row_idx];
                            for (mh, &rv) in self.mass.iter_mut().zip(r) {
                                *mh = wi.mul_add(rv, *mh);
                            }
                            for &j in x {
                                let pr = &mut p[j * k..][..k];
                                for (a, &rv) in pr.iter_mut().zip(r) {
                                    *a = wi.mul_add(rv, *a);
                                }
                            }
                        }
                    } else {
                        for (x, r) in codes.chunks_exact(d).zip(posterior.chunks_exact(k)) {
                            if validate_rows {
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
                            for (mh, &rv) in self.mass.iter_mut().zip(r) {
                                *mh += rv;
                            }
                            for &j in x {
                                let pr = &mut p[j * k..][..k];
                                for (a, &rv) in pr.iter_mut().zip(r) {
                                    *a += rv;
                                }
                            }
                        }
                    }
                    for ((w, &m), c) in self
                        .f
                        .weights
                        .iter_mut()
                        .zip(&self.mass)
                        .zip(&mut self.constant)
                    {
                        if m < 1e-10 {
                            return Ok(false);
                        }
                        *w = m / n_eff;
                        *c = 1.0 / m;
                    }
                    for row in p.chunks_exact_mut(k) {
                        for (a, &b) in row.iter_mut().zip(&self.constant) {
                            *a *= b;
                        }
                    }
                }
                self.initialized_params = true;
                Ok(true)
            }
            Data::Normal { .. } => {
                if validate_rows {
                    for r in posterior.chunks_exact(k) {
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
                }
                self.f.posterior.copy_from_slice(posterior);
                Ok(self.maximize(ridge))
            }
        }
    }

    pub(crate) fn maximize(&mut self, ridge: f64) -> bool {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n_eff = self.s.n_eff;
        let obs_w = self.s.weights.as_deref();

        match &self.s.data {
            Data::Cat {
                codes,
                offset,
                has_missing,
            } => {
                let patterns = self.s.patterns.as_ref().filter(|_| self.grouped);
                let (row_codes, rows) = match patterns {
                    Some(p) => (p.codes.as_slice(), p.counts.len()),
                    None => (codes.as_slice(), self.s.n),
                };
                let row_weights: Option<&[f64]> = match patterns {
                    Some(p) => Some(p.counts.as_slice()),
                    None => obs_w,
                };
                self.mass.fill(0.0);
                let probs = &mut self.f.probabilities;
                probs.fill(0.0);

                if *has_missing {
                    self.item_mass.fill(0.0);
                    for (idx, (x, r)) in row_codes
                        .chunks_exact(d)
                        .zip(self.f.posterior[..rows * k].chunks_exact(k))
                        .enumerate()
                    {
                        let wi = row_weights.map_or(1.0, |ws| ws[idx]);
                        for h in 0..k {
                            self.mass[h] += wi * r[h];
                        }
                        for (j_item, &code) in x.iter().enumerate() {
                            if code != MISSING_CODE {
                                let im = &mut self.item_mass[j_item * k..][..k];
                                let pr = &mut probs[code * k..][..k];
                                for h in 0..k {
                                    let wr = wi * r[h];
                                    im[h] += wr;
                                    pr[h] += wr;
                                }
                            }
                        }
                    }
                    for h in 0..k {
                        if self.mass[h] < 1e-10 {
                            return false;
                        }
                        self.f.weights[h] = self.mass[h] / n_eff;
                    }
                    for j_item in 0..d {
                        let lo = offset[j_item];
                        let hi = offset[j_item + 1];
                        let n_lev = (hi - lo) as f64;
                        for h in 0..k {
                            let im = self.item_mass[j_item * k + h];
                            if im > 1e-12 {
                                let inv = 1.0 / im;
                                for c in lo..hi {
                                    probs[c * k + h] *= inv;
                                }
                            } else {
                                for c in lo..hi {
                                    probs[c * k + h] = 1.0 / n_lev;
                                }
                            }
                        }
                    }
                } else {
                    for (idx, (x, r)) in row_codes
                        .chunks_exact(d)
                        .zip(self.f.posterior[..rows * k].chunks_exact(k))
                        .enumerate()
                    {
                        let wi = row_weights.map_or(1.0, |ws| ws[idx]);
                        for h in 0..k {
                            self.mass[h] += wi * r[h];
                        }
                        for &j in x {
                            let pr = &mut probs[j * k..][..k];
                            for h in 0..k {
                                pr[h] = wi.mul_add(r[h], pr[h]);
                            }
                        }
                    }
                    for ((w, &m), c) in self
                        .f
                        .weights
                        .iter_mut()
                        .zip(&self.mass)
                        .zip(&mut self.constant)
                    {
                        if m < 1e-10 {
                            return false;
                        }
                        *w = m / n_eff;
                        *c = 1.0 / m;
                    }
                    for row in probs.chunks_exact_mut(k) {
                        for (a, &b) in row.iter_mut().zip(&self.constant) {
                            *a *= b;
                        }
                    }
                }
                self.initialized_params = true;
                true
            }
            Data::Normal {
                values,
                cov,
                has_missing,
            } => {
                if *has_missing {
                    self.maximize_normal_fiml(values, *cov, obs_w, ridge)
                } else {
                    self.maximize_normal_complete(values, *cov, obs_w, ridge)
                }
            }
        }
    }

    fn maximize_normal_complete(
        &mut self,
        values: &[f64],
        cov: Cov,
        obs_w: Option<&[f64]>,
        ridge: f64,
    ) -> bool {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n = self.s.n;
        let n_eff = self.s.n_eff;
        let use_par = self.parallel_rows && n >= PARALLEL_ROW_THRESHOLD;
        let n_threads = if use_par {
            std::env::var("LCA_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&t| t >= 1)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                        .min(12)
                })
        } else {
            1
        };

        // Pass 1: class masses and means
        self.mass.fill(0.0);
        self.f.means.fill(0.0);
        if n_threads > 1 {
            let chunk = n.div_ceil(n_threads);
            let post = &self.f.posterior;
            let partials: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n);
                    if lo >= hi {
                        continue;
                    }
                    let v_slice = &values[lo * d..hi * d];
                    let p_slice = &post[lo * k..hi * k];
                    let w_slice = obs_w.map(|ws| &ws[lo..hi]);
                    handles.push(sc.spawn(move || {
                        let mut m = vec![0.0; k];
                        let mut mu = vec![0.0; k * d];
                        for (i, (x, r)) in v_slice
                            .chunks_exact(d)
                            .zip(p_slice.chunks_exact(k))
                            .enumerate()
                        {
                            let wi = w_slice.map_or(1.0, |ws| ws[i]);
                            for h in 0..k {
                                let wr = wi * r[h];
                                m[h] += wr;
                                let mu_h = &mut mu[h * d..(h + 1) * d];
                                for j in 0..d {
                                    mu_h[j] = wr.mul_add(x[j], mu_h[j]);
                                }
                            }
                        }
                        (m, mu)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (m, mu) in partials {
                for h in 0..k {
                    self.mass[h] += m[h];
                }
                for (a, b) in self.f.means.iter_mut().zip(mu) {
                    *a += b;
                }
            }
        } else {
            for (i, (x, r)) in values
                .chunks_exact(d)
                .zip(self.f.posterior.chunks_exact(k))
                .enumerate()
            {
                let wi = obs_w.map_or(1.0, |ws| ws[i]);
                for h in 0..k {
                    let wr = wi * r[h];
                    self.mass[h] += wr;
                    let mu_h = &mut self.f.means[h * d..(h + 1) * d];
                    for j in 0..d {
                        mu_h[j] = wr.mul_add(x[j], mu_h[j]);
                    }
                }
            }
        }

        for h in 0..k {
            if self.mass[h] < 1e-10 {
                return false;
            }
            self.f.weights[h] = self.mass[h] / n_eff;
            let inv_m = 1.0 / self.mass[h];
            for v in &mut self.f.means[h * d..(h + 1) * d] {
                *v *= inv_m;
            }
        }

        // Pass 2: covariance (specialized diagonal vs full)
        let blocks = if cov.shared() { 1 } else { k };
        self.f.covariance.fill(0.0);

        if !cov.full() {
            let mut diag_acc = vec![0.0; blocks * d];
            if n_threads > 1 {
                let chunk = n.div_ceil(n_threads);
                let post = &self.f.posterior;
                let means = &self.f.means;
                let shared = cov.shared();
                let partials: Vec<Vec<f64>> = std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for t in 0..n_threads {
                        let lo = t * chunk;
                        let hi = ((t + 1) * chunk).min(n);
                        if lo >= hi {
                            continue;
                        }
                        let v_slice = &values[lo * d..hi * d];
                        let p_slice = &post[lo * k..hi * k];
                        let w_slice = obs_w.map(|ws| &ws[lo..hi]);
                        handles.push(sc.spawn(move || {
                            let mut acc = vec![0.0; blocks * d];
                            for (i, (x, r)) in v_slice
                                .chunks_exact(d)
                                .zip(p_slice.chunks_exact(k))
                                .enumerate()
                            {
                                let wi = w_slice.map_or(1.0, |ws| ws[i]);
                                for h in 0..k {
                                    let wr = wi * r[h];
                                    let b = if shared { 0 } else { h * d };
                                    let mu_h = &means[h * d..(h + 1) * d];
                                    let dst = &mut acc[b..b + d];
                                    for j in 0..d {
                                        let diff = x[j] - mu_h[j];
                                        dst[j] = (diff * diff).mul_add(wr, dst[j]);
                                    }
                                }
                            }
                            acc
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for acc in partials {
                    for (a, b) in diag_acc.iter_mut().zip(acc) {
                        *a += b;
                    }
                }
            } else {
                let shared = cov.shared();
                for (i, (x, r)) in values
                    .chunks_exact(d)
                    .zip(self.f.posterior.chunks_exact(k))
                    .enumerate()
                {
                    let wi = obs_w.map_or(1.0, |ws| ws[i]);
                    for h in 0..k {
                        let wr = wi * r[h];
                        let b = if shared { 0 } else { h * d };
                        let mu_h = &self.f.means[h * d..(h + 1) * d];
                        let dst = &mut diag_acc[b..b + d];
                        for j in 0..d {
                            let diff = x[j] - mu_h[j];
                            dst[j] = (diff * diff).mul_add(wr, dst[j]);
                        }
                    }
                }
            }

            let half_d_ln_tau = 0.5 * d as f64 * std::f64::consts::TAU.ln();
            for b_idx in 0..blocks {
                let z = if cov.shared() {
                    n_eff
                } else {
                    self.mass[b_idx]
                };
                let inv_z = 1.0 / z;
                for j in 0..d {
                    let v = diag_acc[b_idx * d + j] * inv_z + ridge;
                    if !v.is_finite() || v <= 0.0 {
                        return false;
                    }
                    self.f.covariance[b_idx * d * d + j * d + j] = v;
                    self.inv_var[b_idx * d + j] = 1.0 / v;
                }
            }
            for h in 0..k {
                let b_idx = if cov.shared() { 0 } else { h };
                let mut logdet = 0.0;
                for j in 0..d {
                    logdet += self.f.covariance[b_idx * d * d + j * d + j].ln();
                }
                self.constant[h] = self.f.weights[h].ln() - half_d_ln_tau - 0.5 * logdet;
            }
        } else {
            let shared = cov.shared();
            if n_threads > 1 {
                let chunk = n.div_ceil(n_threads);
                let post = &self.f.posterior;
                let means = &self.f.means;
                let cov_len = self.f.covariance.len();
                let partials: Vec<Vec<f64>> = std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for t in 0..n_threads {
                        let lo = t * chunk;
                        let hi = ((t + 1) * chunk).min(n);
                        if lo >= hi {
                            continue;
                        }
                        let v_slice = &values[lo * d..hi * d];
                        let p_slice = &post[lo * k..hi * k];
                        let w_slice = obs_w.map(|ws| &ws[lo..hi]);
                        handles.push(sc.spawn(move || {
                            let mut acc = vec![0.0; cov_len];
                            let mut work = vec![0.0; d];
                            for (i, (x, r)) in v_slice
                                .chunks_exact(d)
                                .zip(p_slice.chunks_exact(k))
                                .enumerate()
                            {
                                let wi = w_slice.map_or(1.0, |ws| ws[i]);
                                for h in 0..k {
                                    let wr = wi * r[h];
                                    let b = if shared { 0 } else { h * d * d };
                                    let mu_h = &means[h * d..(h + 1) * d];
                                    for j in 0..d {
                                        work[j] = x[j] - mu_h[j];
                                    }
                                    for r_i in 0..d {
                                        let w_ri = wr * work[r_i];
                                        let row = &mut acc[b + r_i * d..b + r_i * d + r_i + 1];
                                        for c_j in 0..=r_i {
                                            row[c_j] = w_ri.mul_add(work[c_j], row[c_j]);
                                        }
                                    }
                                }
                            }
                            acc
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for acc in partials {
                    for (a, b) in self.f.covariance.iter_mut().zip(acc) {
                        *a += b;
                    }
                }
            } else {
                for (i, (x, r)) in values
                    .chunks_exact(d)
                    .zip(self.f.posterior.chunks_exact(k))
                    .enumerate()
                {
                    let wi = obs_w.map_or(1.0, |ws| ws[i]);
                    for h in 0..k {
                        let wr = wi * r[h];
                        let b = if shared { 0 } else { h * d * d };
                        let mu_h = &self.f.means[h * d..(h + 1) * d];
                        for j in 0..d {
                            self.work[j] = x[j] - mu_h[j];
                        }
                        for r_i in 0..d {
                            let w_ri = wr * self.work[r_i];
                            let row = &mut self.f.covariance[b + r_i * d..b + r_i * d + r_i + 1];
                            for c_j in 0..=r_i {
                                row[c_j] = w_ri.mul_add(self.work[c_j], row[c_j]);
                            }
                        }
                    }
                }
            }

            let half_d_ln_tau = 0.5 * d as f64 * std::f64::consts::TAU.ln();
            for b_idx in 0..blocks {
                let z = if shared { n_eff } else { self.mass[b_idx] };
                let inv_z = 1.0 / z;
                let a = &mut self.f.covariance[b_idx * d * d..(b_idx + 1) * d * d];
                for i in 0..d {
                    for j in 0..=i {
                        let v = a[i * d + j] * inv_z;
                        a[i * d + j] = v;
                        a[j * d + i] = v;
                    }
                    a[i * d + i] += ridge;
                }
                let chol = &mut self.chol[b_idx * d * d..(b_idx + 1) * d * d];
                let inv_c = &mut self.inv_chol[b_idx * d * d..(b_idx + 1) * d * d];
                if !cholesky_and_inv(a, d, chol, inv_c) {
                    return false;
                }
            }
            for h in 0..k {
                let b_idx = if shared { 0 } else { h };
                let chol = &self.chol[b_idx * d * d..(b_idx + 1) * d * d];
                let logdet: f64 = (0..d).map(|i| chol[i * d + i].ln()).sum();
                self.constant[h] = self.f.weights[h].ln() - half_d_ln_tau - logdet;
            }
        }
        self.initialized_params = true;
        true
    }

    /// Exact Little & Rubin FIML M-step for incomplete Gaussian mixtures under MAR.
    fn maximize_normal_fiml(
        &mut self,
        values: &[f64],
        cov: Cov,
        obs_w: Option<&[f64]>,
        ridge: f64,
    ) -> bool {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n_eff = self.s.n_eff;
        let blocks = if cov.shared() { 1 } else { k };

        self.mass.fill(0.0);
        for (i, r) in self.f.posterior.chunks_exact(k).enumerate() {
            let wi = obs_w.map_or(1.0, |ws| ws[i]);
            for h in 0..k {
                self.mass[h] += wi * r[h];
            }
        }
        for h in 0..k {
            if self.mass[h] < 1e-10 {
                return false;
            }
            self.f.weights[h] = self.mass[h] / n_eff;
        }

        if !self.initialized_params {
            // Iteration 1: initialize means & diagonal variances from observed entries only.
            let mut obs_mass = vec![0.0; k * d];
            self.f.means.fill(0.0);
            for (i, (x, r)) in values
                .chunks_exact(d)
                .zip(self.f.posterior.chunks_exact(k))
                .enumerate()
            {
                let wi = obs_w.map_or(1.0, |ws| ws[i]);
                for h in 0..k {
                    let wr = wi * r[h];
                    for j in 0..d {
                        if !x[j].is_nan() {
                            obs_mass[h * d + j] += wr;
                            self.f.means[h * d + j] += wr * x[j];
                        }
                    }
                }
            }
            for h in 0..k {
                for j in 0..d {
                    let m = obs_mass[h * d + j];
                    if m > 1e-12 {
                        self.f.means[h * d + j] /= m;
                    }
                }
            }
            self.f.covariance.fill(0.0);
            let mut var_mass = vec![0.0; blocks * d];
            for (i, (x, r)) in values
                .chunks_exact(d)
                .zip(self.f.posterior.chunks_exact(k))
                .enumerate()
            {
                let wi = obs_w.map_or(1.0, |ws| ws[i]);
                for h in 0..k {
                    let wr = wi * r[h];
                    let b = if cov.shared() { 0 } else { h };
                    for j in 0..d {
                        if !x[j].is_nan() {
                            let diff = x[j] - self.f.means[h * d + j];
                            self.f.covariance[b * d * d + j * d + j] += wr * diff * diff;
                            var_mass[b * d + j] += wr;
                        }
                    }
                }
            }
            for b in 0..blocks {
                for j in 0..d {
                    let vm = var_mass[b * d + j].max(1.0);
                    let v = self.f.covariance[b * d * d + j * d + j] / vm + ridge;
                    self.f.covariance[b * d * d + j * d + j] = v;
                    if !cov.full() {
                        self.inv_var[b * d + j] = 1.0 / v;
                    }
                }
                if cov.full() {
                    let a = &self.f.covariance[b * d * d..(b + 1) * d * d];
                    let chol = &mut self.chol[b * d * d..(b + 1) * d * d];
                    let inv_c = &mut self.inv_chol[b * d * d..(b + 1) * d * d];
                    if !cholesky_and_inv(a, d, chol, inv_c) {
                        return false;
                    }
                }
            }
            self.initialized_params = true;
            return true;
        }

        // Exact conditional expectation EM M-step using previous means & covariance.
        let old_means = self.f.means.clone();
        let old_cov = self.f.covariance.clone();
        let mut new_means = vec![0.0; k * d];
        let mut new_cov = vec![0.0; blocks * d * d];

        let mut obs_idx = Vec::with_capacity(d);
        let mut mis_idx = Vec::with_capacity(d);
        let mut x_hat = vec![0.0; d];

        for (i, (x, r)) in values
            .chunks_exact(d)
            .zip(self.f.posterior.chunks_exact(k))
            .enumerate()
        {
            let wi = obs_w.map_or(1.0, |ws| ws[i]);
            obs_idx.clear();
            mis_idx.clear();
            for (j, &v) in x.iter().enumerate() {
                if v.is_nan() {
                    mis_idx.push(j);
                } else {
                    obs_idx.push(j);
                }
            }

            for h in 0..k {
                let wr = wi * r[h];
                let b = if cov.shared() { 0 } else { h };
                let mu_old = &old_means[h * d..(h + 1) * d];
                let sig_old = &old_cov[b * d * d..(b + 1) * d * d];

                if mis_idx.is_empty() {
                    for j in 0..d {
                        let diff = x[j] - mu_old[j];
                        new_means[h * d + j] += wr * x[j];
                        x_hat[j] = diff;
                    }
                    let dst = &mut new_cov[b * d * d..(b + 1) * d * d];
                    if cov.full() {
                        for r_i in 0..d {
                            for c_j in 0..=r_i {
                                dst[r_i * d + c_j] += wr * x_hat[r_i] * x_hat[c_j];
                            }
                        }
                    } else {
                        for j in 0..d {
                            dst[j * d + j] += wr * x_hat[j] * x_hat[j];
                        }
                    }
                } else if !cov.full() {
                    // Diagonal: E[x_m | x_o] = mu_m, Var(x_m | x_o) = sig_mm
                    for j in 0..d {
                        if x[j].is_nan() {
                            new_means[h * d + j] += wr * mu_old[j];
                            new_cov[b * d * d + j * d + j] += wr * sig_old[j * d + j];
                        } else {
                            new_means[h * d + j] += wr * x[j];
                            let diff = x[j] - mu_old[j];
                            new_cov[b * d * d + j * d + j] += wr * diff * diff;
                        }
                    }
                } else {
                    // Full covariance: exact Gaussian conditional expectation & covariance
                    let no = obs_idx.len();
                    let nm = mis_idx.len();
                    let mut s_oo = Mat::<f64>::zeros(no, no);
                    let mut diff_o = VecD::<f64>::zeros(no);
                    for (a, &oa) in obs_idx.iter().enumerate() {
                        diff_o[a] = x[oa] - mu_old[oa];
                        for (c, &oc) in obs_idx.iter().enumerate() {
                            s_oo[(a, c)] = sig_old[oa * d + oc];
                        }
                    }
                    let chol_oo = match s_oo.cholesky() {
                        Some(ch) => ch,
                        None => return false,
                    };
                    let sol_o = chol_oo.solve(&diff_o);
                    let mut s_mo = Mat::<f64>::zeros(nm, no);
                    for (a, &ma) in mis_idx.iter().enumerate() {
                        for (c, &oc) in obs_idx.iter().enumerate() {
                            s_mo[(a, c)] = sig_old[ma * d + oc];
                        }
                    }
                    let shift_m = &s_mo * &sol_o;
                    // Centered imputed vector (x_hat - mu_old)
                    for (a, &oa) in obs_idx.iter().enumerate() {
                        x_hat[oa] = diff_o[a];
                        new_means[h * d + oa] += wr * x[oa];
                    }
                    for (a, &ma) in mis_idx.iter().enumerate() {
                        x_hat[ma] = shift_m[a];
                        new_means[h * d + ma] += wr * (mu_old[ma] + shift_m[a]);
                    }
                    let dst = &mut new_cov[b * d * d..(b + 1) * d * d];
                    for r_i in 0..d {
                        for c_j in 0..=r_i {
                            dst[r_i * d + c_j] += wr * x_hat[r_i] * x_hat[c_j];
                        }
                    }
                    // Add conditional covariance Cov(x_M | x_O) = S_MM - S_MO S_OO^{-1} S_OM
                    let mut s_om = s_mo.transpose();
                    chol_oo.solve_mut(&mut s_om);
                    let cond_mm = &s_mo * &s_om;
                    for (a, &ma) in mis_idx.iter().enumerate() {
                        for (c, &mc) in mis_idx.iter().enumerate() {
                            let val = sig_old[ma * d + mc] - cond_mm[(a, c)];
                            if ma >= mc {
                                dst[ma * d + mc] += wr * val;
                            }
                        }
                    }
                }
            }
        }

        // Apply exact parallel-axis shift for (mu_new - mu_old)
        for h in 0..k {
            let inv_m = 1.0 / self.mass[h];
            for j in 0..d {
                new_means[h * d + j] *= inv_m;
            }
            let b = if cov.shared() { 0 } else { h };
            let dst = &mut new_cov[b * d * d..(b + 1) * d * d];
            if cov.full() {
                for r_i in 0..d {
                    let dr = new_means[h * d + r_i] - old_means[h * d + r_i];
                    for c_j in 0..=r_i {
                        let dc = new_means[h * d + c_j] - old_means[h * d + c_j];
                        dst[r_i * d + c_j] -= self.mass[h] * dr * dc;
                    }
                }
            } else {
                for j in 0..d {
                    let dj = new_means[h * d + j] - old_means[h * d + j];
                    dst[j * d + j] -= self.mass[h] * dj * dj;
                }
            }
        }

        self.f.means = new_means;
        self.f.covariance = new_cov;
        for b_idx in 0..blocks {
            let z = if cov.shared() {
                n_eff
            } else {
                self.mass[b_idx]
            };
            let inv_z = 1.0 / z;
            let a = &mut self.f.covariance[b_idx * d * d..(b_idx + 1) * d * d];
            if cov.full() {
                for i in 0..d {
                    for j in 0..=i {
                        let v = a[i * d + j] * inv_z;
                        a[i * d + j] = v;
                        a[j * d + i] = v;
                    }
                    a[i * d + i] += ridge;
                }
                let chol = &mut self.chol[b_idx * d * d..(b_idx + 1) * d * d];
                let inv_c = &mut self.inv_chol[b_idx * d * d..(b_idx + 1) * d * d];
                if !cholesky_and_inv(a, d, chol, inv_c) {
                    return false;
                }
            } else {
                for j in 0..d {
                    let v = a[j * d + j] * inv_z + ridge;
                    if !v.is_finite() || v <= 0.0 {
                        return false;
                    }
                    a[j * d + j] = v;
                    self.inv_var[b_idx * d + j] = 1.0 / v;
                }
            }
        }
        true
    }

    pub(crate) fn expect(&mut self) -> f64 {
        let k = self.f.weights.len();
        let d = self.s.d;
        match &self.s.data {
            Data::Cat {
                codes, has_missing, ..
            } => {
                let patterns = self.s.patterns.as_ref().filter(|_| self.grouped);
                let (row_codes, rows) = match patterns {
                    Some(p) => (p.codes.as_slice(), p.counts.len()),
                    None => (codes.as_slice(), self.s.n),
                };
                let probs = &self.f.probabilities;
                let weights = &self.f.weights;
                if *has_missing {
                    for ((x, r), ll) in row_codes
                        .chunks_exact(d)
                        .zip(self.f.posterior[..rows * k].chunks_exact_mut(k))
                        .zip(&mut self.ll[..rows])
                    {
                        r.copy_from_slice(weights);
                        for &j in x {
                            if j != MISSING_CODE {
                                let pr = &probs[j * k..][..k];
                                for (a, &b) in r.iter_mut().zip(pr) {
                                    *a *= b;
                                }
                            }
                        }
                        let z: f64 = r.iter().sum();
                        if z > 1e-280 {
                            *ll = z.ln();
                            let inv = 1.0 / z;
                            for a in r {
                                *a *= inv;
                            }
                        } else {
                            for (h, v) in r.iter_mut().enumerate() {
                                let mut s_log = weights[h].ln();
                                for &j in x {
                                    if j != MISSING_CODE {
                                        s_log += probs[j * k + h].ln();
                                    }
                                }
                                *v = s_log;
                            }
                            *ll = normalize_log(r);
                        }
                    }
                } else {
                    for ((x, r), ll) in row_codes
                        .chunks_exact(d)
                        .zip(self.f.posterior[..rows * k].chunks_exact_mut(k))
                        .zip(&mut self.ll[..rows])
                    {
                        r.copy_from_slice(weights);
                        for &j in x {
                            let pr = &probs[j * k..][..k];
                            for (a, &b) in r.iter_mut().zip(pr) {
                                *a *= b;
                            }
                        }
                        let z: f64 = r.iter().sum();
                        if z > 1e-280 {
                            *ll = z.ln();
                            let inv = 1.0 / z;
                            for a in r {
                                *a *= inv;
                            }
                        } else {
                            for (h, v) in r.iter_mut().enumerate() {
                                *v = weights[h].ln()
                                    + x.iter().map(|&j| probs[j * k + h].ln()).sum::<f64>();
                            }
                            *ll = normalize_log(r);
                        }
                    }
                }
                match patterns {
                    Some(p) => self.ll[..rows]
                        .iter()
                        .zip(&p.counts)
                        .map(|(&a, &b)| a * b)
                        .sum(),
                    None => match &self.s.weights {
                        Some(ws) => self.ll[..rows].iter().zip(ws).map(|(&a, &w)| a * w).sum(),
                        None => self.ll[..rows].iter().sum(),
                    },
                }
            }
            Data::Normal {
                values,
                cov,
                has_missing,
            } => {
                if *has_missing {
                    self.expect_normal_fiml(values, *cov)
                } else {
                    self.expect_normal_complete(values, *cov)
                }
            }
        }
    }

    fn expect_normal_complete(&mut self, values: &[f64], cov: Cov) -> f64 {
        let k = self.f.weights.len();
        let d = self.s.d;
        let n = self.s.n;
        let shared = cov.shared();
        let full = cov.full();

        // Ensure precomputed inverse covariance / constants are populated even if called directly from inference.rs
        if !self.initialized_params {
            let blocks = if shared { 1 } else { k };
            let half_d_ln_tau = 0.5 * d as f64 * std::f64::consts::TAU.ln();
            if !full {
                for b_idx in 0..blocks {
                    for j in 0..d {
                        let v = self.f.covariance[b_idx * d * d + j * d + j];
                        if !v.is_finite() || v <= 0.0 {
                            return f64::NAN;
                        }
                        self.inv_var[b_idx * d + j] = 1.0 / v;
                    }
                }
                for h in 0..k {
                    let b_idx = if shared { 0 } else { h };
                    let logdet: f64 = (0..d)
                        .map(|j| self.f.covariance[b_idx * d * d + j * d + j].ln())
                        .sum();
                    self.constant[h] = self.f.weights[h].ln() - half_d_ln_tau - 0.5 * logdet;
                }
            } else {
                for b_idx in 0..blocks {
                    let a = &self.f.covariance[b_idx * d * d..(b_idx + 1) * d * d];
                    let chol = &mut self.chol[b_idx * d * d..(b_idx + 1) * d * d];
                    let inv_c = &mut self.inv_chol[b_idx * d * d..(b_idx + 1) * d * d];
                    if !cholesky_and_inv(a, d, chol, inv_c) {
                        return f64::NAN;
                    }
                }
                for h in 0..k {
                    let b_idx = if shared { 0 } else { h };
                    let chol = &self.chol[b_idx * d * d..(b_idx + 1) * d * d];
                    let logdet: f64 = (0..d).map(|i| chol[i * d + i].ln()).sum();
                    self.constant[h] = self.f.weights[h].ln() - half_d_ln_tau - logdet;
                }
            }
        }

        let use_par = self.parallel_rows && n >= PARALLEL_ROW_THRESHOLD;
        let n_threads = if use_par {
            std::env::var("LCA_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&t| t >= 1)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                        .min(12)
                })
        } else {
            1
        };

        let means = &self.f.means;
        let constant = &self.constant;
        let inv_var = &self.inv_var;
        let inv_chol = &self.inv_chol;

        let eval_chunk =
            |v_slice: &[f64], p_slice: &mut [f64], ll_slice: &mut [f64], work: &mut [f64]| {
                if !full {
                    for ((x, r), ll) in v_slice
                        .chunks_exact(d)
                        .zip(p_slice.chunks_exact_mut(k))
                        .zip(ll_slice.iter_mut())
                    {
                        for (h, rv) in r.iter_mut().enumerate() {
                            let mu_h = &means[h * d..(h + 1) * d];
                            let iv_h = if shared {
                                &inv_var[0..d]
                            } else {
                                &inv_var[h * d..(h + 1) * d]
                            };
                            let mut q = 0.0;
                            for j in 0..d {
                                let diff = x[j] - mu_h[j];
                                q = (diff * diff).mul_add(iv_h[j], q);
                            }
                            *rv = constant[h] - 0.5 * q;
                        }
                        *ll = normalize_log(r);
                    }
                } else {
                    for ((x, r), ll) in v_slice
                        .chunks_exact(d)
                        .zip(p_slice.chunks_exact_mut(k))
                        .zip(ll_slice.iter_mut())
                    {
                        for (h, rv) in r.iter_mut().enumerate() {
                            let mu_h = &means[h * d..(h + 1) * d];
                            let ic = if shared {
                                &inv_chol[0..d * d]
                            } else {
                                &inv_chol[h * d * d..(h + 1) * d * d]
                            };
                            for j in 0..d {
                                work[j] = x[j] - mu_h[j];
                            }
                            let mut q = 0.0;
                            for i in 0..d {
                                let ic_row = &ic[i * d..i * d + i + 1];
                                let mut z = 0.0;
                                for j in 0..=i {
                                    z = ic_row[j].mul_add(work[j], z);
                                }
                                q = z.mul_add(z, q);
                            }
                            *rv = constant[h] - 0.5 * q;
                        }
                        *ll = normalize_log(r);
                    }
                }
            };

        if n_threads > 1 {
            let chunk = n.div_ceil(n_threads);
            let post_chunks = self.f.posterior.chunks_mut(chunk * k);
            let ll_chunks = self.ll.chunks_mut(chunk);
            let val_chunks = values.chunks(chunk * d);
            std::thread::scope(|sc| {
                for ((vc, pc), lc) in val_chunks.zip(post_chunks).zip(ll_chunks) {
                    sc.spawn(move || {
                        let mut work = vec![0.0; d];
                        eval_chunk(vc, pc, lc, &mut work);
                    });
                }
            });
        } else {
            eval_chunk(values, &mut self.f.posterior, &mut self.ll, &mut self.work);
        }

        match &self.s.weights {
            Some(ws) => self.ll.iter().zip(ws).map(|(&a, &w)| a * w).sum(),
            None => self.ll.iter().sum(),
        }
    }

    fn expect_normal_fiml(&mut self, values: &[f64], cov: Cov) -> f64 {
        let k = self.f.weights.len();
        let d = self.s.d;
        let shared = cov.shared();
        let full = cov.full();
        let ln_tau = std::f64::consts::TAU.ln();
        let mut obs_idx = Vec::with_capacity(d);

        for ((x, r), ll) in values
            .chunks_exact(d)
            .zip(self.f.posterior.chunks_exact_mut(k))
            .zip(&mut self.ll)
        {
            obs_idx.clear();
            for (j, &v) in x.iter().enumerate() {
                if !v.is_nan() {
                    obs_idx.push(j);
                }
            }
            let no = obs_idx.len();
            let half_no_ln_tau = 0.5 * no as f64 * ln_tau;

            if !full {
                for (h, rv) in r.iter_mut().enumerate() {
                    let b = if shared { 0 } else { h };
                    let mu_h = &self.f.means[h * d..(h + 1) * d];
                    let sig = &self.f.covariance[b * d * d..(b + 1) * d * d];
                    let mut logdet = 0.0;
                    let mut q = 0.0;
                    for &j in &obs_idx {
                        let v = sig[j * d + j];
                        if !v.is_finite() || v <= 0.0 {
                            return f64::NAN;
                        }
                        logdet += v.ln();
                        let diff = x[j] - mu_h[j];
                        q += diff * diff / v;
                    }
                    *rv = self.f.weights[h].ln() - half_no_ln_tau - 0.5 * (logdet + q);
                }
            } else {
                for (h, rv) in r.iter_mut().enumerate() {
                    let b = if shared { 0 } else { h };
                    let mu_h = &self.f.means[h * d..(h + 1) * d];
                    let sig = &self.f.covariance[b * d * d..(b + 1) * d * d];
                    let mut s_oo = Mat::<f64>::zeros(no, no);
                    let mut diff_o = VecD::<f64>::zeros(no);
                    for (a, &oa) in obs_idx.iter().enumerate() {
                        diff_o[a] = x[oa] - mu_h[oa];
                        for (c, &oc) in obs_idx.iter().enumerate() {
                            s_oo[(a, c)] = sig[oa * d + oc];
                        }
                    }
                    let chol = match s_oo.cholesky() {
                        Some(ch) => ch,
                        None => return f64::NAN,
                    };
                    let l_mat = chol.l();
                    let mut logdet = 0.0;
                    for a in 0..no {
                        logdet += l_mat[(a, a)].ln();
                    }
                    let mut z = vec![0.0; no];
                    let mut q = 0.0;
                    for a in 0..no {
                        let mut s_val = diff_o[a];
                        for c in 0..a {
                            s_val -= l_mat[(a, c)] * z[c];
                        }
                        z[a] = s_val / l_mat[(a, a)];
                        q += z[a] * z[a];
                    }
                    *rv = self.f.weights[h].ln() - half_no_ln_tau - logdet - 0.5 * q;
                }
            }
            *ll = normalize_log(r);
        }

        match &self.s.weights {
            Some(ws) => self.ll.iter().zip(ws).map(|(&a, &w)| a * w).sum(),
            None => self.ll.iter().sum(),
        }
    }

    fn run(
        mut self,
        o: Options,
        external_init: Option<&[f64]>,
        validate_ext: bool,
    ) -> std::result::Result<Fit, &'static str> {
        if let Data::Normal {
            values,
            cov,
            has_missing: false,
        } = &self.s.data
        {
            return self.run_normal_complete_fused(values, *cov, o, external_init, validate_ext);
        }
        for i in 1..=o.iterations {
            let ok = if i == 1 {
                if let Some(ext) = external_init {
                    self.maximize_from_external(ext, o.ridge, validate_ext)?
                } else {
                    self.maximize(o.ridge)
                }
            } else {
                self.maximize(o.ridge)
            };
            if !ok {
                return Err("degenerate start");
            }
            if self.s.patterns.is_some() {
                self.grouped = true;
            }
            let ll = self.expect();
            if !ll.is_finite() {
                return Err("degenerate start");
            }
            let f = &mut self.f;
            f.converged = (ll - f.loglik).abs() <= o.tol * (1.0 + ll.abs());
            f.loglik = ll;
            f.iterations = i;
            if f.converged {
                break;
            }
        }
        Ok(self.finalize(false))
    }

    fn finalize(self, keep_grouped: bool) -> Fit {
        let mut f = self.f;
        let k = f.weights.len();
        if !keep_grouped && let Some(p) = &self.s.patterns {
            // Compute entropy & AvePP on compact unique patterns BEFORE expanding U -> N!
            let pat_post = std::mem::take(&mut f.posterior);
            populate_diagnostics_from_slice(&mut f, self.s, &pat_post, Some(&p.counts));
            let mut full_post = vec![0.0; self.s.n * k];
            if self.s.n >= 32_768 {
                full_post
                    .par_chunks_mut(4_096 * k)
                    .zip(p.index.par_chunks(4_096))
                    .for_each(|(dst_chunk, idx_chunk)| {
                        for (dst, &j) in dst_chunk.chunks_exact_mut(k).zip(idx_chunk) {
                            dst.copy_from_slice(&pat_post[j * k..(j + 1) * k]);
                        }
                    });
            } else {
                for (dst, &j) in full_post.chunks_exact_mut(k).zip(&p.index) {
                    dst.copy_from_slice(&pat_post[j * k..(j + 1) * k]);
                }
            }
            f.posterior = full_post;
            return f;
        }
        if !keep_grouped {
            populate_diagnostics(&mut f, self.s);
        }
        f
    }
}

fn finalize_fit_scalars(f: &mut Fit, s: &Sample, neg_ent: f64, avepp: Vec<f64>) {
    let n = s.n_eff;
    let k = f.weights.len();
    let p = f.parameters as f64;
    let neg2ll = -2.0 * f.loglik;

    f.aic = neg2ll + 2.0 * p;
    f.aic3 = neg2ll + 3.0 * p;
    f.caic = neg2ll + p * (n.ln() + 1.0);
    f.bic = neg2ll + p * n.ln();
    f.sabic = neg2ll + p * ((n + 2.0) / 24.0).ln();
    f.avepp = avepp;
    f.icl = f.bic + 2.0 * neg_ent;
    f.entropy = if k == 1 {
        1.0
    } else {
        (1.0 - neg_ent / (n * (k as f64).ln())).clamp(0.0, 1.0)
    };
    f.min_class_prop = f.weights.iter().copied().fold(f64::INFINITY, f64::min);
    f.n_effective = n;
    f.obs_weights = s.weights.clone();
}

fn populate_diagnostics_from_slice(
    f: &mut Fit,
    s: &Sample,
    post: &[f64],
    row_weights: Option<&[f64]>,
) {
    let k = f.weights.len();
    let mut neg_ent = 0.0;
    let mut avepp = vec![0.0; k * k];
    let mut mode_mass = vec![0.0; k];
    for (i, r) in post.chunks_exact(k).enumerate() {
        let wi = row_weights.map_or(1.0, |ws| ws[i]);
        let mode = argmax(r);
        mode_mass[mode] += wi;
        for (h, &prob) in r.iter().enumerate() {
            if prob > 0.0 {
                neg_ent -= wi * prob * prob.ln();
            }
            avepp[mode * k + h] += wi * prob;
        }
    }
    for a in 0..k {
        if mode_mass[a] > 0.0 {
            let inv = 1.0 / mode_mass[a];
            for h in 0..k {
                avepp[a * k + h] *= inv;
            }
        }
    }
    finalize_fit_scalars(f, s, neg_ent, avepp);
}

fn populate_diagnostics(f: &mut Fit, s: &Sample) {
    let post = std::mem::take(&mut f.posterior);
    populate_diagnostics_from_slice(f, s, &post, s.weights.as_deref());
    f.posterior = post;
}

pub(crate) fn validate(s: &Sample, k: usize, o: Options) -> Result<()> {
    if k == 0
        || k > s.n
        || o.starts == 0
        || o.iterations == 0
        || !o.tol.is_finite()
        || o.tol < 0.0
        || !o.ridge.is_finite()
        || o.ridge <= 0.0
    {
        return Err("invalid fit options or class count");
    }
    Ok(())
}

/// Deterministic EM initialized from an explicit `N x K` row-major responsibility matrix.
pub fn initialized(s: &Sample, k: usize, o: Options, posterior: &[f64]) -> Result<Fit> {
    validate(s, k, o)?;
    if posterior.len() != s.n * k {
        return Err("invalid initial responsibilities");
    }
    let grouped_init = s.patterns.is_some();
    let e = Engine::new(s, k, grouped_init, true);
    e.run(o, Some(posterior), true)
}

/// K-means++ center selection for Gaussian samples (handles NaNs via pairwise observed squared distance).
fn kmeans_pp_centers(values: &[f64], n: usize, d: usize, k: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut centers = Vec::with_capacity(k);
    centers.push(rng.random_range(0..n));
    if k == 1 {
        return centers;
    }
    let mut min_dist = vec![f64::INFINITY; n];
    for c_idx in 1..k {
        let last = centers[c_idx - 1];
        let c_row = &values[last * d..(last + 1) * d];
        let mut total = 0.0;
        for (i, dist_slot) in min_dist.iter_mut().enumerate() {
            let x = &values[i * d..(i + 1) * d];
            let mut sq = 0.0;
            let mut obs = 0usize;
            for t in 0..d {
                let a = x[t];
                let b = c_row[t];
                if !a.is_nan() && !b.is_nan() {
                    let diff = a - b;
                    sq += diff * diff;
                    obs += 1;
                }
            }
            let d2 = if obs > 0 {
                sq * (d as f64 / obs as f64)
            } else {
                0.0
            };
            if d2 < *dist_slot {
                *dist_slot = d2;
            }
            total += *dist_slot;
        }
        if total <= 0.0 || !total.is_finite() {
            centers.push(rng.random_range(0..n));
        } else {
            let mut u = rng.random::<f64>() * total;
            let mut chosen = n - 1;
            for (i, &dist_val) in min_dist.iter().enumerate() {
                u -= dist_val;
                if u <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            centers.push(chosen);
        }
    }
    centers
}

/// Multi-start parallel EM estimation for a single class count `k`.
pub fn fit(s: &Sample, k: usize, o: Options) -> Result<Fit> {
    validate(s, k, o)?;
    let n_starts = if k == 1 { 1 } else { o.starts };
    let grouped_init = s.patterns.is_some();
    let parallel_rows = n_starts == 1;

    let best = (0..n_starts)
        .into_par_iter()
        .filter_map(|start_idx| {
            let mut rng = StdRng::seed_from_u64(o.seed.wrapping_add(start_idx as u64));
            let mut e = Engine::new(s, k, grouped_init, parallel_rows);
            match &s.data {
                Data::Cat { .. } => {
                    for r in e.f.posterior.chunks_exact_mut(k) {
                        let h = rng.random_range(0..k);
                        r.fill(0.01 / k as f64);
                        r[h] += 0.99;
                    }
                }
                Data::Normal { values, .. } => {
                    if start_idx % 3 == 2 {
                        for r in e.f.posterior.chunks_exact_mut(k) {
                            let h = rng.random_range(0..k);
                            r.fill(0.01 / k as f64);
                            r[h] += 0.99;
                        }
                    } else {
                        let centers = if start_idx % 3 == 0 {
                            rand::seq::index::sample(&mut rng, s.n, k).into_vec()
                        } else {
                            kmeans_pp_centers(values, s.n, s.d, k, &mut rng)
                        };
                        for (i, r) in e.f.posterior.chunks_exact_mut(k).enumerate() {
                            let x = &values[i * s.d..(i + 1) * s.d];
                            let mut best_h = 0;
                            let mut best_d = f64::INFINITY;
                            for (h, &c_idx) in centers.iter().enumerate() {
                                let c_row = &values[c_idx * s.d..(c_idx + 1) * s.d];
                                let mut sq = 0.0;
                                let mut obs = 0usize;
                                for t in 0..s.d {
                                    if !x[t].is_nan() && !c_row[t].is_nan() {
                                        let diff = x[t] - c_row[t];
                                        sq += diff * diff;
                                        obs += 1;
                                    }
                                }
                                let dist = if obs > 0 {
                                    sq / obs as f64
                                } else {
                                    f64::INFINITY
                                };
                                if dist < best_d {
                                    best_d = dist;
                                    best_h = h;
                                }
                            }
                            r.fill(0.01 / k as f64);
                            r[best_h] += 0.99;
                        }
                    }
                }
            }
            // Keep grouped posterior compact during parallel multi-start search
            for iter in 1..=o.iterations {
                if !e.maximize(o.ridge) {
                    return None;
                }
                if s.patterns.is_some() {
                    e.grouped = true;
                }
                let ll = e.expect();
                if !ll.is_finite() {
                    return None;
                }
                let f = &mut e.f;
                f.converged = (ll - f.loglik).abs() <= o.tol * (1.0 + ll.abs());
                f.loglik = ll;
                f.iterations = iter;
                if f.converged {
                    break;
                }
            }
            Some((start_idx, e.finalize(grouped_init)))
        })
        .max_by(|a, b| a.1.loglik.total_cmp(&b.1.loglik).then(b.0.cmp(&a.0)))
        .map(|v| v.1)
        .ok_or("all starts failed")?;

    if grouped_init {
        let mut f = best;
        if let Some(p) = &s.patterns {
            let mut full_post = vec![0.0; s.n * k];
            for (i, &j) in p.index.iter().enumerate() {
                full_post[i * k..(i + 1) * k].copy_from_slice(&f.posterior[j * k..(j + 1) * k]);
            }
            f.posterior = full_post;
        }
        populate_diagnostics(&mut f, s);
        Ok(f)
    } else {
        Ok(best)
    }
}
