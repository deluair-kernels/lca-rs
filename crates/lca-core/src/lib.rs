//! Complete-case latent mixtures and mixed-feature clustering.
use nalgebra::{DMatrix as Mat, DVector as VecD};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;
mod auxiliary;
mod inference;
mod tree;
pub use auxiliary::*;
pub use inference::*;
pub use tree::*;

pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cov {
    EEI,
    VVI,
    EEE,
    VVV,
}
impl Cov {
    fn shared(self) -> bool {
        matches!(self, Self::EEI | Self::EEE)
    }
    fn full(self) -> bool {
        matches!(self, Self::EEE | Self::VVV)
    }
}
#[derive(Clone)]
enum Data {
    Cat {
        codes: Vec<usize>,
        offset: Vec<usize>,
    },
    Normal {
        values: Vec<f64>,
        cov: Cov,
    },
}
#[derive(Clone)]
struct Patterns {
    codes: Vec<usize>,
    index: Vec<usize>,
    counts: Vec<f64>,
}
impl Patterns {
    fn group(codes: &[usize], d: usize) -> Option<Self> {
        let mut map = std::collections::HashMap::new();
        let mut unique = vec![];
        let mut index = vec![];
        let mut counts = vec![];
        for row in codes.chunks_exact(d) {
            let id = *map.entry(row).or_insert_with(|| {
                unique.extend_from_slice(row);
                counts.push(0.);
                counts.len() - 1
            });
            index.push(id);
            counts[id] += 1.;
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
    patterns: Option<Patterns>,
    data: Data,
    n: usize,
    d: usize,
}
impl Sample {
    pub fn categorical(mut codes: Vec<usize>, levels: &[usize]) -> Result<Self> {
        let d = levels.len();
        if d == 0 || codes.is_empty() || !codes.len().is_multiple_of(d) {
            return Err("invalid categorical dimensions");
        }
        let mut offset = vec![0usize];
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
            )
        }
        for (i, x) in codes.iter_mut().enumerate() {
            if *x >= levels[i % d] {
                return Err("category out of range");
            }
            *x += offset[i % d];
        }
        Ok(Self {
            patterns: Patterns::group(&codes, d),
            n: codes.len() / d,
            d,
            data: Data::Cat { codes, offset },
        })
    }
    pub fn gaussian(values: Vec<f64>, d: usize, cov: Cov) -> Result<Self> {
        if d == 0
            || values.is_empty()
            || !values.len().is_multiple_of(d)
            || values.iter().any(|v| !v.is_finite())
        {
            return Err("invalid Gaussian matrix");
        }
        Ok(Self {
            patterns: None,
            n: values.len() / d,
            d,
            data: Data::Normal { values, cov },
        })
    }
    fn parameters(&self, k: usize) -> usize {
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
#[derive(Clone, Copy)]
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
    pub bic: f64,
    pub sabic: f64,
    pub entropy: f64,
    pub iterations: usize,
    pub converged: bool,
}
impl Fit {
    pub fn labels(&self) -> Vec<usize> {
        self.posterior
            .chunks_exact(self.weights.len())
            .map(argmax)
            .collect()
    }
}
fn argmax(x: &[f64]) -> usize {
    (1..x.len()).fold(0, |a, b| if x[b] > x[a] { b } else { a })
}
fn normalize_log(x: &mut [f64]) -> f64 {
    let max = x[argmax(x)];
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v
    }
    for v in x {
        *v /= sum
    }
    max + sum.ln()
}
struct Engine<'a> {
    grouped: bool,
    s: &'a Sample,
    f: Fit,
    mass: Vec<f64>,
    chol: Vec<f64>,
    work: Vec<f64>,
    constant: Vec<f64>,
    ll: Vec<f64>,
}
impl<'a> Engine<'a> {
    fn new(s: &'a Sample, k: usize) -> Self {
        let (n, d) = (s.n, s.d);
        let (p, m, c) = match &s.data {
            Data::Cat { offset, .. } => (offset[d] * k, 0, 0),
            Data::Normal { cov, .. } => (0, k * d, d * d * if cov.shared() { 1 } else { k }),
        };
        Self {
            grouped: false,
            s,
            f: Fit {
                weights: vec![0.; k],
                posterior: vec![0.; n * k],
                probabilities: vec![0.; p],
                means: vec![0.; m],
                covariance: vec![0.; c],
                loglik: f64::NEG_INFINITY,
                parameters: s.parameters(k),
                bic: 0.,
                sabic: 0.,
                entropy: 0.,
                iterations: 0,
                converged: false,
            },
            mass: vec![0.; k],
            chol: vec![0.; c],
            work: vec![0.; d],
            constant: vec![0.; k],
            ll: vec![0.; n],
        }
    }
    fn maximize(&mut self, ridge: f64) -> bool {
        let f = &mut self.f;
        let k = f.weights.len();
        let d = self.s.d;
        let n = self.s.n as f64;
        let patterns = self.s.patterns.as_ref().filter(|_| self.grouped);
        if let Some(p) = patterns {
            for (r, n) in f.posterior.chunks_exact_mut(k).zip(&p.counts) {
                for v in r {
                    *v *= n
                }
            }
        }
        let rows = patterns.map_or(self.s.n, |p| p.counts.len());
        self.mass.fill(0.);
        for r in f.posterior[..rows * k].chunks_exact(k) {
            for (a, b) in self.mass.iter_mut().zip(r) {
                *a += b
            }
        }
        for ((w, &m), c) in f.weights.iter_mut().zip(&self.mass).zip(&mut self.constant) {
            if m < 1e-10 {
                return false;
            }
            *w = m / n;
            *c = 1. / m
        }
        match &self.s.data {
            Data::Cat { codes, .. } => {
                let codes = patterns.map_or(codes, |p| &p.codes);
                let p = &mut f.probabilities;
                p.fill(0.);
                for (x, r) in codes.chunks_exact(d).zip(f.posterior.chunks_exact(k)) {
                    for &j in x {
                        for (a, b) in p[j * k..][..k].iter_mut().zip(r) {
                            *a += b
                        }
                    }
                }
                for row in p.chunks_exact_mut(k) {
                    for (a, b) in row.iter_mut().zip(&self.constant) {
                        *a *= b
                    }
                }
            }
            Data::Normal { values, cov } => {
                f.means.fill(0.);
                f.covariance.fill(0.);
                for (x, r) in values.chunks_exact(d).zip(f.posterior.chunks_exact(k)) {
                    for (mu, &w) in f.means.chunks_exact_mut(d).zip(r) {
                        for (a, b) in mu.iter_mut().zip(x) {
                            *a += w * b
                        }
                    }
                }
                for (mu, z) in f.means.chunks_exact_mut(d).zip(&self.constant) {
                    for a in mu {
                        *a *= z
                    }
                }
                for (x, r) in values.chunks_exact(d).zip(f.posterior.chunks_exact(k)) {
                    for (h, &w) in r.iter().enumerate() {
                        let b = if cov.shared() { 0 } else { h * d * d };
                        for (i, &value) in x.iter().enumerate() {
                            self.work[i] = value - f.means[h * d + i]
                        }
                        for i in 0..d {
                            for j in (if cov.full() { 0 } else { i })..=i {
                                f.covariance[b + i * d + j] += w * self.work[i] * self.work[j]
                            }
                        }
                    }
                }
                for (h, a) in f.covariance.chunks_exact_mut(d * d).enumerate() {
                    let z = if cov.shared() { n } else { self.mass[h] };
                    for i in 0..d {
                        for j in 0..=i {
                            a[i * d + j] /= z;
                            a[j * d + i] = a[i * d + j]
                        }
                        a[i * d + i] += ridge
                    }
                }
            }
        }
        true
    }
    fn expect(&mut self) -> f64 {
        let f = &mut self.f;
        let k = f.weights.len();
        let d = self.s.d;
        match &self.s.data {
            Data::Cat { codes, .. } => {
                let codes = self
                    .s
                    .patterns
                    .as_ref()
                    .filter(|_| self.grouped)
                    .map_or(codes, |p| &p.codes);
                for ((x, r), ll) in codes
                    .chunks_exact(d)
                    .zip(f.posterior.chunks_exact_mut(k))
                    .zip(&mut self.ll)
                {
                    r.copy_from_slice(&f.weights);
                    for &j in x {
                        for (a, b) in r.iter_mut().zip(&f.probabilities[j * k..][..k]) {
                            *a *= b
                        }
                    }
                    let z: f64 = r.iter().sum();
                    if z > 1e-280 {
                        *ll = z.ln();
                        let inv = 1. / z;
                        for a in r {
                            *a *= inv
                        }
                    } else {
                        for (h, v) in r.iter_mut().enumerate() {
                            *v = f.weights[h].ln()
                                + x.iter()
                                    .map(|j| f.probabilities[j * k + h].ln())
                                    .sum::<f64>()
                        }
                        *ll = normalize_log(r)
                    }
                }
            }
            Data::Normal { values, cov } => {
                self.chol.copy_from_slice(&f.covariance);
                for a in self.chol.chunks_exact_mut(d * d) {
                    for i in 0..d {
                        for j in 0..=i {
                            let mut v = a[i * d + j];
                            for t in 0..j {
                                v -= a[i * d + t] * a[j * d + t]
                            }
                            a[i * d + j] = if i == j { v.sqrt() } else { v / a[j * d + j] }
                        }
                    }
                }
                for h in 0..k {
                    let b = if cov.shared() { 0 } else { h * d * d };
                    self.constant[h] = f.weights[h].ln()
                        - 0.5 * d as f64 * std::f64::consts::TAU.ln()
                        - (0..d).map(|i| self.chol[b + i * d + i].ln()).sum::<f64>();
                }
                for ((x, r), ll) in values
                    .chunks_exact(d)
                    .zip(f.posterior.chunks_exact_mut(k))
                    .zip(&mut self.ll)
                {
                    for (h, v) in r.iter_mut().enumerate() {
                        let b = if cov.shared() { 0 } else { h * d * d };
                        let mut q = 0.;
                        for (i, &value) in x.iter().enumerate() {
                            let mut a = value - f.means[h * d + i];
                            if cov.full() {
                                for j in 0..i {
                                    a -= self.chol[b + i * d + j] * self.work[j]
                                }
                            }
                            self.work[i] = a / self.chol[b + i * d + i];
                            q += self.work[i].powi(2)
                        }
                        *v = self.constant[h] - 0.5 * q
                    }
                    *ll = normalize_log(r)
                }
            }
        }
        if let Some(p) = self.s.patterns.as_ref().filter(|_| self.grouped) {
            self.ll.iter().zip(&p.counts).map(|(a, b)| a * b).sum()
        } else {
            self.ll.iter().sum()
        }
    }
    fn run(mut self, o: Options) -> Option<Fit> {
        for i in 1..=o.iterations {
            if !self.maximize(o.ridge) {
                return None;
            }
            self.grouped = true;
            let ll = self.expect();
            if !ll.is_finite() {
                return None;
            }
            let f = &mut self.f;
            f.converged = (ll - f.loglik).abs() <= o.tol * (1. + ll.abs());
            f.loglik = ll;
            f.iterations = i;
            if f.converged {
                break;
            }
        }
        let mut f = self.f;
        let n = self.s.n as f64;
        let k = f.weights.len();
        if let Some(p) = &self.s.patterns {
            for (i, &j) in p.index.iter().enumerate().rev() {
                f.posterior.copy_within(j * k..(j + 1) * k, i * k)
            }
        }
        f.bic = -2. * f.loglik + f.parameters as f64 * n.ln();
        f.sabic = -2. * f.loglik + f.parameters as f64 * ((n + 2.) / 24.).ln();
        f.entropy = if k == 1 {
            1.
        } else {
            1. + f
                .posterior
                .iter()
                .filter(|&&p| p > 0.)
                .map(|p| p * p.ln())
                .sum::<f64>()
                / (n * (k as f64).ln())
        };
        Some(f)
    }
}
fn validate(s: &Sample, k: usize, o: Options) -> Result<()> {
    if k == 0
        || k > s.n
        || o.starts == 0
        || o.iterations == 0
        || !o.tol.is_finite()
        || o.tol < 0.
        || !o.ridge.is_finite()
        || o.ridge <= 0.
    {
        return Err("invalid fit options or class count");
    }
    Ok(())
}
pub fn initialized(s: &Sample, k: usize, o: Options, posterior: &[f64]) -> Result<Fit> {
    validate(s, k, o)?;
    if posterior.len() != s.n * k
        || posterior.iter().any(|&p| !p.is_finite() || p < 0.)
        || posterior
            .chunks_exact(k)
            .any(|r| (r.iter().sum::<f64>() - 1.).abs() > 1e-9)
    {
        return Err("invalid initial responsibilities");
    }
    let mut e = Engine::new(s, k);
    e.f.posterior.copy_from_slice(posterior);
    e.run(o).ok_or("degenerate start")
}
pub fn fit(s: &Sample, k: usize, o: Options) -> Result<Fit> {
    validate(s, k, o)?;
    (0..if k == 1 { 1 } else { o.starts })
        .into_par_iter()
        .filter_map(|i| {
            let mut rng = StdRng::seed_from_u64(o.seed.wrapping_add(i as u64));
            let mut e = Engine::new(s, k);
            let centers = rand::seq::index::sample(&mut rng, s.n, k).into_vec();
            for (i, r) in e.f.posterior.chunks_exact_mut(k).enumerate() {
                let h = if let Data::Normal { values, .. } = &s.data {
                    let dist = |j: usize| {
                        (0..s.d)
                            .map(|t| (values[i * s.d + t] - values[centers[j] * s.d + t]).powi(2))
                            .sum::<f64>()
                    };
                    (0..k).min_by(|&a, &b| dist(a).total_cmp(&dist(b))).unwrap()
                } else {
                    rng.random_range(0..k)
                };
                r.fill(0.01 / k as f64);
                r[h] += 0.99
            }
            e.run(o).map(|f| (i, f))
        })
        .max_by(|a, b| a.1.loglik.total_cmp(&b.1.loglik).then(b.0.cmp(&a.0)))
        .map(|v| v.1)
        .ok_or("all starts failed")
}
