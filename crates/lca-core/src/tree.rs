//! IBM SPSS TwoStep Clustering: BIRCH CF-tree pre-clustering with log-likelihood distance
//! for mixed continuous/categorical survey features, automatic BIC/AIC selection,
//! Silhouette cluster quality, and SPSS-style Predictor Importance.
use super::*;
use crate::math::{chi2_neg_log10_p, f_neg_log10_p};
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Criterion {
    Bic,
    Aic,
}

#[derive(Clone, Debug)]
pub struct Partition {
    pub labels: Vec<usize>,
    pub clusters: usize,
    pub preclusters: usize,
    pub threshold: f64,
    pub scores: Vec<f64>,
    pub distances: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ClusterSummary {
    pub cluster: usize,
    pub size: f64,
    pub share: f64,
    pub continuous_means: Vec<f64>,
    pub continuous_stds: Vec<f64>,
    /// Flat per-level proportions matching the pooled category offsets.
    pub categorical_props: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct DetailedPartition {
    pub partition: Partition,
    /// Mean cohesion/separation Silhouette coefficient in [-1, 1] (<0.2 poor, 0.2-0.5 fair, >0.5 good).
    pub silhouette: f64,
    /// SPSS-style Predictor Importance in [0, 1] (continuous features first, then categorical features).
    pub predictor_importance: Vec<f64>,
    pub summaries: Vec<ClusterSummary>,
    pub standardized: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TreeOptions {
    pub threshold: f64,
    pub fan: usize,
    pub max: usize,
    pub criterion: Criterion,
    pub leaf_limit: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TreeConfig {
    pub options: TreeOptions,
    /// Standardize continuous columns before building the CF-tree (IBM SPSS default: true).
    pub standardize: bool,
    /// Force a specific cluster count instead of automatic BIC/AIC ratio selection.
    pub fixed_k: Option<usize>,
    /// Optional outlier leaf threshold fraction (0.0 disables outlier leaf screening).
    pub outlier_fraction: f64,
}

impl TreeConfig {
    pub fn from_options(options: TreeOptions) -> Self {
        Self {
            options,
            standardize: false,
            fixed_k: None,
            outlier_fraction: 0.0,
        }
    }
}

#[derive(Clone)]
struct Cf {
    n: f64,
    stats: Vec<(f64, f64)>,
    counts: Vec<f64>,
    cached_cost: f64,
}

impl Cf {
    fn compute_cost_single(n: f64, stats: &[(f64, f64)], counts: &[f64], var: &[f64]) -> f64 {
        let mut total = 0.0;
        let inv_n = 1.0 / n;
        for (i, &(_, v)) in stats.iter().enumerate() {
            total += 0.5 * n * (var[i] + v * inv_n).ln();
        }
        for &c in counts {
            if c > 0.0 {
                total -= c * (c * inv_n).ln();
            }
        }
        total
    }

    fn new(n: f64, stats: Vec<(f64, f64)>, counts: Vec<f64>, var: &[f64]) -> Self {
        let cached_cost = Self::compute_cost_single(n, &stats, &counts, var);
        Self {
            n,
            stats,
            counts,
            cached_cost,
        }
    }

    fn merge(&mut self, b: &Self, var: &[f64]) {
        let n = self.n + b.n;
        let factor = self.n * b.n / n;
        let frac = b.n / n;
        for ((x, v), &(y, w)) in self.stats.iter_mut().zip(&b.stats) {
            let diff = *x - y;
            *v += w + diff * diff * factor;
            *x += (y - *x) * frac;
        }
        for (x, y) in self.counts.iter_mut().zip(&b.counts) {
            *x += y;
        }
        self.n = n;
        self.cached_cost = Self::compute_cost_single(self.n, &self.stats, &self.counts, var);
    }

    #[inline]
    fn cost_merged(&self, b: &Self, var: &[f64]) -> f64 {
        let n = self.n + b.n;
        let inv_n = 1.0 / n;
        let factor = self.n * b.n * inv_n;
        let mut total = 0.0;
        for (i, (&(mx, vx), &(my, vy))) in self.stats.iter().zip(&b.stats).enumerate() {
            let diff = mx - my;
            let m2 = vx + vy + diff * diff * factor;
            total += 0.5 * n * (var[i] + m2 * inv_n).ln();
        }
        for (&cx, &cy) in self.counts.iter().zip(&b.counts) {
            let c = cx + cy;
            if c > 0.0 {
                total -= c * (c * inv_n).ln();
            }
        }
        total
    }

    #[inline]
    fn distance(&self, b: &Self, v: &[f64]) -> f64 {
        (self.cost_merged(b, v) - self.cached_cost - b.cached_cost).max(0.0)
    }
}

struct Entry {
    cf: Cf,
    children: Vec<Entry>,
    rows: Vec<usize>,
}

impl Entry {
    fn branch(children: Vec<Entry>, v: &[f64]) -> Self {
        let mut cf = children[0].cf.clone();
        for e in &children[1..] {
            cf.merge(&e.cf, v);
        }
        Self {
            cf,
            children,
            rows: vec![],
        }
    }

    fn insert(&mut self, mut entry: Entry, v: &[f64], threshold: f64, fan: usize) -> Option<Entry> {
        self.cf.merge(&entry.cf, v);
        let c = &mut self.children;
        let (i, d) = c
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.cf.distance(&entry.cf, v)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if !c[i].children.is_empty() {
            if let Some(sibling) = c[i].insert(entry, v, threshold, fan) {
                c.push(sibling);
            }
        } else if d <= threshold {
            c[i].cf.merge(&entry.cf, v);
            c[i].rows.append(&mut entry.rows);
        } else {
            c.push(entry);
        }
        if c.len() <= fan {
            return None;
        }
        let (mut a, mut b, mut far) = (0, 1, -1.0);
        for i in 0..c.len() {
            for j in 0..i {
                let dist = c[i].cf.distance(&c[j].cf, v);
                if dist > far {
                    far = dist;
                    a = i;
                    b = j;
                }
            }
        }
        let mut left = vec![c.swap_remove(a)];
        let mut right = vec![c.swap_remove(b)];
        for e in c.drain(..) {
            if e.cf.distance(&left[0].cf, v) < e.cf.distance(&right[0].cf, v) {
                left.push(e);
            } else {
                right.push(e);
            }
        }
        *self = Self::branch(left, v);
        Some(Self::branch(right, v))
    }

    fn leaves(self, out: &mut Vec<Entry>) {
        if self.children.is_empty() {
            out.push(self);
        } else {
            for e in self.children {
                e.leaves(out);
            }
        }
    }
}

#[derive(PartialEq)]
struct Pair(f64, usize, usize);
impl Eq for Pair {}
impl Ord for Pair {
    fn cmp(&self, b: &Self) -> std::cmp::Ordering {
        b.0.total_cmp(&self.0)
            .then(self.1.cmp(&b.1))
            .then(self.2.cmp(&b.2))
    }
}
impl PartialOrd for Pair {
    fn partial_cmp(&self, b: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(b))
    }
}

/// Continuous columns first, followed by categorical columns in separate row-major arrays.
pub fn two_step(
    values: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    options: TreeOptions,
) -> Result<Partition> {
    Ok(two_step_detailed(
        values,
        d,
        codes,
        levels,
        None,
        TreeConfig::from_options(options),
    )?
    .partition)
}

/// Extended IBM SPSS TwoStep Clustering with optional standardization, weights, fixed-K,
/// Silhouette cluster quality, SPSS Predictor Importance, and cluster profiles.
pub fn two_step_detailed(
    values: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    weights: Option<&[f64]>,
    config: TreeConfig,
) -> Result<DetailedPartition> {
    let TreeOptions {
        mut threshold,
        fan,
        max,
        criterion,
        leaf_limit,
    } = config.options;
    if fan < 2
        || leaf_limit < max
        || max == 0
        || threshold < 0.0
        || !threshold.is_finite()
        || !values.iter().all(|x| x.is_finite())
    {
        return Err("invalid tree settings or values");
    }
    let n = values
        .len()
        .checked_div(d)
        .unwrap_or_else(|| codes.len() / levels.len().max(1));
    if n == 0 || values.len() != n * d || codes.len() != n * levels.len() || levels.contains(&0) {
        return Err("invalid mixed dimensions");
    }
    if let Some(ws) = weights
        && (ws.len() != n || ws.iter().any(|&w| !w.is_finite() || w <= 0.0))
    {
        return Err("invalid positive weights for TwoStep");
    }
    if let Some(fk) = config.fixed_k
        && (fk == 0 || fk > max)
    {
        return Err("fixed_k must lie in 1..=max");
    }
    let size = levels
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .ok_or("level overflow")?;

    let mut work_values = values.to_vec();
    if config.standardize && d > 0 {
        standardize_matrix(&mut work_values, d)?;
    }

    let n_eff: f64 = weights.map_or(n as f64, |ws| ws.iter().sum());
    let mut var = Vec::with_capacity(d);
    for j in 0..d {
        let mut mean = 0.0;
        for i in 0..n {
            let wi = weights.map_or(1.0, |ws| ws[i]);
            mean += wi * work_values[i * d + j];
        }
        mean /= n_eff;
        let mut v = 0.0;
        for i in 0..n {
            let wi = weights.map_or(1.0, |ws| ws[i]);
            let diff = work_values[i * d + j] - mean;
            v += wi * diff * diff;
        }
        v /= n_eff;
        if !v.is_finite() || v <= 0.0 {
            return Err("constant or invalid continuous column");
        }
        var.push(v);
    }

    let mut root: Option<Entry> = None;
    for i in 0..n {
        let wi = weights.map_or(1.0, |ws| ws[i]);
        let mut counts = vec![0.0; size];
        let mut off = 0;
        for (j, &l) in levels.iter().enumerate() {
            let x = codes[i * levels.len() + j];
            if x >= l {
                return Err("invalid level");
            }
            counts[off + x] = wi;
            off += l;
        }
        let cf = Cf::new(
            wi,
            work_values[i * d..][..d]
                .iter()
                .map(|&v| (v, 0.0))
                .collect(),
            counts,
            &var,
        );
        let item = Entry {
            cf,
            children: vec![],
            rows: vec![i],
        };
        if let Some(r) = &mut root {
            if let Some(other) = r.insert(item, &var, threshold, fan) {
                root = Some(Entry::branch(vec![root.take().unwrap(), other], &var));
            }
        } else {
            root = Some(Entry::branch(vec![item], &var));
        }
    }
    let mut leaves = vec![];
    root.unwrap().leaves(&mut leaves);
    while leaves.len() > leaf_limit {
        threshold = (2.0 * threshold).max(1e-6);
        if !threshold.is_finite() {
            return Err("cannot rebuild tree");
        }
        let mut branch = Entry::branch(vec![leaves.pop().unwrap()], &var);
        for item in leaves.drain(..) {
            if let Some(other) = branch.insert(item, &var, threshold, fan) {
                branch = Entry::branch(vec![branch, other], &var);
            }
        }
        branch.leaves(&mut leaves);
    }

    // Optional SPSS outlier leaf absorption into nearest core leaf before agglomeration
    if config.outlier_fraction > 0.0 && leaves.len() > max {
        let max_leaf = leaves.iter().map(|e| e.cf.n).fold(0.0_f64, f64::max);
        let cutoff = config.outlier_fraction * max_leaf;
        let (mut core, noise): (Vec<_>, Vec<_>) =
            leaves.into_iter().partition(|e| e.cf.n >= cutoff);
        if !core.is_empty() {
            for mut out_leaf in noise {
                let nearest = (0..core.len())
                    .min_by(|&a, &b| {
                        core[a]
                            .cf
                            .distance(&out_leaf.cf, &var)
                            .total_cmp(&core[b].cf.distance(&out_leaf.cf, &var))
                    })
                    .unwrap();
                core[nearest].cf.merge(&out_leaf.cf, &var);
                core[nearest].rows.append(&mut out_leaf.rows);
            }
            leaves = core;
        } else {
            leaves = noise;
        }
    }

    let m = leaves.len();
    let limit = max.min(m);
    let penalty = (2 * d + size - levels.len()) as f64
        * match criterion {
            Criterion::Bic => n_eff.ln(),
            Criterion::Aic => 2.0,
        };
    let mut heap = BinaryHeap::new();
    let mut active = vec![true; m];
    let mut cost = 0.0;
    for i in 0..m {
        cost += leaves[i].cf.cached_cost;
        for j in 0..i {
            heap.push(Pair(leaves[i].cf.distance(&leaves[j].cf, &var), i, j));
        }
    }
    let mut scores = vec![0.0; limit];
    let mut distances = vec![0.0; m.saturating_sub(1)];
    let mut history = vec![];
    for count in (1..=m).rev() {
        if count <= limit {
            scores[count - 1] = 2.0 * cost + penalty * count as f64;
        }
        if count == 1 {
            break;
        }
        let Pair(dist, i, j) = loop {
            let pair = heap.pop().unwrap();
            if active[pair.1] && active[pair.2] {
                break pair;
            }
        };
        distances[count - 2] = dist;
        cost += dist;
        active[i] = false;
        active[j] = false;
        let mut cf = leaves[i].cf.clone();
        cf.merge(&leaves[j].cf, &var);
        history.push((i, j));
        for (h, &on) in active.iter().enumerate() {
            if on {
                heap.push(Pair(cf.distance(&leaves[h].cf, &var), leaves.len(), h));
            }
        }
        leaves.push(Entry {
            cf,
            children: vec![],
            rows: vec![],
        });
        active.push(true);
    }

    let k = if let Some(fk) = config.fixed_k {
        fk.min(m)
    } else {
        let mut auto_k = 1;
        if limit > 1 && scores[0] > scores[1] {
            auto_k = (2..limit)
                .find(|&j| scores[j - 1] - scores[j] < 0.04 * (scores[0] - scores[1]))
                .unwrap_or(limit);
            let mut ratios: Vec<_> = (2..=auto_k.min(m - 1))
                .map(|j| (j, distances[j - 2] / distances[j - 1].max(f64::EPSILON)))
                .collect();
            ratios.sort_by(|a, b| b.1.total_cmp(&a.1));
            if let Some(&(best, r)) = ratios.first() {
                auto_k = best;
                if ratios.len() > 1 && r <= 1.15 * ratios[1].1 {
                    auto_k = auto_k.max(ratios[1].0);
                }
            }
        }
        auto_k
    };

    let mut parent: Vec<_> = (0..leaves.len()).collect();
    for (h, &(i, j)) in history.iter().take(m - k).enumerate() {
        parent[i] = m + h;
        parent[j] = m + h;
    }
    let mut labels = vec![0; n];
    let mut ids = vec![usize::MAX; parent.len()];
    let mut next = 0;
    for i in (0..parent.len()).rev() {
        if parent[i] != i {
            ids[i] = ids[parent[i]];
        } else if i < m + m - k {
            ids[i] = next;
            next += 1;
        }
        if i < m {
            for &row in &leaves[i].rows {
                labels[row] = ids[i];
            }
        }
    }

    // Build cluster profiles (in original input units for continuous means/stds)
    let summaries = build_summaries(values, d, codes, levels, weights, &labels, k, n_eff);
    let predictor_importance = compute_predictor_importance(values, d, codes, levels, &labels, k);
    let silhouette = compute_silhouette(&work_values, &var, d, codes, levels, &labels, k);

    Ok(DetailedPartition {
        partition: Partition {
            labels,
            clusters: k,
            preclusters: m,
            threshold,
            scores,
            distances,
        },
        silhouette,
        predictor_importance,
        summaries,
        standardized: config.standardize && d > 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_summaries(
    values: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    weights: Option<&[f64]>,
    labels: &[usize],
    k: usize,
    n_eff: f64,
) -> Vec<ClusterSummary> {
    let n = labels.len();
    let total_levels: usize = levels.iter().sum();
    let mut sizes = vec![0.0; k];
    let mut sums = vec![vec![0.0; d]; k];
    let mut cat_counts = vec![vec![0.0; total_levels]; k];

    for i in 0..n {
        let c = labels[i];
        let wi = weights.map_or(1.0, |ws| ws[i]);
        sizes[c] += wi;
        for j in 0..d {
            sums[c][j] += wi * values[i * d + j];
        }
        let mut off = 0;
        for (j, &l) in levels.iter().enumerate() {
            cat_counts[c][off + codes[i * levels.len() + j]] += wi;
            off += l;
        }
    }
    let mut means = vec![vec![0.0; d]; k];
    for c in 0..k {
        if sizes[c] > 0.0 {
            for j in 0..d {
                means[c][j] = sums[c][j] / sizes[c];
            }
        }
    }
    let mut sq = vec![vec![0.0; d]; k];
    for i in 0..n {
        let c = labels[i];
        let wi = weights.map_or(1.0, |ws| ws[i]);
        for j in 0..d {
            let diff = values[i * d + j] - means[c][j];
            sq[c][j] += wi * diff * diff;
        }
    }
    (0..k)
        .map(|c| {
            let sz = sizes[c];
            let stds = (0..d)
                .map(|j| {
                    if sz > 0.0 {
                        (sq[c][j] / sz).sqrt()
                    } else {
                        0.0
                    }
                })
                .collect();
            let props = cat_counts[c]
                .iter()
                .map(|&cnt| if sz > 0.0 { cnt / sz } else { 0.0 })
                .collect();
            ClusterSummary {
                cluster: c,
                size: sz,
                share: sz / n_eff,
                continuous_means: means[c].clone(),
                continuous_stds: stds,
                categorical_props: props,
            }
        })
        .collect()
}

/// SPSS-style Predictor Importance in [0, 1] using -log10(p) from ANOVA F-test (continuous)
/// and Pearson chi-square test (categorical), normalized by the maximum importance.
fn compute_predictor_importance(
    values: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    labels: &[usize],
    k: usize,
) -> Vec<f64> {
    let n = labels.len();
    let total_features = d + levels.len();
    if k <= 1 || n <= k {
        return vec![0.0; total_features];
    }
    let mut raw = Vec::with_capacity(total_features);
    let mut cluster_n = vec![0.0; k];
    for &c in labels {
        cluster_n[c] += 1.0;
    }

    // Continuous features: one-way ANOVA F-statistic
    for j in 0..d {
        let mut grand_sum = 0.0;
        let mut c_sum = vec![0.0; k];
        for i in 0..n {
            let v = values[i * d + j];
            grand_sum += v;
            c_sum[labels[i]] += v;
        }
        let grand_mean = grand_sum / n as f64;
        let c_mean: Vec<f64> = (0..k)
            .map(|c| {
                if cluster_n[c] > 0.0 {
                    c_sum[c] / cluster_n[c]
                } else {
                    0.0
                }
            })
            .collect();
        let mut ssb = 0.0;
        for c in 0..k {
            if cluster_n[c] > 0.0 {
                let diff = c_mean[c] - grand_mean;
                ssb += cluster_n[c] * diff * diff;
            }
        }
        let mut ssw = 0.0;
        for i in 0..n {
            let diff = values[i * d + j] - c_mean[labels[i]];
            ssw += diff * diff;
        }
        let df1 = (k - 1) as f64;
        let df2 = (n - k) as f64;
        let f_stat = if ssw > 1e-18 {
            (ssb / df1) / (ssw / df2)
        } else if ssb > 0.0 {
            1e12
        } else {
            0.0
        };
        raw.push(f_neg_log10_p(f_stat, df1, df2));
    }

    // Categorical features: Pearson chi-square test of independence
    for (j, &l) in levels.iter().enumerate() {
        let mut table = vec![0.0; k * l];
        let mut col_tot = vec![0.0; l];
        for i in 0..n {
            let code = codes[i * levels.len() + j];
            table[labels[i] * l + code] += 1.0;
            col_tot[code] += 1.0;
        }
        let mut chi2 = 0.0;
        for c in 0..k {
            for lev in 0..l {
                let exp = cluster_n[c] * col_tot[lev] / n as f64;
                if exp > 1e-12 {
                    let diff = table[c * l + lev] - exp;
                    chi2 += diff * diff / exp;
                }
            }
        }
        let df = (k - 1) * (l.saturating_sub(1)).max(1);
        raw.push(chi2_neg_log10_p(chi2, df));
    }

    let max_imp = raw.iter().copied().fold(0.0_f64, f64::max);
    if max_imp > 0.0 {
        for v in &mut raw {
            *v = (*v / max_imp).clamp(0.0, 1.0);
        }
    }
    raw
}

/// Silhouette coefficient using mixed standardized Euclidean + Hamming distance (bounded sample for large N).
fn compute_silhouette(
    values: &[f64],
    var: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    labels: &[usize],
    k: usize,
) -> f64 {
    let n = labels.len();
    if k <= 1 || n <= k {
        return 0.0;
    }
    let m_cat = levels.len();
    let inv_var: Vec<f64> = var.iter().map(|&v| 1.0 / v).collect();
    // Deterministic strided subsample up to 2,000 points so large-N TwoStep stays fast
    let stride = (n / 2_000).max(1);
    let idx: Vec<usize> = (0..n).step_by(stride).collect();
    let m = idx.len();
    let mut c_counts = vec![0usize; k];
    for &i in &idx {
        c_counts[labels[i]] += 1;
    }

    let dist = |a: usize, b: usize| -> f64 {
        let mut s = 0.0;
        for j in 0..d {
            let diff = values[a * d + j] - values[b * d + j];
            s += diff * diff * inv_var[j];
        }
        for j in 0..m_cat {
            if codes[a * m_cat + j] != codes[b * m_cat + j] {
                s += 1.0;
            }
        }
        s.sqrt()
    };

    let mut total_sil = 0.0;
    let mut c_sums = vec![0.0; k];
    for &i in &idx {
        c_sums.fill(0.0);
        for &j in &idx {
            if i != j {
                c_sums[labels[j]] += dist(i, j);
            }
        }
        let own = labels[i];
        let a_i = if c_counts[own] > 1 {
            c_sums[own] / (c_counts[own] - 1) as f64
        } else {
            0.0
        };
        let mut b_i = f64::INFINITY;
        for c in 0..k {
            if c != own && c_counts[c] > 0 {
                let avg = c_sums[c] / c_counts[c] as f64;
                if avg < b_i {
                    b_i = avg;
                }
            }
        }
        let denom = a_i.max(b_i);
        if denom > 0.0 && denom.is_finite() {
            total_sil += (b_i - a_i) / denom;
        }
    }
    total_sil / m as f64
}
