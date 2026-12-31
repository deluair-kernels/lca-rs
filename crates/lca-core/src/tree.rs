use super::*;
use std::collections::BinaryHeap;
#[derive(Clone, Copy)]
pub enum Criterion {
    Bic,
    Aic,
}
#[derive(Debug)]
pub struct Partition {
    pub labels: Vec<usize>,
    pub clusters: usize,
    pub preclusters: usize,
    pub threshold: f64,
    pub scores: Vec<f64>,
    pub distances: Vec<f64>,
}
#[derive(Clone)]
struct Cf {
    n: f64,
    stats: Vec<(f64, f64)>,
    counts: Vec<f64>,
}
impl Cf {
    fn merge(&mut self, b: &Self) {
        let n = self.n + b.n;
        for ((x, v), &(y, w)) in self.stats.iter_mut().zip(&b.stats) {
            *v += w + (*x - y).powi(2) * self.n * b.n / n;
            *x += (y - *x) * b.n / n
        }
        for (x, y) in self.counts.iter_mut().zip(&b.counts) {
            *x += y
        }
        self.n = n
    }
    fn cost(&self, b: Option<&Self>, var: &[f64]) -> f64 {
        let n = self.n + b.map_or(0., |v| v.n);
        let mut total = 0.;
        for (i, &(_, v)) in self.stats.iter().enumerate() {
            let m2 = v + b.map_or(0., |t| {
                t.stats[i].1 + (self.stats[i].0 - t.stats[i].0).powi(2) * self.n * t.n / n
            });
            total += 0.5 * n * (var[i] + m2 / n).ln()
        }
        for (i, &x) in self.counts.iter().enumerate() {
            let c = x + b.map_or(0., |t| t.counts[i]);
            if c > 0. {
                total -= c * (c / n).ln()
            }
        }
        total
    }
    fn distance(&self, b: &Self, v: &[f64]) -> f64 {
        (self.cost(Some(b), v) - self.cost(None, v) - b.cost(None, v)).max(0.)
    }
}
struct Entry {
    cf: Cf,
    children: Vec<Entry>,
    rows: Vec<usize>,
}
impl Entry {
    fn branch(children: Vec<Entry>) -> Self {
        let mut cf = children[0].cf.clone();
        for e in &children[1..] {
            cf.merge(&e.cf)
        }
        Self {
            cf,
            children,
            rows: vec![],
        }
    }
    fn insert(&mut self, mut entry: Entry, v: &[f64], threshold: f64, fan: usize) -> Option<Entry> {
        self.cf.merge(&entry.cf);
        let c = &mut self.children;
        let (i, d) = c
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.cf.distance(&entry.cf, v)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if !c[i].children.is_empty() {
            if let Some(sibling) = c[i].insert(entry, v, threshold, fan) {
                c.push(sibling)
            }
        } else if d <= threshold {
            c[i].cf.merge(&entry.cf);
            c[i].rows.append(&mut entry.rows)
        } else {
            c.push(entry)
        }
        if c.len() <= fan {
            return None;
        }
        let (mut a, mut b, mut far) = (0, 1, -1.);
        for i in 0..c.len() {
            for j in 0..i {
                let dist = c[i].cf.distance(&c[j].cf, v);
                if dist > far {
                    far = dist;
                    a = i;
                    b = j
                }
            }
        }
        let mut left = vec![c.swap_remove(a)];
        let mut right = vec![c.swap_remove(b)];
        for e in c.drain(..) {
            if e.cf.distance(&left[0].cf, v) < e.cf.distance(&right[0].cf, v) {
                left.push(e)
            } else {
                right.push(e)
            }
        }
        *self = Self::branch(left);
        Some(Self::branch(right))
    }
    fn leaves(self, out: &mut Vec<Entry>) {
        if self.children.is_empty() {
            out.push(self)
        } else {
            for e in self.children {
                e.leaves(out)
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
pub struct TreeOptions {
    pub threshold: f64,
    pub fan: usize,
    pub max: usize,
    pub criterion: Criterion,
    pub leaf_limit: usize,
}
/// Continuous columns first, followed by categorical columns in separate row-major arrays.
pub fn two_step(
    values: &[f64],
    d: usize,
    codes: &[usize],
    levels: &[usize],
    options: TreeOptions,
) -> Result<Partition> {
    let TreeOptions {
        mut threshold,
        fan,
        max,
        criterion,
        leaf_limit,
    } = options;
    if fan < 2
        || leaf_limit < max
        || max == 0
        || threshold < 0.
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
    let size = levels
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .ok_or("level overflow")?;
    let mut var = Vec::new();
    for j in 0..d {
        let mean = values[j..].iter().step_by(d).sum::<f64>() / n as f64;
        let v = values[j..]
            .iter()
            .step_by(d)
            .map(|x| (x - mean).powi(2))
            .sum::<f64>()
            / n as f64;
        if !v.is_finite() || v <= 0. {
            return Err("constant or invalid continuous column");
        }
        var.push(v)
    }
    let mut root: Option<Entry> = None;
    for i in 0..n {
        let mut counts = vec![0.; size];
        let mut off = 0;
        for (j, &l) in levels.iter().enumerate() {
            let x = codes[i * levels.len() + j];
            if x >= l {
                return Err("invalid level");
            }
            counts[off + x] = 1.;
            off += l
        }
        let cf = Cf {
            n: 1.,
            stats: values[i * d..][..d].iter().map(|&v| (v, 0.)).collect(),
            counts,
        };
        let item = Entry {
            cf,
            children: vec![],
            rows: vec![i],
        };
        if let Some(r) = &mut root {
            if let Some(other) = r.insert(item, &var, threshold, fan) {
                root = Some(Entry::branch(vec![root.take().unwrap(), other]))
            }
        } else {
            root = Some(Entry::branch(vec![item]))
        }
    }
    let mut leaves = vec![];
    root.unwrap().leaves(&mut leaves);
    while leaves.len() > leaf_limit {
        threshold = (2. * threshold).max(1e-6);
        if !threshold.is_finite() {
            return Err("cannot rebuild tree");
        }
        let mut branch = Entry::branch(vec![leaves.pop().unwrap()]);
        for item in leaves.drain(..) {
            if let Some(other) = branch.insert(item, &var, threshold, fan) {
                branch = Entry::branch(vec![branch, other])
            }
        }
        branch.leaves(&mut leaves);
    }
    let m = leaves.len();
    let limit = max.min(m);
    let penalty = (2 * d + size - levels.len()) as f64
        * match criterion {
            Criterion::Bic => (n as f64).ln(),
            Criterion::Aic => 2.,
        };
    let mut heap = BinaryHeap::new();
    let mut active = vec![true; m];
    let mut cost = 0.;
    for i in 0..m {
        cost += leaves[i].cf.cost(None, &var);
        for j in 0..i {
            heap.push(Pair(leaves[i].cf.distance(&leaves[j].cf, &var), i, j))
        }
    }
    let mut scores = vec![0.; limit];
    let mut distances = vec![0.; m - 1];
    let mut history = vec![];
    for count in (1..=m).rev() {
        if count <= limit {
            scores[count - 1] = 2. * cost + penalty * count as f64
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
        cf.merge(&leaves[j].cf);
        history.push((i, j));
        for (h, &on) in active.iter().enumerate() {
            if on {
                heap.push(Pair(cf.distance(&leaves[h].cf, &var), leaves.len(), h))
            }
        }
        leaves.push(Entry {
            cf,
            children: vec![],
            rows: vec![],
        });
        active.push(true)
    }
    let mut k = 1;
    if limit > 1 && scores[0] > scores[1] {
        k = (2..limit)
            .find(|&j| scores[j - 1] - scores[j] < 0.04 * (scores[0] - scores[1]))
            .unwrap_or(limit);
        let mut ratios: Vec<_> = (2..=k.min(m - 1))
            .map(|j| (j, distances[j - 2] / distances[j - 1].max(f64::EPSILON)))
            .collect();
        ratios.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(&(best, r)) = ratios.first() {
            k = best;
            if ratios.len() > 1 && r <= 1.15 * ratios[1].1 {
                k = k.max(ratios[1].0)
            }
        }
    }
    let mut parent: Vec<_> = (0..leaves.len()).collect();
    for (h, &(i, j)) in history.iter().take(m - k).enumerate() {
        parent[i] = m + h;
        parent[j] = m + h
    }
    let mut labels = vec![0; n];
    let mut ids = vec![usize::MAX; parent.len()];
    let mut next = 0;
    for i in (0..parent.len()).rev() {
        if parent[i] != i {
            ids[i] = ids[parent[i]]
        } else if i < m + m - k {
            ids[i] = next;
            next += 1
        }
        if i < m {
            for &row in &leaves[i].rows {
                labels[row] = ids[i]
            }
        }
    }
    Ok(Partition {
        labels,
        clusters: k,
        preclusters: m,
        threshold,
        scores,
        distances,
    })
}
