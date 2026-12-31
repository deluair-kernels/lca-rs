use lca_core::*;
fn counts() -> Vec<usize> {
    include_str!("../../../benchmarks/counts.txt")
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}
fn sample() -> Sample {
    let mut rows = vec![];
    for (i, n) in counts().into_iter().enumerate() {
        for _ in 0..n {
            rows.extend([i % 4, i / 4 % 4, i / 16])
        }
    }
    Sample::categorical(rows, &[4, 4, 2]).unwrap()
}
#[test]
fn categorical_likelihood_and_replay() {
    let data = sample();
    let o = Options {
        starts: 16,
        ..Options::default()
    };
    let a = fit(&data, 2, o).unwrap();
    assert_eq!(a.posterior, fit(&data, 2, o).unwrap().posterior);
    let mut ll = 0.;
    for (i, n) in counts().into_iter().enumerate() {
        let marginal: f64 = (0..2)
            .map(|h| {
                a.weights[h]
                    * a.probabilities[(i % 4) * 2 + h]
                    * a.probabilities[(4 + i / 4 % 4) * 2 + h]
                    * a.probabilities[(8 + i / 16) * 2 + h]
            })
            .sum();
        ll += n as f64 * marginal.ln()
    }
    assert!((ll - a.loglik).abs() < 1e-9);
    assert_eq!(a.parameters, 15);
    assert!(a.converged);
    assert!(
        a.posterior
            .chunks(2)
            .all(|r| (r[0] + r[1] - 1.).abs() < 1e-12)
    )
}
#[test]
fn tree_splits_and_rebuilds() {
    let c = counts();
    let x: Vec<_> = c.iter().map(|&v| v as f64).collect();
    let labels: Vec<_> = (0..32).map(|i| i % 4).collect();
    for criterion in [Criterion::Bic, Criterion::Aic] {
        let t = two_step(
            &x,
            1,
            &labels,
            &[4],
            TreeOptions {
                threshold: 0.,
                fan: 3,
                max: 4,
                criterion,
                leaf_limit: 8,
            },
        )
        .unwrap();
        assert!(t.threshold > 0. && t.preclusters <= 8);
        assert_eq!(t.labels.len(), c.len());
        for j in 0..t.clusters {
            assert!(t.labels.contains(&j))
        }
        let mean = x.iter().sum::<f64>() / 32.;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 32.;
        let pen = match criterion {
            Criterion::Bic => 32f64.ln(),
            Criterion::Aic => 2.,
        };
        assert!((t.scores[0] - (32. * ((2. * var).ln() + 2. * 4f64.ln()) + 5. * pen)).abs() < 1e-9)
    }
}
#[test]
fn invalid_inputs() {
    assert!(Sample::categorical(counts(), &[4]).is_err());
    assert!(fit(&sample(), 0, Options::default()).is_err());
    assert!(Sample::gaussian(vec![f64::NAN], 1, Cov::VVV).is_err())
}
#[test]
fn many_items_log_fallback() {
    let rows = counts()
        .into_iter()
        .flat_map(|v| std::iter::repeat_n(v % 2, 2048))
        .collect();
    let s = Sample::categorical(rows, &[2; 2048]).unwrap();
    let f = fit(&s, 1, Options::default()).unwrap();
    assert!(f.loglik.is_finite() && f.loglik < 0.)
}

#[test]
fn categorical_bootstrap_uses_every_replicate() {
    let fits = enumerate(
        &sample(),
        2,
        Options {
            starts: 24,
            ..Options::default()
        },
        12,
    )
    .unwrap();
    let p = fits[1].comparison.as_ref().unwrap().blrt_p.unwrap();
    assert!(p > 0. && p <= 1. && (13. * p - (13. * p).round()).abs() < 1e-12);
}
