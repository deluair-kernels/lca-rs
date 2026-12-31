use lca_core::*;
use std::fs;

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
            rows.extend([i % 4, i / 4 % 4, i / 16]);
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
    let mut ll = 0.0;
    for (i, n) in counts().into_iter().enumerate() {
        let marginal: f64 = (0..2)
            .map(|h| {
                a.weights[h]
                    * a.probabilities[(i % 4) * 2 + h]
                    * a.probabilities[(4 + i / 4 % 4) * 2 + h]
                    * a.probabilities[(8 + i / 16) * 2 + h]
            })
            .sum();
        ll += n as f64 * marginal.ln();
    }
    assert!((ll - a.loglik).abs() < 1e-9);
    assert_eq!(a.parameters, 15);
    assert!(a.converged);
    assert!(a.icl >= a.bic - 1e-9);
    assert!((a.aic - (-2.0 * a.loglik + 2.0 * 15.0)).abs() < 1e-9);
    assert!((a.aic3 - (-2.0 * a.loglik + 3.0 * 15.0)).abs() < 1e-9);
    assert!(a.avepp_diagonal().iter().all(|&v| v > 0.5 && v <= 1.0));
    assert!(
        a.posterior
            .chunks(2)
            .all(|r| (r[0] + r[1] - 1.0).abs() < 1e-12)
    );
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
                threshold: 0.0,
                fan: 3,
                max: 4,
                criterion,
                leaf_limit: 8,
            },
        )
        .unwrap();
        assert!(t.threshold > 0.0 && t.preclusters <= 8);
        assert_eq!(t.labels.len(), c.len());
        for j in 0..t.clusters {
            assert!(t.labels.contains(&j));
        }
        let mean = x.iter().sum::<f64>() / 32.0;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 32.0;
        let pen = match criterion {
            Criterion::Bic => 32f64.ln(),
            Criterion::Aic => 2.0,
        };
        assert!(
            (t.scores[0] - (32.0 * ((2.0 * var).ln() + 2.0 * 4f64.ln()) + 5.0 * pen)).abs() < 1e-9
        );
    }
}

#[test]
fn invalid_inputs() {
    assert!(Sample::categorical(counts(), &[4]).is_err());
    assert!(fit(&sample(), 0, Options::default()).is_err());
    assert!(Sample::gaussian(vec![f64::NAN], 1, Cov::VVV).is_err());
    assert!(Sample::gaussian_with_missing(vec![f64::NAN, f64::NAN], 2, Cov::EEI).is_err());
    assert!(Sample::categorical_with_missing(vec![None, None], &[2, 2]).is_err());
}

#[test]
fn many_items_log_fallback() {
    let rows = counts()
        .into_iter()
        .flat_map(|v| std::iter::repeat_n(v % 2, 2048))
        .collect();
    let s = Sample::categorical(rows, &[2; 2048]).unwrap();
    let f = fit(&s, 1, Options::default()).unwrap();
    assert!(f.loglik.is_finite() && f.loglik < 0.0);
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
    let cmp = fits[1].comparison.as_ref().unwrap();
    let p = cmp.blrt_p.unwrap();
    assert!(p > 0.0 && p <= 1.0 && (13.0 * p - (13.0 * p).round()).abs() < 1e-12);
    assert!(cmp.vlmr_p.is_some() && cmp.lmr_p.is_some());
}

#[test]
fn sampling_weights_match_replication() {
    let c = counts();
    let mut unique_rows = Vec::new();
    let mut ws = Vec::new();
    for (i, &cnt) in c.iter().enumerate() {
        if cnt > 0 {
            unique_rows.extend([i % 4, i / 4 % 4, i / 16]);
            ws.push(cnt as f64);
        }
    }
    let s_weighted = Sample::categorical(unique_rows, &[4, 4, 2])
        .unwrap()
        .with_weights(ws)
        .unwrap();
    let s_expanded = sample();
    let opts = Options {
        starts: 40,
        tol: 1e-11,
        ..Options::default()
    };
    let f_w = fit(&s_weighted, 2, opts).unwrap();
    let f_e = fit(&s_expanded, 2, opts).unwrap();
    assert!((f_w.loglik - f_e.loglik).abs() < 1e-8);
    assert!((f_w.bic - f_e.bic).abs() < 1e-8);
    assert!((f_w.entropy - f_e.entropy).abs() < 1e-7);
}

#[test]
fn fiml_categorical_on_real_nlsw88() {
    let raw = fs::read_to_string("../../data/nlsw88.csv").expect("data/nlsw88.csv must exist");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let c_mar = idx("married");
    let c_col = idx("collgrad");
    let c_sou = idx("south");
    let c_sms = idx("smsa");
    let c_uni = idx("union");

    let mut codes: Vec<Option<usize>> = Vec::new();
    let mut missing_union = 0usize;
    let mut n = 0usize;
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        codes.push(Some(usize::from(cols[c_mar] == "Married")));
        codes.push(Some(usize::from(cols[c_col] == "College grad")));
        codes.push(Some(usize::from(cols[c_sou] == "South")));
        codes.push(Some(usize::from(cols[c_sms] == "SMSA")));
        if cols[c_uni].trim().is_empty() {
            codes.push(None);
            missing_union += 1;
        } else {
            codes.push(Some(usize::from(cols[c_uni] == "Union")));
        }
        n += 1;
    }
    assert_eq!(n, 2246);
    assert_eq!(missing_union, 368);

    let s = Sample::categorical_with_missing(codes.clone(), &[2, 2, 2, 2, 2]).unwrap();
    assert!(s.has_missing());
    let f = fit(
        &s,
        2,
        Options {
            starts: 40,
            tol: 1e-11,
            ..Options::default()
        },
    )
    .unwrap();
    assert!(f.converged);
    // Independently verify marginal observed log-likelihood over all 2,246 observations
    let mut direct_ll = 0.0;
    for row in codes.as_chunks::<5>().0 {
        let mut marg = 0.0;
        for h in 0..2 {
            let mut term = f.weights[h];
            for (j, &cell) in row.iter().enumerate() {
                if let Some(v) = cell {
                    term *= f.probabilities[(j * 2 + v) * 2 + h];
                }
            }
            marg += term;
        }
        direct_ll += marg.ln();
    }
    assert!((direct_ll - f.loglik).abs() < 1e-9);
}

#[test]
fn fiml_gaussian_eei_and_vvv() {
    let raw = fs::read_to_string("../../data/nlsw88.csv").expect("data/nlsw88.csv must exist");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let cols = [idx("wage"), idx("hours"), idx("ttl_exp"), idx("tenure")];
    let mut vals = Vec::new();
    let mut nan_count = 0usize;
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let parts: Vec<&str> = line.split(',').collect();
        for &c in &cols {
            if parts[c].trim().is_empty() {
                vals.push(f64::NAN);
                nan_count += 1;
            } else {
                vals.push(parts[c].parse::<f64>().unwrap());
            }
        }
    }
    assert!(nan_count >= 19);
    standardize_matrix(&mut vals, 4).unwrap();
    for cov in [Cov::EEI, Cov::VVI, Cov::EEE, Cov::VVV] {
        let s = Sample::gaussian_with_missing(vals.clone(), 4, cov).unwrap();
        let f1 = fit(
            &s,
            1,
            Options {
                starts: 1,
                tol: 1e-9,
                ..Options::default()
            },
        )
        .unwrap();
        let f2 = fit(
            &s,
            2,
            Options {
                starts: 12,
                tol: 1e-9,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(f1.converged && f2.converged);
        assert!(f2.loglik > f1.loglik);
    }
}

#[test]
fn bch_and_r3step_robust_cluster_se_and_rank_deficiency() {
    let raw = fs::read_to_string("../../data/sipp1991_401k.csv").expect("SIPP data required");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let item_cols = [
        idx("db"),
        idx("marr"),
        idx("twoearn"),
        idx("e401"),
        idx("pira"),
        idx("hown"),
    ];
    let c_tw = idx("tw");
    let c_age = idx("age");
    let c_educ = idx("educ");

    let mut codes = Vec::new();
    let mut tw = Vec::new();
    let mut x = Vec::new();
    let mut x_collinear = Vec::new();
    let mut clusters = Vec::new();

    for (ri, line) in lines.filter(|l| !l.trim().is_empty()).enumerate() {
        let cols: Vec<&str> = line.split(',').collect();
        for &c in &item_cols {
            codes.push(cols[c].parse::<usize>().unwrap());
        }
        let age: f64 = cols[c_age].parse::<f64>().unwrap() / 10.0;
        let educ: f64 = cols[c_educ].parse::<f64>().unwrap() / 10.0;
        tw.push(cols[c_tw].parse::<f64>().unwrap() / 1000.0);
        x.extend([1.0, age, educ]);
        // Exact rank-deficient design: 4th col = 2*age - educ
        x_collinear.extend([1.0, age, educ, 2.0 * age - educ]);
        clusters.push(ri % 40);
    }

    let s = Sample::categorical(codes, &[2, 2, 2, 2, 2, 2]).unwrap();
    let f = fit(
        &s,
        2,
        Options {
            starts: 30,
            tol: 1e-11,
            ..Options::default()
        },
    )
    .unwrap();
    assert!(f.converged);

    for se in [
        SeType::Classical,
        SeType::Hc0,
        SeType::Hc1,
        SeType::Hc2,
        SeType::Hc3,
        SeType::Crv1,
        SeType::Crv2,
        SeType::Crv3,
    ] {
        let cl = se.is_clustered().then_some(clusters.as_slice());
        let b = bch_infer(&f, &x, 3, &tw, se, cl).unwrap();
        assert!(!b.rank_deficient && b.effective_rank == 3);
        assert!(b.se.iter().all(|&s| s.is_finite() && s > 0.0));
        assert!(b.overall_wald.is_finite() && b.overall_wald >= 0.0);
        assert!(b.overall_p.is_finite() && (0.0..=1.0).contains(&b.overall_p));
        assert_eq!(b.pairwise_wald.len(), 1);

        let r = r3step_infer(&f, &x, 3, se, cl).unwrap();
        assert!(!r.rank_deficient && r.effective_rank == 3);
        assert!(r.se.iter().all(|&s| s.is_finite() && s > 0.0));
        assert!(r.odds_ratios.iter().all(|&o| o.is_finite() && o > 0.0));
    }

    // Rank-deficient design handled cleanly via SVD in both BCH and R3STEP
    let b_def = bch_infer(&f, &x_collinear, 4, &tw, SeType::Hc1, None).unwrap();
    assert!(b_def.rank_deficient && b_def.effective_rank == 3);
    assert!(b_def.coefficients.iter().all(|v| v.is_finite()));

    let r_def = r3step_infer(&f, &x_collinear, 4, SeType::Hc1, None).unwrap();
    assert!(r_def.rank_deficient && r_def.effective_rank == 3);
    assert!(r_def.coefficients.iter().all(|v| v.is_finite()));
}

#[test]
fn twostep_detailed_on_real_cms_hcris() {
    let raw =
        fs::read_to_string("../../data/cms_hcris_fy2024_sth.csv").expect("CMS HCRIS data required");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let cont = [
        idx("total_costs"),
        idx("discharges"),
        idx("beds"),
        idx("alos"),
        idx("wage_fte"),
    ];
    let cat = [idx("ownership"), idx("rural"), idx("teaching")];

    let mut values = Vec::new();
    let mut codes = Vec::new();
    let mut n = 0usize;
    for line in lines.filter(|l| !l.trim().is_empty()) {
        // Note: hospital_name may contain commas? Verify simple split or quote-safe split:
        let mut fields = Vec::new();
        let mut cur = String::new();
        let mut in_q = false;
        for ch in line.chars() {
            match ch {
                '"' => in_q = !in_q,
                ',' if !in_q => {
                    fields.push(std::mem::take(&mut cur));
                }
                _ => cur.push(ch),
            }
        }
        fields.push(cur);
        for &c in &cont {
            values.push(fields[c].parse::<f64>().unwrap());
        }
        for &c in &cat {
            codes.push(fields[c].parse::<usize>().unwrap());
        }
        n += 1;
    }
    assert_eq!(n, 2977);
    let res = two_step_detailed(
        &values,
        cont.len(),
        &codes,
        &[3, 2, 2],
        None,
        TreeConfig {
            options: TreeOptions {
                threshold: 0.2,
                fan: 32,
                max: 6,
                criterion: Criterion::Bic,
                leaf_limit: 512,
            },
            standardize: true,
            fixed_k: None,
            outlier_fraction: 0.0,
        },
    )
    .unwrap();
    assert!(res.partition.clusters >= 2 && res.partition.clusters <= 6);
    assert!(res.silhouette >= -1.0 && res.silhouette <= 1.0);
    assert_eq!(res.predictor_importance.len(), 8);
    assert!(
        res.predictor_importance
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );
    assert_eq!(res.summaries.len(), res.partition.clusters);
    let total_share: f64 = res.summaries.iter().map(|s| s.share).sum();
    assert!((total_share - 1.0).abs() < 1e-12);
}

#[test]
fn special_functions_accuracy() {
    // Exact values: P(|Z| >= 1.959963984540054) == 0.05
    assert!((math::normal_two_sided_p(1.959963984540054) - 0.05).abs() < 1e-12);
    assert!((math::normal_two_sided_p(0.0) - 1.0).abs() < 1e-14);
    // Exact chi2(2): P(X^2_2 >= x) = exp(-x/2)
    assert!((math::chi2_sf(4.0, 2) - (-2.0_f64).exp()).abs() < 1e-13);
    assert!((math::chi2_sf(10.0, 2) - (-5.0_f64).exp()).abs() < 1e-13);
    // Exact chi2(1) at 3.841458820694124 == 0.05
    assert!((math::chi2_sf(3.841458820694124, 1) - 0.05).abs() < 1e-12);
    // Exact F(2, 2): P(F_{2,2} >= f) = 1 / (1 + f)
    assert!((math::f_sf(3.0, 2.0, 2.0) - 0.25).abs() < 1e-13);
}
