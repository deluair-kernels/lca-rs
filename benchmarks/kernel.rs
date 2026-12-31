use lca_core::{
    Cov, Criterion, Options, Sample, TreeConfig, TreeOptions, initialized, standardize_matrix,
    two_step_detailed,
};
use std::{env, fs, hint::black_box, time::Instant};

struct SippData {
    n: usize,
    lca_codes: Vec<usize>, // n * 6: db, marr, twoearn, e401, pira, hown
    lpa4_std: Vec<f64>,    // n * 4: z_inc, z_net_tfa, z_age, z_educ (sample sd ddof=1)
    lpa6_std: Vec<f64>,    // n * 6: z_inc, z_net_tfa, z_tw, z_age, z_educ, z_fsize
    init2: Vec<f64>,       // n * 2: p1 = (1 + sum(items)) / 8
    init4: Vec<f64>,       // n * 4 deterministic responsibilities
}

fn load_sipp(path: &str) -> SippData {
    let raw = fs::read_to_string(path).expect("failed to read sipp1991_401k.csv");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let cat_cols = [
        idx("db"),
        idx("marr"),
        idx("twoearn"),
        idx("e401"),
        idx("pira"),
        idx("hown"),
    ];
    let cont4 = [idx("age"), idx("educ"), idx("fsize"), idx("inc")];
    let cont6 = [
        idx("inc"),
        idx("net_tfa"),
        idx("tw"),
        idx("age"),
        idx("educ"),
        idx("fsize"),
    ];

    let mut lca_codes = Vec::new();
    let mut lpa4 = Vec::new();
    let mut lpa6 = Vec::new();
    let mut init2 = Vec::new();
    let mut init4 = Vec::new();
    let mut n = 0usize;

    for line in lines.filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        let mut s_cat = 0usize;
        for &c in &cat_cols {
            let v: usize = cols[c].trim().parse().unwrap();
            lca_codes.push(v);
            s_cat += v;
        }
        for &c in &cont4 {
            lpa4.push(cols[c].trim().parse::<f64>().unwrap());
        }
        for &c in &cont6 {
            lpa6.push(cols[c].trim().parse::<f64>().unwrap());
        }
        let p1 = (1.0 + s_cat as f64) / 8.0;
        init2.extend([p1, 1.0 - p1]);

        let mut w = [0.10_f64; 4];
        w[(s_cat + n) % 4] += 0.60;
        init4.extend(w);
        n += 1;
    }
    standardize_matrix(&mut lpa4, 4).unwrap();
    standardize_matrix(&mut lpa6, 6).unwrap();

    SippData {
        n,
        lca_codes,
        lpa4_std: lpa4,
        lpa6_std: lpa6,
        init2,
        init4,
    }
}

fn load_nlsw88(path: &str) -> (Sample, Vec<f64>) {
    let raw = fs::read_to_string(path).expect("failed to read nlsw88.csv");
    let mut lines = raw.lines();
    let hdr: Vec<&str> = lines.next().unwrap().split(',').collect();
    let idx = |name: &str| hdr.iter().position(|&h| h == name).unwrap();
    let c_mar = idx("married");
    let c_col = idx("collgrad");
    let c_sou = idx("south");
    let c_sms = idx("smsa");
    let c_uni = idx("union");

    let mut codes: Vec<Option<usize>> = Vec::new();
    let mut init2 = Vec::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        let m = usize::from(cols[c_mar] == "Married");
        let g = usize::from(cols[c_col] == "College grad");
        let s = usize::from(cols[c_sou] == "South");
        let sm = usize::from(cols[c_sms] == "SMSA");
        let u = if cols[c_uni].trim().is_empty() {
            None
        } else {
            Some(usize::from(cols[c_uni] == "Union"))
        };
        codes.extend([Some(m), Some(g), Some(s), Some(sm), u]);
        let p1 = (1.0 + (m + g + s + sm) as f64) / 6.0;
        init2.extend([p1, 1.0 - p1]);
    }
    let sample = Sample::categorical_with_missing(codes, &[2, 2, 2, 2, 2]).unwrap();
    (sample, init2)
}

fn tile_stress(sipp: &SippData, target_n: usize) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let mut lca = Vec::with_capacity(target_n * 6);
    let mut lpa6 = Vec::with_capacity(target_n * 6);
    let mut init4 = Vec::with_capacity(target_n * 4);
    for i in 0..target_n {
        let src = i % sipp.n;
        let rep = (i / sipp.n) as f64;
        lca.extend_from_slice(&sipp.lca_codes[src * 6..(src + 1) * 6]);
        for j in 0..6 {
            // Deterministic tiny empirical perturbation (~1e-3) to preserve exact covariance structure without exact duplicates
            let jitter =
                (((i * 131 + j * 17) % 1009) as f64 / 1009.0 - 0.5) * 0.01 * (1.0 + 0.05 * rep);
            lpa6.push(sipp.lpa6_std[src * 6 + j] + jitter);
        }
        init4.extend_from_slice(&sipp.init4[src * 4..(src + 1) * 4]);
    }
    (lca, lpa6, init4)
}

fn posterior_moment(post: &[f64], k: usize) -> f64 {
    post.chunks_exact(k)
        .enumerate()
        .map(|(i, r)| (i + 1) as f64 * r[0])
        .sum()
}

fn bench_em(name: &str, s: &Sample, k: usize, opts: Options, init: &[f64], runs: usize) {
    for run in 0..=runs {
        let start = Instant::now();
        let f = black_box(initialized(black_box(s), k, opts, init).unwrap());
        let elapsed = start.elapsed().as_secs_f64();
        if run > 0 {
            let moment = posterior_moment(&f.posterior, k);
            println!(
                "{name} {elapsed:.9} {:.15} {:.12} {}",
                f.loglik, moment, f.iterations
            );
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("all");
    let sipp = load_sipp("data/sipp1991_401k.csv");

    if mode == "all" || mode == "sipp_lca_fixed" {
        let s = Sample::categorical(sipp.lca_codes.clone(), &[2, 2, 2, 2, 2, 2]).unwrap();
        let opts = Options {
            iterations: 50,
            tol: 0.0,
            ..Options::default()
        };
        bench_em("sipp_lca_fixed", &s, 2, opts, &sipp.init2, 9);
    }

    if mode == "all" || mode == "sipp_lca_mle" {
        let s = Sample::categorical(sipp.lca_codes.clone(), &[2, 2, 2, 2, 2, 2]).unwrap();
        let opts = Options {
            iterations: 5000,
            tol: 1e-14,
            ..Options::default()
        };
        bench_em("sipp_lca_mle", &s, 2, opts, &sipp.init2, 9);
    }

    if mode == "all" || mode == "sipp_lpa_eei_fixed" {
        let s = Sample::gaussian(sipp.lpa4_std.clone(), 4, Cov::EEI).unwrap();
        let opts = Options {
            iterations: 50,
            tol: 0.0,
            ridge: 1e-6,
            ..Options::default()
        };
        bench_em("sipp_lpa_eei_fixed", &s, 2, opts, &sipp.init2, 9);
    }

    if mode == "all" || mode == "sipp_lpa_eei_mle" {
        let s = Sample::gaussian(sipp.lpa4_std.clone(), 4, Cov::EEI).unwrap();
        let opts = Options {
            iterations: 5000,
            tol: 1e-14,
            ridge: 1e-12,
            ..Options::default()
        };
        bench_em("sipp_lpa_eei_mle", &s, 2, opts, &sipp.init2, 9);
    }

    if mode == "all" || mode == "sipp_lpa_vvv_fixed" {
        let s = Sample::gaussian(sipp.lpa4_std.clone(), 4, Cov::VVV).unwrap();
        let opts = Options {
            iterations: 50,
            tol: 0.0,
            ridge: 1e-6,
            ..Options::default()
        };
        bench_em("sipp_lpa_vvv_fixed", &s, 2, opts, &sipp.init2, 9);
    }

    if mode == "all" || mode == "nlsw88_fiml_mle" {
        let (s, init2) = load_nlsw88("data/nlsw88.csv");
        let opts = Options {
            iterations: 5000,
            tol: 1e-14,
            ..Options::default()
        };
        bench_em("nlsw88_fiml_mle", &s, 2, opts, &init2, 9);
    }

    if mode == "all" || mode == "stress_200k" {
        let (lca200, lpa200, init4) = tile_stress(&sipp, 200_000);
        let s_lca = Sample::categorical(lca200, &[2, 2, 2, 2, 2, 2]).unwrap();
        let opts30 = Options {
            iterations: 30,
            tol: 0.0,
            ridge: 1e-6,
            ..Options::default()
        };
        bench_em("stress_lca_200k", &s_lca, 4, opts30, &init4, 7);

        let s_eei = Sample::gaussian(lpa200.clone(), 6, Cov::EEI).unwrap();
        bench_em("stress_lpa_eei_200k", &s_eei, 4, opts30, &init4, 7);

        let s_vvv = Sample::gaussian(lpa200, 6, Cov::VVV).unwrap();
        bench_em("stress_lpa_vvv_200k", &s_vvv, 4, opts30, &init4, 7);
    }

    if mode == "all" || mode == "stress_twostep_50k" {
        let target_n = 50_000;
        let mut vals = Vec::with_capacity(target_n * 4);
        let mut codes = Vec::with_capacity(target_n * 4);
        for i in 0..target_n {
            let src = i % sipp.n;
            vals.extend_from_slice(&sipp.lpa4_std[src * 4..(src + 1) * 4]);
            codes.extend_from_slice(&sipp.lca_codes[src * 6..src * 6 + 4]);
        }
        let cfg = TreeConfig {
            options: TreeOptions {
                threshold: 0.2,
                fan: 32,
                max: 6,
                criterion: Criterion::Bic,
                leaf_limit: 512,
            },
            standardize: false,
            fixed_k: None,
            outlier_fraction: 0.0,
        };
        for run in 0..=7 {
            let start = Instant::now();
            let res =
                black_box(two_step_detailed(&vals, 4, &codes, &[2, 2, 2, 2], None, cfg).unwrap());
            let elapsed = start.elapsed().as_secs_f64();
            if run > 0 {
                println!(
                    "stress_twostep_50k {elapsed:.9} {:.15} {:.12} {}",
                    res.partition.scores[0], res.silhouette, res.partition.clusters
                );
            }
        }
    }
}
