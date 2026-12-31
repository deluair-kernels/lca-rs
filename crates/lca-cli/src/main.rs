use lca_core::*;
use std::{env, fs, process::ExitCode};
type Error = Box<dyn std::error::Error>;
fn read(path: &str) -> std::result::Result<(Vec<f64>, usize), Error> {
    let data = fs::read_to_string(path)?;
    let mut x = Vec::new();
    let mut d = 0;
    for line in data.lines() {
        let start = x.len();
        for v in line.split(',') {
            let a: f64 = v.trim().parse()?;
            if !a.is_finite() {
                return Err("nonfinite input".into());
            }
            x.push(a)
        }
        if d == 0 {
            d = x.len()
        }
        if x.len() - start != d {
            return Err("ragged input".into());
        }
    }
    if d == 0 {
        return Err("empty input".into());
    }
    Ok((x, d))
}
type Mixed = (Vec<f64>, Vec<usize>, Vec<usize>);
fn split(x: &[f64], d: usize, num: usize) -> std::result::Result<Mixed, Error> {
    if num > d {
        return Err("too many continuous columns".into());
    }
    let mut levels = vec![0; d - num];
    let mut values = vec![];
    let mut codes = vec![];
    for row in x.chunks_exact(d) {
        values.extend_from_slice(&row[..num]);
        for (&v, l) in row[num..].iter().zip(&mut levels) {
            if v.fract() != 0. || v < 0. || v >= (x.len() / d) as f64 {
                return Err("use compact zero-based category codes".into());
            }
            codes.push(v as usize);
            *l = (*l).max(v as usize + 1)
        }
    }
    Ok((values, codes, levels))
}
fn run() -> std::result::Result<(), Error> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "lca-cli lca|EEI|VVI|EEE|VVV FILE KMAX STARTS BOOT [AUX]\nlca-cli tree FILE KMAX CONTINUOUS THRESHOLD bic|aic";
    if args.len() < 5 || args.len() > 6 {
        return Err(usage.into());
    }
    let (x, d) = read(&args[1])?;
    let max = args[2].parse()?;
    let s = match args[0].as_str() {
        "tree" => {
            let num = args[3].parse()?;
            let (v, c, l) = split(&x, d, num)?;
            let criterion = match args.get(5).map(String::as_str) {
                Some("bic") => Criterion::Bic,
                Some("aic") => Criterion::Aic,
                _ => return Err(usage.into()),
            };
            let t = two_step(
                &v,
                num,
                &c,
                &l,
                TreeOptions {
                    threshold: args[4].parse()?,
                    fan: 32,
                    max,
                    criterion,
                    leaf_limit: 1024,
                },
            )?;
            println!("{t:?}");
            return Ok(());
        }
        "lca" => {
            let (_, c, l) = split(&x, d, 0)?;
            Sample::categorical(c, &l)?
        }
        mode => Sample::gaussian(
            x,
            d,
            match mode {
                "EEI" => Cov::EEI,
                "VVI" => Cov::VVI,
                "EEE" => Cov::EEE,
                "VVV" => Cov::VVV,
                _ => return Err(usage.into()),
            },
        )?,
    };
    let models = enumerate(
        &s,
        max,
        Options {
            starts: args[3].parse()?,
            ..Options::default()
        },
        args[4].parse()?,
    )?;
    println!("K,LL,BIC,SABIC,entropy,converged,LR,adjusted_LR,LMR_p,BLRT_p");
    for model in &models {
        let f = &model.fit;
        print!(
            "{},{},{},{},{},{}",
            f.weights.len(),
            f.loglik,
            f.bic,
            f.sabic,
            f.entropy,
            f.converged
        );
        let display = |v: Option<f64>| v.map_or("NA".into(), |p| p.to_string());
        if let Some(t) = &model.comparison {
            println!(
                ",{},{},{},{}",
                t.lr,
                t.adjusted_lr,
                display(t.lmr_p),
                display(t.blrt_p)
            )
        } else {
            println!(",NA,NA,NA,NA")
        }
    }
    let f = &models.last().unwrap().fit;
    if let Some(path) = args.get(5) {
        let (a, p) = read(path)?;
        let mut design = vec![];
        let mut y = vec![];
        for row in a.chunks_exact(p) {
            design.push(1.);
            design.extend_from_slice(&row[1..]);
            y.push(row[0])
        }
        println!("BCH {:?}", bch(f, &design, p, &y)?);
        println!("R3STEP {:?}", r3step(f, &design, p)?);
    }
    println!(
        "weights {:?}\nprobabilities {:?}\nmeans {:?}\ncovariance {:?}\nposterior {:?}",
        f.weights, f.probabilities, f.means, f.covariance, f.posterior
    );
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
