use lca_core::{Options, Sample, initialized};
use std::{hint::black_box, time::Instant};
fn main() {
    let mut x = vec![];
    let mut init = vec![];
    for (i, n) in include_str!("counts.txt").split_whitespace().enumerate() {
        for _ in 0..n.parse::<usize>().unwrap() {
            x.extend([i % 4, i / 4 % 4, i / 16]);
            let p = (2 + i % 4 + i / 4 % 4 + i / 16) as f64 / 12.;
            init.extend([p, 1. - p]);
        }
    }
    let s = Sample::categorical(x, &[4, 4, 2]).unwrap();
    let opts = Options {
        iterations: 30,
        tol: 0.,
        ..Options::default()
    };
    for i in 0..10 {
        let start = Instant::now();
        let f = black_box(initialized(black_box(&s), 2, opts, &init).unwrap());
        let elapsed = start.elapsed().as_secs_f64();
        assert_eq!(f.iterations, 30);
        let moment: f64 = f
            .posterior
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, r)| (i + 1) as f64 * r[0])
            .sum();
        if i > 0 {
            println!("{elapsed} {} {moment}", f.loglik)
        }
    }
}
