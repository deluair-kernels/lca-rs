//! High-precision special functions for statistical p-values (zero external dependencies).
#![allow(clippy::excessive_precision)]
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Complementary error function erfc(x), accurate to ~1e-15 across R.
/// Uses Cody's rational Chebyshev approximation (TOMS Algorithm 715).
pub fn erfc(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            0.0
        } else {
            2.0
        };
    }
    let y = x.abs();
    let res = if y <= 0.46875 {
        const A: [f64; 5] = [
            3.1611237438705656e0,
            1.1386415415105016e2,
            3.7748523768530202e2,
            3.2093775891384695e3,
            1.8577770618460315e-1,
        ];
        const B: [f64; 4] = [
            2.3601290952344121e1,
            2.4402463793444417e2,
            1.2826165260773723e3,
            2.8442368334391706e3,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = y * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_val
    } else if y <= 4.0 {
        const C: [f64; 9] = [
            5.6418849698867009e-1,
            8.8831497943883759e0,
            6.6119190637141629e1,
            2.9863513819740013e2,
            8.8195222124176909e2,
            1.7120476126340706e3,
            2.0510783778260715e3,
            1.2303393547979973e3,
            2.1531153547440385e-8,
        ];
        const D: [f64; 8] = [
            1.5744926110709835e1,
            1.1769395089131250e2,
            5.3718110186200986e2,
            1.6213895745666902e3,
            3.2907992357334596e3,
            4.3626190901432472e3,
            3.4393676741437216e3,
            1.2303393548037494e3,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let r = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else if y < 26.543 {
        const P: [f64; 6] = [
            3.0532663496123234e-1,
            3.6034489994980444e-1,
            1.2578172611122925e-1,
            1.6083785148742277e-2,
            6.5874916152983780e-4,
            1.6315387137302098e-2,
        ];
        const Q: [f64; 5] = [
            2.5685201922898224e0,
            1.8729528499234605e0,
            5.2790510295142841e-1,
            6.0518341312441319e-2,
            2.3352049762686919e-3,
        ];
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let r = ysq * (xnum + P[4]) / (xden + Q[4]);
        let r = (1.0 / PI.sqrt() - r) / y;
        let ysq_t = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_t) * (y + ysq_t);
        (-ysq_t * ysq_t).exp() * (-del).exp() * r
    } else {
        0.0
    };
    if x < 0.0 { 2.0 - res } else { res }
}

/// Two-sided standard normal p-value: P(|Z| >= |z|).
pub fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_nan() { f64::NAN } else { 0.0 };
    }
    erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Lanczos log-gamma for x > 0, accurate to ~1e-15.
pub fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Upper regularized incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a).
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() || !a.is_finite() || a <= 0.0 {
        return f64::NAN;
    }
    let lg = ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..500 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lg).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-300;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - lg).exp() * h).clamp(0.0, 1.0)
    }
}

/// Chi-square upper-tail p-value: P(X^2_df >= stat).
pub fn chi2_sf(stat: f64, df: usize) -> f64 {
    if df == 0 {
        return f64::NAN;
    }
    if stat <= 0.0 {
        return 1.0;
    }
    if df == 1 {
        return erfc((stat * 0.5).sqrt()).clamp(0.0, 1.0);
    }
    gamma_q(0.5 * df as f64, 0.5 * stat)
}

/// -log10(P(X^2_df >= stat)) with asymptotic tail fallback when p underflows f64.
pub fn chi2_neg_log10_p(stat: f64, df: usize) -> f64 {
    let p = chi2_sf(stat, df);
    if p > 1e-300 {
        return (-p.log10()).max(0.0);
    }
    // Asymptotic Wilson-Hilferty / log-density tail approximation for extreme chi2
    let a = 0.5 * df as f64;
    let x = 0.5 * stat;
    let ln_p = -x + (a - 1.0) * x.ln() - ln_gamma(a);
    (-ln_p / std::f64::consts::LN_10).max(0.0)
}

/// Regularized incomplete beta function I_x(a, b) via Lentz continued fraction.
pub fn beta_inc(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    let cf = |x: f64, a: f64, b: f64| -> f64 {
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=500 {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = 1.0 + aa / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            h *= d * c;
            let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = 1.0 + aa / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        h
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * cf(x, a, b) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * cf(1.0 - x, b, a) / b).clamp(0.0, 1.0)
    }
}

/// F-distribution upper-tail p-value: P(F_{d1, d2} >= f).
pub fn f_sf(f_stat: f64, d1: f64, d2: f64) -> f64 {
    if f_stat <= 0.0 {
        return 1.0;
    }
    if d1 <= 0.0 || d2 <= 0.0 || !f_stat.is_finite() {
        return f64::NAN;
    }
    let x = d2 / (d2 + d1 * f_stat);
    beta_inc(x, 0.5 * d2, 0.5 * d1)
}

/// -log10(P(F_{d1, d2} >= f)) with log-tail fallback when p underflows f64.
pub fn f_neg_log10_p(f_stat: f64, d1: f64, d2: f64) -> f64 {
    let p = f_sf(f_stat, d1, d2);
    if p > 1e-300 {
        return (-p.log10()).max(0.0);
    }
    let a = 0.5 * d2;
    let b = 0.5 * d1;
    let x = (d2 / (d2 + d1 * f_stat)).max(1e-300);
    let ln_p =
        ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln() - a.ln();
    (-ln_p / std::f64::consts::LN_10).max(0.0)
}
