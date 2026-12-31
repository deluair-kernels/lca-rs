# lca-rs

Rust library and CLI replacing IBM SPSS TwoStep Cluster, Latent GOLD, Mplus LCA/LPA, and Stata `gsem, lclass()` for applied social science, psychometrics, and survey analysis. Implements mixed-feature BIRCH CF-tree TwoStep clustering, finite-mixture Latent Class Analysis (LCA) and Latent Profile Analysis (LPA across `EEI`, `VVI`, `EEE`, `VVV`), Full Information Maximum Likelihood (FIML) under MAR, sampling weights, parallel multi-start EM, VLMR / Adjusted LMR-LRT and parallel BLRT, and bias-adjusted 3-step BCH and R3STEP regressions with Classical, HC0–HC3, and CRV1–CRV3 inference.

## Capabilities

- **Mixed-Feature TwoStep Clustering (`two_step`, `two_step_detailed`)**: BIRCH CF-tree pre-clustering with SPSS log-likelihood distance, z-score standardization, automatic BIC/AIC change- and merge-distance-ratio selection (or fixed K), observation weights, optional outlier-leaf absorption, Silhouette cluster quality, and SPSS-style Predictor Importance (`-log10(p)` from ANOVA F-tests and Pearson chi-square tests).
- **Latent Class & Latent Profile Mixtures (`fit`, `enumerate`, `initialized`)**:
  - Categorical LCA with automatic unique-pattern compression and MAR FIML (`Sample::categorical_with_missing`).
  - Gaussian LPA (`EEI`, `VVI`, `EEE`, `VVV`) with cache-blocked single-pass fused E+M kernels, centered ANOVA scatter updates, packed lower-triangular `L^{-1}`, `rayon` row parallelism, and exact Little & Rubin conditional-expectation MAR FIML (`Sample::gaussian_with_missing`).
  - Non-negative sampling/frequency weights (`Sample::with_weights`).
  - Diverse parallel multi-start initialization (500 starts default; mixing k-means++, random centers, and random soft assignments for Gaussian mixtures).
- **Model Selection & Classification Diagnostics**: AIC, Bozdogan AIC3, CAIC, BIC, SABIC, Integrated Completed Likelihood (ICL), relative entropy, minimum class proportion, `K x K` Average Latent Class Posterior Probability (AvePP) matrix, analytical-score VLMR and Adjusted LMR-LRT, and parallel parametric Bootstrap LRT (BLRT) preserving observed missingness masks and weights.
- **3-Step Auxiliary Inference (`bch_infer`, `r3step_infer`)**:
  - Bias-adjusted BCH distal-outcome regression with joint cross-class variance-covariance matrix, overall and pairwise Wald chi-square tests across latent classes, and SVD fallback for indefinite BCH weights or rank-deficient designs.
  - Bias-adjusted R3STEP multinomial logit covariate prediction with SVD subspace projection for rank-deficient designs, odds ratios, z-statistics, and p-values.
  - Eight variance estimators: `Classical`, `HC0`, `HC1`, `HC2`, `HC3`, `CRV1`, `CRV2`, and exact `O(G * p^3)` leave-one-cluster-out jackknife `CRV3`.

## Quick Start

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked

# Real SIPP 1991 LCA (K=1..5, 500 multi-starts, BLRT, 3-step BCH distal wealth & R3STEP covariates)
target/release/lca-cli fit \
  --mode lca --input data/sipp1991_401k.csv \
  --cols db,marr,twoearn,e401,pira,hown \
  --kmax 5 --starts 500 --boot 100 \
  --distal tw --cov age,educ,fsize --se hc3

# Real NLSW88 FIML LCA (retains all 2,246 observations despite 368 missing union rows; auto-encodes strings)
target/release/lca-cli fit \
  --mode lca --input data/nlsw88.csv \
  --cols married,collgrad,south,smsa,union \
  --kmax 2 --starts 200 --missing fiml \
  --distal wage --cov age,ttl_exp --se hc1 --json

# Real SIPP 1991 Gaussian LPA (VVV full covariance, z-standardized)
target/release/lca-cli fit \
  --mode VVV --input data/sipp1991_401k.csv \
  --cols age,educ,fsize,inc --kmax 3 --starts 60 --standardize

# Real CMS HCRIS FY2024 Hospital SPSS TwoStep Clustering (mixed continuous + categorical)
target/release/lca-cli twostep \
  --input data/cms_hcris_fy2024_sth.csv \
  --cont total_costs,discharges,beds,alos,wage_fte \
  --cat ownership,rural,teaching --kmax 6
```

`lca-cli` natively reads headered or headerless RFC-4180 CSV and JSON record arrays, handles missing tokens (`""`, `NA`, `NaN`, `null`, `.`), encodes string categories deterministically, and emits human-readable tables or `--json`. Legacy positional syntax (`lca-cli lca|EEI|VVI|EEE|VVV|tree FILE ...`) remains supported.

### Rust Library

```rust
use lca_core::{enumerate, bch_infer, r3step_infer, Options, Sample, SeType};

let sample = Sample::categorical_with_missing(codes, &[2, 2, 2, 2, 2])?
    .with_weights(survey_weights)?;
let models = enumerate(&sample, 4, Options::default(), 200)?;
let best = &models[2].fit;
let bch = bch_infer(best, &design, p, &distal_y, SeType::Crv3, Some(&cluster_ids))?;
let r3 = r3step_infer(best, &design, p, SeType::Hc3, None)?;
```

## Real Empirical Results

All empirical findings below are reproduced directly from the real public datasets committed in [data/](data/) (checksums and provenance in [data/MANIFEST.md](data/MANIFEST.md)) and recorded verbatim in [benchmarks/results.json](benchmarks/results.json).

### 1. U.S. Household Retirement & Asset Typology (SIPP 1991 401(k), N = 9,915)

Indicators: `db` (defined-benefit pension), `marr` (married), `twoearn` (dual-earner), `e401` (401(k) eligible), `pira` (IRA holder), `hown` (homeowner). 500 multi-starts per K, 100 BLRT replicates.

| K | Log-Lik | Params | AIC | BIC | SABIC | ICL | Entropy | Min Class | LMR p | BLRT p |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -37,568.79 | 6 | 75,149.6 | 75,192.8 | 75,173.7 | 75,192.8 | 1.0000 | 1.0000 | — | — |
| 2 | -34,221.70 | 13 | 68,469.4 | 68,563.0 | 68,521.7 | 70,786.2 | 0.8383 | 0.4538 | 0.00005 | 0.0099 |
| 3 | -33,634.37 | 20 | 67,308.7 | 67,452.8 | 67,389.2 | 71,650.5 | 0.8073 | 0.2069 | 0.00005 | 0.0099 |
| 4 | -33,371.70 | 27 | 66,797.4 | 66,991.8 | 66,906.0 | 74,525.5 | 0.7260 | 0.1731 | 0.00005 | 0.0099 |
| 5 | -33,192.58 | 34 | 66,453.2 | 66,698.0 | 66,590.0 | 75,600.9 | 0.7210 | 0.1404 | 0.00005 | 0.0099 |

At **K = 3** (AvePP diagonal `[0.936, 0.927, 0.835]`, all above the 0.80 classification threshold):
- **Class 0 — Single Pension-Covered Savers (20.7%)**: `P(db)=0.650`, `P(e401)=0.530`, `P(hown)=0.542`, `P(marr)=0.000`, `P(twoearn)=0.000`.
- **Class 1 — Married Dual-Earner Asset Accumulators (52.3%)**: `P(marr)=1.000`, `P(twoearn)=0.727`, `P(hown)=0.804`, `P(e401)=0.468`, `P(pira)=0.318`.
- **Class 2 — Uncovered / Low-Asset Households (27.0%)**: `P(db)=0.000`, `P(e401)=0.062`, `P(pira)=0.095`, `P(hown)=0.380`, `P(twoearn)=0.001`.
- **3-Step BCH Distal Total Wealth (`tw`, USD; HC3 SEs, controlling for `age`, `educ`, `fsize`)**: Overall intercept equality Wald `chi2(2) = 44.82` (`p = 1.85e-10`). Each year of education associates with `+$9,111` (`SE $837`) total wealth in Class 1 and `+$8,297` (`SE $948`) in Class 0, versus `+$1,511` (`SE $695`) in Class 2.
- **3-Step R3STEP Covariates (HC3 SEs, ref = Class 2)**: Education strongly increases odds of Class 0 (`OR = 1.30`, `p < 1e-12`) and Class 1 (`OR = 1.25`, `p < 1e-12`); family size separates Class 0 single savers (`OR = 0.48`) from Class 1 married households (`OR = 2.22`).

### 2. SIPP 1991 Gaussian LPA Covariance Comparison (N = 9,915; Standardized `age`, `educ`, `fsize`, `inc`)

| Model | K = 1 BIC | K = 2 BIC | K = 3 BIC | K = 3 ICL | K = 3 Entropy | K = 3 Min Class |
|---|---:|---:|---:|---:|---:|---:|
| EEI | 112,619.8 | 109,861.6 | 108,456.2 | 113,131.0 | 0.7854 | 0.1091 |
| VVI | 112,619.8 | 86,373.9 | 67,941.5 | 71,447.7 | 0.8391 | 0.2227 |
| EEE | 110,087.8 | 107,937.3 | 106,553.9 | 110,496.9 | 0.8190 | 0.0716 |
| VVV | 110,087.8 | 83,942.3 | 66,598.2 | 70,158.0 | 0.8366 | 0.2461 |

### 3. Missing-Data FIML LCA (BLS NLSW 1988, N = 2,246; 368 Missing `union` Entries)

Indicators: `married`, `collgrad`, `south`, `smsa`, `union` (16.4% missing in `union`).
- **FIML (N = 2,246, 0 dropped)**: `K = 2` converges to `LL = -6,570.7735` (`BIC = 13,226.43`, class shares `63.7% / 36.3%`), matching StataNow 19.5 SE `gsem` FIML to `3.69e-9` absolute (`5.61e-13` relative).
- **Listwise deletion (N = 1,878, 368 dropped)**: Discards 16.4% of respondents (`LL = -5,670.2812`, `BIC = 11,423.48`).

### 4. U.S. Acute-Care Hospital Segmentation via SPSS TwoStep (CMS HCRIS FY2024, N = 2,977)

Mixed inputs: continuous (`total_costs`, `discharges`, `beds`, `alos`, `wage_fte`, z-standardized) + categorical (`ownership`, `rural`, `teaching`). Automatic BIC ratio selection yields **K = 2** clusters from 474 BIRCH pre-clusters (`Silhouette = 0.1744`):
- **Cluster 0 — Large / Teaching Medical Centers (n = 1,463; 49.1%)**: mean total costs `$580.4M`, `16,020` discharges, `310.7` beds, ALOS `5.12` days, `93.0%` teaching.
- **Cluster 1 — Community Non-Teaching Hospitals (n = 1,514; 50.9%)**: mean total costs `$147.8M`, `4,768` discharges, `107.4` beds, ALOS `4.07` days, `0.0%` teaching.
- **SPSS Predictor Importance**: `teaching = 1.000`, `discharges = 0.272`, `beds = 0.268`, `total_costs = 0.196`, `ownership = 0.032`, `alos = 0.026`, `wage_fte = 0.017`, `rural = 0.002`.

## Same-Host 5-Engine Benchmarks & Numerical Parity

Measured on **Apple M4 (10-core, macOS 26.7.5 arm64)** using `rustc 1.101.0` (`-C target-cpu=native`, LTO fat), `Apple clang 21.0.0` (`-O3 -mcpu=native`), `Python 3.12.13` (`NumPy 2.6.0`, `SciPy 1.18.1`, `scikit-learn 1.10.0`), `R 4.6.2`, and **actual StataNow 19.5 SE** (`gsem, lclass()`). All timings are in-process compute medians across 7–9 timed runs after warmup (excluding process startup and CSV I/O). Full raw runs, suite wall-clock totals, and SHA-256 data checksums are in [benchmarks/results.json](benchmarks/results.json).

### Median Compute Time (ms) & Speedup vs Rust (1.00×)

| Workload | Rust (`lca-rs`) | Clang `-O3 -mcpu=native` | Python (`NumPy` / `sklearn`) | R 4.6.2 | StataNow 19.5 SE (`gsem`) | Max Rel Log-Lik Diff |
|---|---:|---:|---:|---:|---:|---:|
| **SIPP LCA Fixed** (N=9,915, 6 items, K=2, 50 iters) | **0.164 ms** | 0.159 ms (0.97× grouped) / 3.019 ms (18.4× rowwise) | 25.50 ms (**155.2×**) | 23.00 ms (**139.9×**) | — | `7.65e-15` |
| **SIPP LCA MLE** (N=9,915, 6 items, K=2, converged) | **0.247 ms** | 0.106 ms (0.43× grouped) | 68.17 ms (**276.3×**) | 58.00 ms (**235.1×**) | 529.0 ms (**2,144.6×**) | `4.51e-13` (vs Stata) |
| **SIPP LPA EEI Fixed** (N=9,915, D=4, K=2, 50 iters) | **5.689 ms** | 8.971 ms (**1.58×**) | 39.73 ms (**6.98×**) | 57.00 ms (**10.0×**) | — | `2.65e-15` |
| **SIPP LPA EEI MLE** (N=9,915, D=4, K=2, converged) | **8.114 ms** | — | — | — | 918.0 ms (**113.1×**) | `1.83e-14` (vs Stata) |
| **SIPP LPA VVV Fixed** (N=9,915, D=4, K=2, 50 iters) | **11.195 ms** | 11.690 ms (**1.04×**) | 67.94 ms (**6.07×**) / 45.99 ms `sklearn` (**4.11×**) | 57.00 ms (**5.09×**) | — | `4.37e-15` (vs `sklearn`) |
| **NLSW88 FIML LCA MLE** (N=2,246, 368 missing, K=2) | **1.088 ms** | — | — | — | 113.0 ms (**103.9×**) | `5.61e-13` (vs Stata) |
| **200k Stress LCA** (N=200,000, 6 items, K=4, 30 iters) | **1.512 ms** | 1.473 ms (0.97× grouped) | 354.7 ms (**234.6×**) | 453.0 ms (**299.6×**) | — | `9.36e-13` |
| **200k Stress LPA EEI** (N=200,000, D=6, K=4, 30 iters) | **85.14 ms** | 213.9 ms (**2.51×**) | 991.1 ms (**11.6×**) | 1,725.0 ms (**20.3×**) | — | `2.77e-14` |
| **200k Stress LPA VVV** (N=200,000, D=6, K=4, 30 iters) | **180.66 ms** | 272.9 ms (**1.51×**) | 1,380.5 ms (**7.64×**) / 921.3 ms `sklearn` (**5.10×**) | 1,845.0 ms (**10.2×**) | — | `1.27e-14` |
| **50k Stress TwoStep** (N=50,000, 4 cont + 4 cat, Kmax=6) | **164.15 ms** | — | — | — | — | — |

End-to-end suite wall-clock totals (including CSV loading, warmup, and all timed runs): Rust `3.89 s`, Clang `4.33 s`, StataNow 19.5 SE (3 MLE workloads × 7 runs) `13.85 s`, R `34.78 s`.

*Note on Clang vs Rust in LCA*: On `sipp_lca_mle`, `clang_grouped` reuses a pre-allocated output buffer without input validation (`0.106 ms`), whereas `lca-rs`'s `initialized()` validates every responsibility row, allocates a fresh `Fit`, and computes full information criteria, entropy, and AvePP (`0.247 ms`). On `200k` rows, Rust matches grouped Clang (`1.512 ms` vs `1.473 ms`, `0.97×`) and beats single-threaded Clang by `1.51×–2.51×` on Gaussian LPA through fused single-pass E+M kernels and `rayon` row parallelism.

## Local Verification

All verification runs locally via [scripts/verify.sh](scripts/verify.sh) (zero GitHub Actions hosted CI):

```sh
./scripts/verify.sh
```

It checks for forbidden hosted workflows or tracked runner artifacts, enforces `cargo fmt --check` and `cargo clippy -- -D warnings`, builds release binaries with `-C target-cpu=native`, runs all 11 release unit/integration tests (covering SIPP, NLSW88 FIML, CMS HCRIS TwoStep, sampling weights, rank-deficient BCH/R3STEP, and all 8 SE estimators), runs independent SciPy/closed-form checks, and executes the full 5-engine benchmark suite.

## Honest Limitations

- **Mixture identifiability**: EM can settle in local maxima on heavy-tailed continuous distributions (e.g., raw net financial assets with extreme right-tail kurtosis); transform highly skewed variables or run high multi-start counts (`--starts 500+`) and inspect `min_class_prop` and `AvePP`.
- **TwoStep order sensitivity**: BIRCH CF-tree insertion order affects pre-cluster leaves; IBM SPSS proprietary noise-tree heuristics can yield different leaf counts than `lca-rs`.
- **LMR-LRT regularity & FIML**: Analytical-score LMR-LRT filters boundary probabilities (`<= 2e-5`) to active interior coordinates; for Gaussian FIML with missing continuous variables, LMR returns `NA` (use BLRT and BIC/ICL instead).
- **BCH negative weights**: When classification entropy is low, `D^{-1}` produces large negative weights; `bch_infer` handles indefinite `X^T W X` via SVD fallback and reports robust/clustered sandwich SEs, though severe low-entropy overlap degrades any 3-step estimator.
