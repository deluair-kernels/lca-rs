# lca-rs

Rust library and CLI for mixed-feature TwoStep clustering, latent class analysis (LCA) and latent profile analysis (LPA). Use TwoStep for hard assignments across mixed feature types. Use a mixture for posterior probabilities, class-count tests and corrected auxiliary regressions.

## Run

```sh
cargo build --release --locked
target/release/lca-cli tree mixed.csv 8 3 0.2 bic
target/release/lca-cli lca items.csv 4 500 0
target/release/lca-cli EEE profiles.csv 3 500 500 auxiliary.csv
```

Provide rectangular, headerless numeric CSV with one complete observation per row. Code categories consecutively from zero. For `tree`, arguments after the file are maximum K, number of leading continuous columns, absorption threshold and `bic` or `aic`. The remaining columns are categorical. The result includes zero-based assignments, criterion scores starting at K = 1 and merge costs starting at 2 → 1.

For mixtures, supply maximum K, starts and bootstrap replicates (zero skips BLRT). The CLI prints a comparison table followed by parameter arrays and row-major posteriors for the last K. Optional aligned auxiliary rows contain the distal response first, then predictors. The CLI adds an intercept and fits both regressions at the last K. Set `RAYON_NUM_THREADS` to bound concurrency.

## Library

Add `lca-core` as a path dependency pointing to [crates/lca-core](crates/lca-core). The library accepts flat row-major arrays.

```rust
use lca_core::{enumerate, Model, Options, Result, Sample};

fn compare(codes: Vec<usize>, levels: &[usize]) -> Result<Vec<Model>> {
    let data = Sample::categorical(codes, levels)?;
    enumerate(&data, 4, Options::default(), 500)
}
```

Use `Sample::gaussian(values, dimensions, Cov::VVV)` for profiles. `fit` estimates a single K. `initialized` takes a supplied responsibility matrix. LCA probabilities are indexed by pooled item level, then class. Gaussian means are class-major. Covariances are dense row-major blocks, stored once for shared structures.

## Estimation

- **TwoStep** stores counts, means, centered sums of squares and category counts in a BIRCH CF tree. For cluster C, the cost is `n(C) [½ Σ log(global variance + within variance) + Σ categorical entropy]`. The increase in cost drives insertion, farthest-pair splits and hierarchical merges. BIC and AIC penalize twice the total cost by `K (2d + Σ(levels − 1))` times log N or 2. Selection uses the [IBM change and merge-distance ratios](https://public.dhe.ibm.com/software/analytics/spss/support/Stats/Docs/Statistics/Algorithms/14.0/twostep_cluster.pdf).
- **Mixtures** maximize `Σᵢ log Σₕ πₕ fₕ(xᵢ)` by EM. LCA uses conditionally independent multinomials. EEI and VVI use shared and class-specific diagonal covariance. EEE and VVV use shared and class-specific full covariance. Gaussian densities use Cholesky solves. The default diagonal ridge is 1e-6. Each K above one gets 500 seeded starts by default. The highest finite likelihood wins. Check convergence before interpretation.
- **Comparison** uses `−2ℓ + p log N` for BIC and substitutes `(N+2)/24` for N in SABIC. Relative entropy is `1 − Σᵢ H(rᵢ)/(N log K)`, defined here as 1 for K = 1. Adjacent comparisons use `LR = 2(ℓₖ − ℓₖ₋₁)`. The [adjusted LMR](https://www.statmodel.com/download/rep111.pdf) divides LR by `1 + 1/(Δp log N)`. The tail estimate uses 20,000 draws from a signed weighted chi-square law derived from joint case scores and observed information. BLRT simulates from the smaller model, refits both models in parallel across replicates and returns `(exceedances + 1)/(B + 1)`.
- **Three-step regression** fixes the assignment matrix `D[a,h] = Σᵢ 1(modeᵢ=a) rᵢₕ / Σᵢ rᵢₕ`. BCH solves class-specific linear normal equations with signed weights `D⁻¹[h,modeᵢ]`. R3STEP maximizes `Σᵢ log (D softmax(Xᵢβ))[modeᵢ]` by BFGS, using the last class as baseline.

## Local verification and performance

Run `scripts/verify.sh` with Rust (including rustfmt and Clippy), Clang, Bash and uv. It rejects hosted workflows and tracked runner artifacts, builds and tests release code, checks numerical parity and regenerates [the timing record](benchmarks/results.json). Set `PYTHON` to an existing Python environment's interpreter with NumPy and SciPy to reuse it.

The benchmark expands the [R HairEyeColor counts](https://raw.githubusercontent.com/wch/r-source/trunk/src/library/datasets/data/HairEyeColor.R) to [592 observations](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/HairEyeColor.html). Each implementation starts from the same responsibilities and runs 30 two-class EM iterations. Each process discards one warmup and times nine fits in process. Input construction, process startup and checksum calculation are excluded. Rust groups repeated response patterns once during sample construction. C and NumPy work row by row, with a precomputed indicator matrix for NumPy's M-step.

Medians on Apple M5 Max from [benchmarks/results.json](benchmarks/results.json).

| Implementation | Median (µs) | Reference time / Rust time |
|---|---:|---:|
| Rust | 24.625 | 1.00× |
| Clang C `-O3` | 151.000 | 6.13× |
| Python / NumPy | 1,125.625 | 45.71× |

The exact integer checksums cover log likelihood and the sum of first-class posterior probabilities weighted by one-based row number, each scaled by 10⁷ and rounded. Raw values must also agree within 1e-8. SciPy independently checks Gaussian densities and inference. Speed ratios apply only to this repeated-pattern LCA workload. They do not measure Gaussian mixtures, bootstrap throughput or a language-only difference.

## Limits

- Complete, unweighted observations only. Standardize continuous predictors when appropriate. EM can settle at local maxima or near-singular components. Class indices can permute across fits.
- TwoStep is order-sensitive. The CLI uses fanout 32 and increases the threshold if the initial tree exceeds 1,024 leaves. Hierarchical storage is quadratic in the retained leaf count. Vendor preprocessing and outlier handling can produce different partitions.
- LMR uses numerical derivatives and Monte Carlo calibration. Boundary probabilities or unreliable information can yield `NA`. Mixture tests are nonregular. Inspect class sizes, convergence and the bootstrap alongside information criteria. An unresolved bootstrap fit returns an error after extending the winning start.
- BCH weights can be negative. The auxiliary routines return point estimates only and require a usable assignment matrix. No proprietary package equivalence has been established.
