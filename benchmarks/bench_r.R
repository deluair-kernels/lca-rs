#!/usr/bin/env Rscript
# Same-host R 4.6.2 benchmark for real SIPP 1991 LCA/LPA and 200k stress workloads.

df <- read.csv("data/sipp1991_401k.csv")
n <- nrow(df)
cat_cols <- c("db", "marr", "twoearn", "e401", "pira", "hown")
X_cat <- as.matrix(df[, cat_cols])
items <- sweep(X_cat, 2, c(0L, 2L, 4L, 6L, 8L, 10L), `+`) + 1L

# Build indicator matrix (N x 12) for vectorized M-step
D_ind <- matrix(0.0, nrow = n, ncol = 12L)
for (j in 1:6) D_ind[cbind(seq_len(n), items[, j])] <- 1.0

p1 <- (1.0 + rowSums(X_cat)) / 8.0
init2 <- cbind(p1, 1.0 - p1)

lpa4 <- scale(as.matrix(df[, c("age", "educ", "fsize", "inc")]))
lpa6 <- scale(as.matrix(df[, c("inc", "net_tfa", "tw", "age", "educ", "fsize")]))

run_lca <- function(items_mat, design_mat, init_r, max_iter, tol) {
  r <- init_r
  nn <- nrow(r)
  k <- ncol(r)
  prev_ll <- -Inf
  it_done <- 0L
  for (it in seq_len(max_iter)) {
    mass <- colSums(r)
    w <- mass / nn
    prob <- sweep(crossprod(design_mat, r), 2, mass, `/`)
    joint <- matrix(rep(w, each = nn), nrow = nn, ncol = k)
    for (j in 1:6) joint <- joint * prob[items_mat[, j], , drop = FALSE]
    z <- rowSums(joint)
    ll <- sum(log(z))
    r <- joint / z
    it_done <- it
    if (tol > 0 && abs(ll - prev_ll) <= tol * (1.0 + abs(ll))) {
      prev_ll <- ll
      break
    }
    prev_ll <- ll
  }
  list(ll = prev_ll, r = r, iters = it_done)
}

run_lpa_eei <- function(X, init_r, max_iter, tol, ridge) {
  r <- init_r
  nn <- nrow(X)
  d <- ncol(X)
  k <- ncol(r)
  half_d_tau <- 0.5 * d * log(2 * pi)
  prev_ll <- -Inf
  it_done <- 0L
  for (it in seq_len(max_iter)) {
    mass <- colSums(r)
    w <- mass / nn
    mu <- sweep(crossprod(r, X), 1, mass, `/`)
    var_acc <- numeric(d)
    for (h in seq_len(k)) {
      diff <- sweep(X, 2, mu[h, ], `-`)
      var_acc <- var_acc + colSums((diff * diff) * r[, h])
    }
    v <- var_acc / nn + ridge
    inv_v <- 1.0 / v
    logdet <- sum(log(v))
    lmat <- matrix(0.0, nrow = nn, ncol = k)
    for (h in seq_len(k)) {
      diff <- sweep(X, 2, mu[h, ], `-`)
      q <- as.vector((diff * diff) %*% inv_v)
      lmat[, h] <- log(w[h]) - half_d_tau - 0.5 * logdet - 0.5 * q
    }
    mx <- do.call(pmax, as.data.frame(lmat))
    ex <- exp(lmat - mx)
    z <- rowSums(ex)
    ll <- sum(mx + log(z))
    r <- ex / z
    it_done <- it
    if (tol > 0 && abs(ll - prev_ll) <= tol * (1.0 + abs(ll))) {
      prev_ll <- ll
      break
    }
    prev_ll <- ll
  }
  list(ll = prev_ll, r = r, iters = it_done)
}

run_lpa_vvv <- function(X, init_r, max_iter, tol, ridge) {
  r <- init_r
  nn <- nrow(X)
  d <- ncol(X)
  k <- ncol(r)
  half_d_tau <- 0.5 * d * log(2 * pi)
  prev_ll <- -Inf
  it_done <- 0L
  for (it in seq_len(max_iter)) {
    mass <- colSums(r)
    w <- mass / nn
    mu <- sweep(crossprod(r, X), 1, mass, `/`)
    lmat <- matrix(0.0, nrow = nn, ncol = k)
    for (h in seq_len(k)) {
      diff <- sweep(X, 2, mu[h, ], `-`)
      cov_h <- crossprod(diff * sqrt(r[, h])) / mass[h] + diag(ridge, d)
      R_chol <- chol(cov_h)
      logdet <- sum(log(diag(R_chol)))
      sol <- backsolve(R_chol, t(diff), transpose = TRUE)
      q <- colSums(sol * sol)
      lmat[, h] <- log(w[h]) - half_d_tau - logdet - 0.5 * q
    }
    mx <- do.call(pmax, as.data.frame(lmat))
    ex <- exp(lmat - mx)
    z <- rowSums(ex)
    ll <- sum(mx + log(z))
    r <- ex / z
    it_done <- it
    if (tol > 0 && abs(ll - prev_ll) <= tol * (1.0 + abs(ll))) {
      prev_ll <- ll
      break
    }
    prev_ll <- ll
  }
  list(ll = prev_ll, r = r, iters = it_done)
}

bench <- function(name, fn, runs) {
  for (run in 0:runs) {
    t0 <- proc.time()[["elapsed"]]
    res <- fn()
    dt <- proc.time()[["elapsed"]] - t0
    if (run > 0) {
      mom <- sum(seq_len(nrow(res$r)) * res$r[, 1])
      cat(sprintf("%s %.9f %.15f %.12f %d\n", name, dt, res$ll, mom, res$iters))
    }
  }
}

bench("sipp_lca_fixed", function() run_lca(items, D_ind, init2, 50L, 0.0), 9L)
bench("sipp_lca_mle", function() run_lca(items, D_ind, init2, 5000L, 1e-14), 9L)
bench("sipp_lpa_eei_fixed", function() run_lpa_eei(lpa4, init2, 50L, 0.0, 1e-6), 9L)
bench("sipp_lpa_vvv_fixed", function() run_lpa_vvv(lpa4, init2, 50L, 0.0, 1e-6), 9L)

# 200,000-row empirical stress workload
tn <- 200000L
idx_src <- ((0:(tn - 1L)) %% n) + 1L
rep_num <- (0:(tn - 1L)) %/% n
items200 <- items[idx_src, ]
D200 <- matrix(0.0, nrow = tn, ncol = 12L)
for (j in 1:6) D200[cbind(seq_len(tn), items200[, j])] <- 1.0

s_cat_src <- rowSums(X_cat)
init4_base <- matrix(0.10, nrow = n, ncol = 4L)
for (i in seq_len(n)) init4_base[i, ((s_cat_src[i] + i - 1L) %% 4L) + 1L] <- 0.70
init4_200 <- init4_base[idx_src, ]

lpa200 <- lpa6[idx_src, ]
ii <- 0:(tn - 1L)
for (j in 0:5) {
  jitter <- (((ii * 131L + j * 17L) %% 1009L) / 1009.0 - 0.5) * 0.01 * (1.0 + 0.05 * rep_num)
  lpa200[, j + 1L] <- lpa200[, j + 1L] + jitter
}

bench("stress_lca_200k", function() run_lca(items200, D200, init4_200, 30L, 0.0), 7L)
bench("stress_lpa_eei_200k", function() run_lpa_eei(lpa200, init4_200, 30L, 0.0, 1e-6), 7L)
bench("stress_lpa_vvv_200k", function() run_lpa_vvv(lpa200, init4_200, 30L, 0.0, 1e-6), 7L)
