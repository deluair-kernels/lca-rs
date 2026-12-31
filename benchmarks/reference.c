#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAU 6.283185307179586476925286766559

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

typedef struct {
    int n;
    int *lca;       /* n * 6, offset-encoded 0..11 */
    double *lpa4;   /* n * 4, standardized */
    double *lpa6;   /* n * 6, standardized */
    double *init2;  /* n * 2 */
    double *init4;  /* n * 4 */
} Sipp;

static void standardize(double *a, int n, int d) {
    for (int j = 0; j < d; j++) {
        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += a[i * d + j];
        mean /= n;
        double s2 = 0.0;
        for (int i = 0; i < n; i++) {
            double diff = a[i * d + j] - mean;
            s2 += diff * diff;
        }
        double sd = sqrt(s2 / (n - 1));
        for (int i = 0; i < n; i++) a[i * d + j] = (a[i * d + j] - mean) / sd;
    }
}

static Sipp load_sipp(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    char buf[4096];
    if (!fgets(buf, sizeof buf, fp)) exit(1);
    int cap = 10000, n = 0;
    int *lca = malloc((size_t)cap * 6 * sizeof(int));
    double *lpa4 = malloc((size_t)cap * 4 * sizeof(double));
    double *lpa6 = malloc((size_t)cap * 6 * sizeof(double));
    double *init2 = malloc((size_t)cap * 2 * sizeof(double));
    double *init4 = malloc((size_t)cap * 4 * sizeof(double));
    /* cols: nifa(0),net_tfa(1),tw(2),age(3),inc(4),fsize(5),educ(6),db(7),marr(8),twoearn(9),e401(10),p401(11),pira(12),hown(13) */
    while (fgets(buf, sizeof buf, fp)) {
        if (buf[0] == '\n' || buf[0] == '\r' || buf[0] == '\0') continue;
        double v[14];
        char *p = buf;
        for (int c = 0; c < 14; c++) {
            v[c] = strtod(p, &p);
            if (*p == ',') p++;
        }
        int cats[6] = {(int)v[7], (int)v[8], (int)v[9], (int)v[10], (int)v[12], (int)v[13]};
        int s_cat = 0;
        for (int j = 0; j < 6; j++) {
            lca[n * 6 + j] = 2 * j + cats[j];
            s_cat += cats[j];
        }
        lpa4[n * 4 + 0] = v[3]; /* age */
        lpa4[n * 4 + 1] = v[6]; /* educ */
        lpa4[n * 4 + 2] = v[5]; /* fsize */
        lpa4[n * 4 + 3] = v[4]; /* inc */

        lpa6[n * 6 + 0] = v[4];
        lpa6[n * 6 + 1] = v[1];
        lpa6[n * 6 + 2] = v[2];
        lpa6[n * 6 + 3] = v[3];
        lpa6[n * 6 + 4] = v[6];
        lpa6[n * 6 + 5] = v[5];

        double p1 = (1.0 + s_cat) / 8.0;
        init2[n * 2 + 0] = p1;
        init2[n * 2 + 1] = 1.0 - p1;

        for (int h = 0; h < 4; h++) init4[n * 4 + h] = 0.10;
        init4[n * 4 + ((s_cat + n) % 4)] += 0.60;
        n++;
    }
    fclose(fp);
    standardize(lpa4, n, 4);
    standardize(lpa6, n, 6);
    Sipp s = {n, lca, lpa4, lpa6, init2, init4};
    return s;
}

/* Row-wise LCA EM */
static int run_lca_rowwise(const int *codes, int n, int k, int max_iter, double tol,
                           const double *init, double *r, double *out_ll) {
    memcpy(r, init, (size_t)n * k * sizeof(double));
    double mass[8], w[8], inv_m[8], prob[12 * 8];
    double prev_ll = -INFINITY;
    int it_done = 0;
    for (int it = 1; it <= max_iter; it++) {
        memset(mass, 0, sizeof mass);
        memset(prob, 0, sizeof prob);
        for (int i = 0; i < n; i++) {
            const double *ri = &r[i * k];
            const int *xi = &codes[i * 6];
            for (int h = 0; h < k; h++) mass[h] += ri[h];
            for (int j = 0; j < 6; j++) {
                double *pj = &prob[xi[j] * k];
                for (int h = 0; h < k; h++) pj[h] += ri[h];
            }
        }
        for (int h = 0; h < k; h++) {
            w[h] = mass[h] / n;
            inv_m[h] = 1.0 / mass[h];
        }
        for (int j = 0; j < 12; j++)
            for (int h = 0; h < k; h++) prob[j * k + h] *= inv_m[h];

        double ll = 0.0;
        for (int i = 0; i < n; i++) {
            double *ri = &r[i * k];
            const int *xi = &codes[i * 6];
            double z = 0.0;
            for (int h = 0; h < k; h++) {
                double val = w[h] * prob[xi[0] * k + h] * prob[xi[1] * k + h] *
                             prob[xi[2] * k + h] * prob[xi[3] * k + h] *
                             prob[xi[4] * k + h] * prob[xi[5] * k + h];
                ri[h] = val;
                z += val;
            }
            ll += log(z);
            double inv_z = 1.0 / z;
            for (int h = 0; h < k; h++) ri[h] *= inv_z;
        }
        it_done = it;
        if (tol > 0.0 && fabs(ll - prev_ll) <= tol * (1.0 + fabs(ll))) {
            prev_ll = ll;
            break;
        }
        prev_ll = ll;
    }
    *out_ll = prev_ll;
    return it_done;
}

/* Symmetric pattern-grouped LCA EM (64 binary patterns) */
static int run_lca_grouped(const int *codes, const int *pat_idx, const int *pat_codes,
                           const double *pat_cnt, int n, int u, int k, int max_iter, double tol,
                           const double *init, double *r_out, double *out_ll) {
    double mass[8], w[8], inv_m[8], prob[12 * 8];
    double r_pat[64 * 8];
    double prev_ll = -INFINITY;
    int it_done = 0;

    for (int it = 1; it <= max_iter; it++) {
        memset(mass, 0, sizeof mass);
        memset(prob, 0, sizeof prob);
        if (it == 1) {
            for (int i = 0; i < n; i++) {
                const double *ri = &init[i * k];
                const int *xi = &codes[i * 6];
                for (int h = 0; h < k; h++) mass[h] += ri[h];
                for (int j = 0; j < 6; j++) {
                    double *pj = &prob[xi[j] * k];
                    for (int h = 0; h < k; h++) pj[h] += ri[h];
                }
            }
        } else {
            for (int p = 0; p < u; p++) {
                const double *ri = &r_pat[p * k];
                const int *xi = &pat_codes[p * 6];
                double cnt = pat_cnt[p];
                for (int h = 0; h < k; h++) mass[h] += cnt * ri[h];
                for (int j = 0; j < 6; j++) {
                    double *pj = &prob[xi[j] * k];
                    for (int h = 0; h < k; h++) pj[h] += cnt * ri[h];
                }
            }
        }
        for (int h = 0; h < k; h++) {
            w[h] = mass[h] / n;
            inv_m[h] = 1.0 / mass[h];
        }
        for (int j = 0; j < 12; j++)
            for (int h = 0; h < k; h++) prob[j * k + h] *= inv_m[h];

        double ll = 0.0;
        for (int p = 0; p < u; p++) {
            double *ri = &r_pat[p * k];
            const int *xi = &pat_codes[p * 6];
            double z = 0.0;
            for (int h = 0; h < k; h++) {
                double val = w[h] * prob[xi[0] * k + h] * prob[xi[1] * k + h] *
                             prob[xi[2] * k + h] * prob[xi[3] * k + h] *
                             prob[xi[4] * k + h] * prob[xi[5] * k + h];
                ri[h] = val;
                z += val;
            }
            ll += pat_cnt[p] * log(z);
            double inv_z = 1.0 / z;
            for (int h = 0; h < k; h++) ri[h] *= inv_z;
        }
        it_done = it;
        if (tol > 0.0 && fabs(ll - prev_ll) <= tol * (1.0 + fabs(ll))) {
            prev_ll = ll;
            break;
        }
        prev_ll = ll;
    }
    for (int i = 0; i < n; i++) {
        memcpy(&r_out[i * k], &r_pat[pat_idx[i] * k], (size_t)k * sizeof(double));
    }
    *out_ll = prev_ll;
    return it_done;
}

/* Symmetric EEI (shared diagonal covariance) Gaussian LPA EM */
static int run_lpa_eei(const double *x, int n, int d, int k, int max_iter, double tol, double ridge,
                       const double *init, double *r, double *out_ll) {
    memcpy(r, init, (size_t)n * k * sizeof(double));
    double mass[8], means[8 * 8], var[8], inv_var[8], constant[8];
    double half_d_ln_tau = 0.5 * d * log(TAU);
    double prev_ll = -INFINITY;
    int it_done = 0;

    for (int it = 1; it <= max_iter; it++) {
        memset(mass, 0, sizeof mass);
        memset(means, 0, sizeof means);
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            const double *ri = &r[i * k];
            for (int h = 0; h < k; h++) {
                double rh = ri[h];
                mass[h] += rh;
                double *mu = &means[h * d];
                for (int j = 0; j < d; j++) mu[j] += rh * xi[j];
            }
        }
        for (int h = 0; h < k; h++) {
            double inv = 1.0 / mass[h];
            for (int j = 0; j < d; j++) means[h * d + j] *= inv;
        }
        memset(var, 0, sizeof var);
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            const double *ri = &r[i * k];
            for (int h = 0; h < k; h++) {
                double rh = ri[h];
                const double *mu = &means[h * d];
                for (int j = 0; j < d; j++) {
                    double diff = xi[j] - mu[j];
                    var[j] += rh * diff * diff;
                }
            }
        }
        double logdet = 0.0;
        for (int j = 0; j < d; j++) {
            var[j] = var[j] / n + ridge;
            inv_var[j] = 1.0 / var[j];
            logdet += log(var[j]);
        }
        for (int h = 0; h < k; h++) {
            constant[h] = log(mass[h] / n) - half_d_ln_tau - 0.5 * logdet;
        }

        double ll = 0.0;
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            double *ri = &r[i * k];
            double mx = -INFINITY;
            for (int h = 0; h < k; h++) {
                const double *mu = &means[h * d];
                double q = 0.0;
                for (int j = 0; j < d; j++) {
                    double diff = xi[j] - mu[j];
                    q += diff * diff * inv_var[j];
                }
                double lv = constant[h] - 0.5 * q;
                ri[h] = lv;
                if (lv > mx) mx = lv;
            }
            double z = 0.0;
            for (int h = 0; h < k; h++) {
                ri[h] = exp(ri[h] - mx);
                z += ri[h];
            }
            ll += mx + log(z);
            double inv_z = 1.0 / z;
            for (int h = 0; h < k; h++) ri[h] *= inv_z;
        }
        it_done = it;
        if (tol > 0.0 && fabs(ll - prev_ll) <= tol * (1.0 + fabs(ll))) {
            prev_ll = ll;
            break;
        }
        prev_ll = ll;
    }
    *out_ll = prev_ll;
    return it_done;
}

/* Symmetric VVV (class-specific full covariance) Gaussian LPA EM with Cholesky + L^{-1} */
static int run_lpa_vvv(const double *x, int n, int d, int k, int max_iter, double tol, double ridge,
                       const double *init, double *r, double *out_ll) {
    memcpy(r, init, (size_t)n * k * sizeof(double));
    double mass[8], means[8 * 8], cov[8 * 64], chol[8 * 64], inv_c[8 * 64], constant[8];
    double half_d_ln_tau = 0.5 * d * log(TAU);
    double prev_ll = -INFINITY;
    int it_done = 0;

    for (int it = 1; it <= max_iter; it++) {
        memset(mass, 0, sizeof mass);
        memset(means, 0, sizeof means);
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            const double *ri = &r[i * k];
            for (int h = 0; h < k; h++) {
                double rh = ri[h];
                mass[h] += rh;
                double *mu = &means[h * d];
                for (int j = 0; j < d; j++) mu[j] += rh * xi[j];
            }
        }
        for (int h = 0; h < k; h++) {
            double inv = 1.0 / mass[h];
            for (int j = 0; j < d; j++) means[h * d + j] *= inv;
        }
        memset(cov, 0, (size_t)k * d * d * sizeof(double));
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            const double *ri = &r[i * k];
            double diff[8];
            for (int h = 0; h < k; h++) {
                double rh = ri[h];
                const double *mu = &means[h * d];
                double *ch = &cov[h * d * d];
                for (int j = 0; j < d; j++) diff[j] = xi[j] - mu[j];
                for (int a = 0; a < d; a++) {
                    double ra = rh * diff[a];
                    for (int b = 0; b <= a; b++) ch[a * d + b] += ra * diff[b];
                }
            }
        }
        for (int h = 0; h < k; h++) {
            double inv_m = 1.0 / mass[h];
            double *a = &cov[h * d * d];
            double *L = &chol[h * d * d];
            double *Li = &inv_c[h * d * d];
            memset(L, 0, (size_t)d * d * sizeof(double));
            memset(Li, 0, (size_t)d * d * sizeof(double));
            for (int i = 0; i < d; i++) {
                for (int j = 0; j <= i; j++) {
                    double v = a[i * d + j] * inv_m;
                    a[i * d + j] = v;
                    a[j * d + i] = v;
                }
                a[i * d + i] += ridge;
            }
            double logdet = 0.0;
            for (int i = 0; i < d; i++) {
                for (int j = 0; j <= i; j++) {
                    double v = a[i * d + j];
                    for (int t = 0; t < j; t++) v -= L[i * d + t] * L[j * d + t];
                    if (i == j) {
                        L[i * d + i] = sqrt(v);
                        logdet += log(L[i * d + i]);
                    } else {
                        L[i * d + j] = v / L[j * d + j];
                    }
                }
            }
            for (int i = 0; i < d; i++) {
                double diag = 1.0 / L[i * d + i];
                Li[i * d + i] = diag;
                for (int j = 0; j < i; j++) {
                    double s = 0.0;
                    for (int t = j; t < i; t++) s += L[i * d + t] * Li[t * d + j];
                    Li[i * d + j] = -s * diag;
                }
            }
            constant[h] = log(mass[h] / n) - half_d_ln_tau - logdet;
        }

        double ll = 0.0;
        for (int i = 0; i < n; i++) {
            const double *xi = &x[i * d];
            double *ri = &r[i * k];
            double diff[8];
            double mx = -INFINITY;
            for (int h = 0; h < k; h++) {
                const double *mu = &means[h * d];
                const double *Li = &inv_c[h * d * d];
                for (int j = 0; j < d; j++) diff[j] = xi[j] - mu[j];
                double q = 0.0;
                for (int a = 0; a < d; a++) {
                    double z = 0.0;
                    for (int b = 0; b <= a; b++) z += Li[a * d + b] * diff[b];
                    q += z * z;
                }
                double lv = constant[h] - 0.5 * q;
                ri[h] = lv;
                if (lv > mx) mx = lv;
            }
            double z = 0.0;
            for (int h = 0; h < k; h++) {
                ri[h] = exp(ri[h] - mx);
                z += ri[h];
            }
            ll += mx + log(z);
            double inv_z = 1.0 / z;
            for (int h = 0; h < k; h++) ri[h] *= inv_z;
        }
        it_done = it;
        if (tol > 0.0 && fabs(ll - prev_ll) <= tol * (1.0 + fabs(ll))) {
            prev_ll = ll;
            break;
        }
        prev_ll = ll;
    }
    *out_ll = prev_ll;
    return it_done;
}

static double moment(const double *r, int n, int k) {
    double m = 0.0;
    for (int i = 0; i < n; i++) m += (i + 1) * r[i * k];
    return m;
}

static int build_patterns(const int *codes, int n, int *pat_idx, int *pat_codes, double *pat_cnt) {
    int slot[64];
    for (int i = 0; i < 64; i++) slot[i] = -1;
    int u = 0;
    for (int i = 0; i < n; i++) {
        int mask = 0;
        for (int j = 0; j < 6; j++) mask |= ((codes[i * 6 + j] - 2 * j) << j);
        if (slot[mask] < 0) {
            slot[mask] = u;
            for (int j = 0; j < 6; j++) pat_codes[u * 6 + j] = codes[i * 6 + j];
            pat_cnt[u] = 0.0;
            u++;
        }
        pat_idx[i] = slot[mask];
        pat_cnt[slot[mask]] += 1.0;
    }
    return u;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "all";
    Sipp s = load_sipp("data/sipp1991_401k.csv");
    int n = s.n;
    double *r = malloc((size_t)n * 4 * sizeof(double));
    int *pat_idx = malloc((size_t)n * sizeof(int));
    int pat_codes[64 * 6];
    double pat_cnt[64];
    int u = build_patterns(s.lca, n, pat_idx, pat_codes, pat_cnt);

    if (strcmp(mode, "all") == 0 || strcmp(mode, "sipp_lca_fixed") == 0) {
        for (int run = 0; run <= 9; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lca_grouped(s.lca, pat_idx, pat_codes, pat_cnt, n, u, 2, 50, 0.0, s.init2, r, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("sipp_lca_fixed_grouped %.9f %.15f %.12f %d\n", dt, ll, moment(r, n, 2), it);
        }
        for (int run = 0; run <= 9; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lca_rowwise(s.lca, n, 2, 50, 0.0, s.init2, r, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("sipp_lca_fixed_rowwise %.9f %.15f %.12f %d\n", dt, ll, moment(r, n, 2), it);
        }
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "sipp_lca_mle") == 0) {
        for (int run = 0; run <= 9; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lca_grouped(s.lca, pat_idx, pat_codes, pat_cnt, n, u, 2, 5000, 1e-14, s.init2, r, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("sipp_lca_mle %.9f %.15f %.12f %d\n", dt, ll, moment(r, n, 2), it);
        }
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "sipp_lpa_eei_fixed") == 0) {
        for (int run = 0; run <= 9; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lpa_eei(s.lpa4, n, 4, 2, 50, 0.0, 1e-6, s.init2, r, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("sipp_lpa_eei_fixed %.9f %.15f %.12f %d\n", dt, ll, moment(r, n, 2), it);
        }
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "sipp_lpa_vvv_fixed") == 0) {
        for (int run = 0; run <= 9; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lpa_vvv(s.lpa4, n, 4, 2, 50, 0.0, 1e-6, s.init2, r, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("sipp_lpa_vvv_fixed %.9f %.15f %.12f %d\n", dt, ll, moment(r, n, 2), it);
        }
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "stress_200k") == 0) {
        int tn = 200000;
        int *lca200 = malloc((size_t)tn * 6 * sizeof(int));
        double *lpa200 = malloc((size_t)tn * 6 * sizeof(double));
        double *init4 = malloc((size_t)tn * 4 * sizeof(double));
        double *r200 = malloc((size_t)tn * 4 * sizeof(double));
        int *pidx200 = malloc((size_t)tn * sizeof(int));
        for (int i = 0; i < tn; i++) {
            int src = i % n;
            double rep = (double)(i / n);
            memcpy(&lca200[i * 6], &s.lca[src * 6], 6 * sizeof(int));
            for (int j = 0; j < 6; j++) {
                double jitter = (((i * 131 + j * 17) % 1009) / 1009.0 - 0.5) * 0.01 * (1.0 + 0.05 * rep);
                lpa200[i * 6 + j] = s.lpa6[src * 6 + j] + jitter;
            }
            memcpy(&init4[i * 4], &s.init4[src * 4], 4 * sizeof(double));
        }
        int u200 = build_patterns(lca200, tn, pidx200, pat_codes, pat_cnt);

        for (int run = 0; run <= 7; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lca_grouped(lca200, pidx200, pat_codes, pat_cnt, tn, u200, 4, 30, 0.0, init4, r200, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("stress_lca_200k %.9f %.15f %.12f %d\n", dt, ll, moment(r200, tn, 4), it);
        }
        for (int run = 0; run <= 7; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lpa_eei(lpa200, tn, 6, 4, 30, 0.0, 1e-6, init4, r200, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("stress_lpa_eei_200k %.9f %.15f %.12f %d\n", dt, ll, moment(r200, tn, 4), it);
        }
        for (int run = 0; run <= 7; run++) {
            double ll = 0.0, t0 = now_sec();
            int it = run_lpa_vvv(lpa200, tn, 6, 4, 30, 0.0, 1e-6, init4, r200, &ll);
            double dt = now_sec() - t0;
            if (run > 0) printf("stress_lpa_vvv_200k %.9f %.15f %.12f %d\n", dt, ll, moment(r200, tn, 4), it);
        }
        free(lca200); free(lpa200); free(init4); free(r200); free(pidx200);
    }

    free(r); free(pat_idx);
    free(s.lca); free(s.lpa4); free(s.lpa6); free(s.init2); free(s.init4);
    return 0;
}
