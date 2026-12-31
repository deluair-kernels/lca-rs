* Actual StataNow 19.5 SE same-host benchmark for real SIPP 1991 LCA, LPA (EEI), and NLSW88 FIML LCA.
* Measures compute-only time via Stata's built-in `timer on/off` across 1 warmup + 7 timed runs.
version 19.5
set more off
display "STATA_VERSION " c(stata_version)

* --- 1. SIPP 1991 LCA (N=9,915, 6 binary items, K=2) & LPA EEI (4 std continuous, K=2) ---
import delimited using "data/sipp1991_401k.csv", clear
gen double p1 = (1 + db + marr + twoearn + e401 + pira + hown) / 8
gen double p2 = 1 - p1

foreach v in age educ fsize inc {
    quietly summarize `v'
    gen double z_`v' = (`v' - r(mean)) / r(sd)
}

forvalues run = 0/7 {
    timer clear 1
    timer on 1
    quietly gsem (db marr twoearn e401 pira hown <- ), logit lclass(C 2) startvalues(classpr p1 p2) iterate(200)
    timer off 1
    quietly timer list 1
    if `run' > 0 {
        display "STATABENCH sipp_lca_mle " %12.6f r(t1) " " %20.12f e(ll) " " e(N) " " e(k) " " e(converged)
    }
}

forvalues run = 0/7 {
    timer clear 2
    timer on 2
    quietly gsem (z_age z_educ z_fsize z_inc <- ), lclass(C 2) startvalues(classpr p1 p2) iterate(200)
    timer off 2
    quietly timer list 2
    if `run' > 0 {
        display "STATABENCH sipp_lpa_eei_mle " %12.6f r(t2) " " %20.12f e(ll) " " e(N) " " e(k) " " e(converged)
    }
}

* --- 2. Real NLSW88 FIML LCA (N=2,246, 368 missing union values, K=2) ---
import delimited using "data/nlsw88.csv", clear
gen byte b_married = (married == "Married") if !missing(married)
gen byte b_collgrad = (collgrad == "College grad") if !missing(collgrad)
gen byte b_south = (south == "South") if !missing(south)
gen byte b_smsa = (smsa == "SMSA") if !missing(smsa)
gen byte b_union = (union == "Union") if !missing(union)
gen double p1 = (1 + b_married + b_collgrad + b_south + b_smsa) / 6
gen double p2 = 1 - p1

forvalues run = 0/7 {
    timer clear 3
    timer on 3
    quietly gsem (b_married b_collgrad b_south b_smsa b_union <- ), logit lclass(C 2) startvalues(classpr p1 p2) iterate(200)
    timer off 3
    quietly timer list 3
    if `run' > 0 {
        display "STATABENCH nlsw88_fiml_mle " %12.6f r(t3) " " %20.12f e(ll) " " e(N) " " e(k) " " e(converged)
    }
}
