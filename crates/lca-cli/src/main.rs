use lca_core::*;
use std::collections::{BTreeSet, HashMap};
use std::{env, fs, process::ExitCode};

type Error = Box<dyn std::error::Error>;

/// Simple RFC-4180 CSV row parser supporting quoted fields and escaped quotes.
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.is_empty() {
            in_quotes = true;
        } else if c == ',' {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

fn is_missing_token(s: &str) -> bool {
    let t = s.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("na")
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("null")
        || t == "."
}

struct Table {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn load(path: &str) -> std::result::Result<Self, Error> {
        let raw = fs::read_to_string(path)?;
        let trimmed = raw.trim_start();
        if trimmed.starts_with('[') {
            return Self::parse_json_records(trimmed);
        }
        let mut lines = raw
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.trim().is_empty());
        let first = lines.next().ok_or("empty input file")?;
        let first_cells = parse_csv_line(first);
        let d = first_cells.len();
        if d == 0 {
            return Err("empty header".into());
        }
        // Heuristic: treat first row as header if any cell is non-missing and non-numeric
        let has_header = first_cells
            .iter()
            .any(|c| !is_missing_token(c) && c.parse::<f64>().is_err());
        let (headers, mut rows) = if has_header {
            (first_cells, Vec::new())
        } else {
            let hdrs = (0..d).map(|i| format!("c{i}")).collect();
            (hdrs, vec![first_cells])
        };
        for line in lines {
            let cells = parse_csv_line(line);
            if cells.len() != d {
                return Err("ragged CSV row".into());
            }
            rows.push(cells);
        }
        if rows.is_empty() {
            return Err("no data rows".into());
        }
        Ok(Self { headers, rows })
    }

    /// Minimal zero-dependency parser for JSON array of flat objects `[{"a": 1, "b": "x"}, ...]`.
    fn parse_json_records(s: &str) -> std::result::Result<Self, Error> {
        let bytes = s.as_bytes();
        let mut i = 0;
        let skip_ws = |i: &mut usize| {
            while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
                *i += 1;
            }
        };
        let parse_str = |i: &mut usize| -> std::result::Result<String, Error> {
            if *i >= bytes.len() || bytes[*i] != b'"' {
                return Err("expected JSON string".into());
            }
            *i += 1;
            let mut out = String::new();
            while *i < bytes.len() {
                let b = bytes[*i];
                *i += 1;
                if b == b'"' {
                    return Ok(out);
                }
                if b == b'\\' && *i < bytes.len() {
                    let esc = bytes[*i];
                    *i += 1;
                    match esc {
                        b'"' | b'\\' | b'/' => out.push(esc as char),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        _ => out.push(esc as char),
                    }
                } else {
                    out.push(b as char);
                }
            }
            Err("unterminated JSON string".into())
        };

        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b'[' {
            return Err("JSON input must be an array of objects".into());
        }
        i += 1;
        let mut records: Vec<HashMap<String, String>> = Vec::new();
        let mut key_order: Vec<String> = Vec::new();
        let mut seen_keys: HashMap<String, usize> = HashMap::new();

        loop {
            skip_ws(&mut i);
            if i < bytes.len() && bytes[i] == b']' {
                break;
            }
            if i >= bytes.len() || bytes[i] != b'{' {
                return Err("expected JSON object".into());
            }
            i += 1;
            let mut rec = HashMap::new();
            loop {
                skip_ws(&mut i);
                if i < bytes.len() && bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let key = parse_str(&mut i)?;
                if !seen_keys.contains_key(&key) {
                    seen_keys.insert(key.clone(), key_order.len());
                    key_order.push(key.clone());
                }
                skip_ws(&mut i);
                if i >= bytes.len() || bytes[i] != b':' {
                    return Err("expected ':' in JSON object".into());
                }
                i += 1;
                skip_ws(&mut i);
                let val = if i < bytes.len() && bytes[i] == b'"' {
                    parse_str(&mut i)?
                } else {
                    let start = i;
                    while i < bytes.len()
                        && !matches!(bytes[i], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
                    {
                        i += 1;
                    }
                    s[start..i].to_string()
                };
                rec.insert(key, val);
                skip_ws(&mut i);
                if i < bytes.len() && bytes[i] == b',' {
                    i += 1;
                } else if i < bytes.len() && bytes[i] == b'}' {
                    i += 1;
                    break;
                } else {
                    return Err("malformed JSON object".into());
                }
            }
            records.push(rec);
            skip_ws(&mut i);
            if i < bytes.len() && bytes[i] == b',' {
                i += 1;
            } else if i < bytes.len() && bytes[i] == b']' {
                break;
            } else {
                return Err("malformed JSON array".into());
            }
        }
        if records.is_empty() || key_order.is_empty() {
            return Err("empty JSON dataset".into());
        }
        let rows = records
            .into_iter()
            .map(|rec| {
                key_order
                    .iter()
                    .map(|k| rec.get(k).cloned().unwrap_or_else(|| "null".to_string()))
                    .collect()
            })
            .collect();
        Ok(Self {
            headers: key_order,
            rows,
        })
    }

    fn col_index(&self, name_or_idx: &str) -> std::result::Result<usize, Error> {
        if let Some(pos) = self.headers.iter().position(|h| h == name_or_idx) {
            return Ok(pos);
        }
        if let Ok(idx) = name_or_idx.parse::<usize>()
            && idx < self.headers.len()
        {
            return Ok(idx);
        }
        Err(format!("column '{name_or_idx}' not found").into())
    }
}

fn encode_categorical_column(
    rows: &[Vec<String>],
    row_indices: &[usize],
    col: usize,
) -> std::result::Result<(Vec<Option<usize>>, Vec<String>), Error> {
    let mut vals = BTreeSet::new();
    for &ri in row_indices {
        let cell = &rows[ri][col];
        if !is_missing_token(cell) {
            vals.insert(cell.clone());
        }
    }
    if vals.len() < 2 {
        return Err("categorical column needs at least 2 distinct non-missing levels".into());
    }
    // Sort numerically if every token parses as f64, else lexicographically
    let mut labels: Vec<String> = vals.into_iter().collect();
    if labels.iter().all(|s| s.parse::<f64>().is_ok()) {
        labels.sort_by(|a, b| {
            a.parse::<f64>()
                .unwrap()
                .total_cmp(&b.parse::<f64>().unwrap())
        });
    }
    let map: HashMap<&str, usize> = labels
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let encoded = row_indices
        .iter()
        .map(|&ri| {
            let cell = &rows[ri][col];
            if is_missing_token(cell) {
                None
            } else {
                Some(map[cell.as_str()])
            }
        })
        .collect();
    Ok((encoded, labels))
}

fn json_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn json_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_string(), json_num)
}

fn json_vec(xs: &[f64]) -> String {
    let parts: Vec<String> = xs.iter().map(|&v| json_num(v)).collect();
    format!("[{}]", parts.join(","))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn flag_val<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].as_str())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn run_fit_cmd(args: &[String]) -> std::result::Result<(), Error> {
    let mode = flag_val(args, "--mode").ok_or("missing --mode lca|EEI|VVI|EEE|VVV")?;
    let input = flag_val(args, "--input").ok_or("missing --input FILE")?;
    let kmax: usize = flag_val(args, "--kmax").unwrap_or("3").parse()?;
    let starts: usize = flag_val(args, "--starts").unwrap_or("500").parse()?;
    let boot: usize = flag_val(args, "--boot").unwrap_or("0").parse()?;
    let seed: u64 = flag_val(args, "--seed").unwrap_or("42").parse()?;
    let missing_mode = flag_val(args, "--missing").unwrap_or("fiml");
    let standardize = has_flag(args, "--standardize");
    let emit_json = has_flag(args, "--json");
    let se_type = SeType::parse(flag_val(args, "--se").unwrap_or("hc1"))?;

    let tbl = Table::load(input)?;
    let col_indices: Vec<usize> = match flag_val(args, "--cols") {
        Some(spec) => spec
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|c| tbl.col_index(c.trim()))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        None => (0..tbl.headers.len()).collect(),
    };
    let weight_col = match flag_val(args, "--weight") {
        Some(c) => Some(tbl.col_index(c)?),
        None => None,
    };
    let distal_col = match flag_val(args, "--distal") {
        Some(c) => Some(tbl.col_index(c)?),
        None => None,
    };
    let cov_cols: Vec<usize> = match flag_val(args, "--cov") {
        Some(spec) => spec
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|c| tbl.col_index(c.trim()))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let cluster_col = match flag_val(args, "--cluster") {
        Some(c) => Some(tbl.col_index(c)?),
        None => None,
    };

    // Determine retained rows
    let mut kept_rows = Vec::with_capacity(tbl.rows.len());
    for (ri, row) in tbl.rows.iter().enumerate() {
        if let Some(wc) = weight_col
            && is_missing_token(&row[wc])
        {
            continue;
        }
        let obs_cnt = col_indices
            .iter()
            .filter(|&&c| !is_missing_token(&row[c]))
            .count();
        if missing_mode == "listwise" {
            if obs_cnt == col_indices.len() {
                kept_rows.push(ri);
            }
        } else if obs_cnt > 0 {
            kept_rows.push(ri);
        }
    }
    let dropped = tbl.rows.len() - kept_rows.len();
    if kept_rows.is_empty() {
        return Err("no usable rows after missing-value filtering".into());
    }

    let d = col_indices.len();
    let mut codebooks: Vec<(String, Vec<String>)> = Vec::new();
    let mut sample = if mode == "lca" {
        let mut per_col = Vec::with_capacity(d);
        let mut levels = Vec::with_capacity(d);
        for &c in &col_indices {
            let (enc, labels) = encode_categorical_column(&tbl.rows, &kept_rows, c)?;
            levels.push(labels.len());
            codebooks.push((tbl.headers[c].clone(), labels));
            per_col.push(enc);
        }
        let mut flat = Vec::with_capacity(kept_rows.len() * d);
        for i in 0..kept_rows.len() {
            for col in &per_col {
                flat.push(col[i]);
            }
        }
        Sample::categorical_with_missing(flat, &levels)?
    } else {
        let cov = match mode {
            "EEI" => Cov::EEI,
            "VVI" => Cov::VVI,
            "EEE" => Cov::EEE,
            "VVV" => Cov::VVV,
            _ => return Err("unknown mode (use lca|EEI|VVI|EEE|VVV)".into()),
        };
        let mut values = Vec::with_capacity(kept_rows.len() * d);
        for &ri in &kept_rows {
            for &c in &col_indices {
                let cell = &tbl.rows[ri][c];
                if is_missing_token(cell) {
                    values.push(f64::NAN);
                } else {
                    values.push(cell.parse::<f64>()?);
                }
            }
        }
        if standardize {
            standardize_matrix(&mut values, d)?;
        }
        Sample::gaussian_with_missing(values, d, cov)?
    };

    if let Some(wc) = weight_col {
        let ws: Vec<f64> = kept_rows
            .iter()
            .map(|&ri| tbl.rows[ri][wc].parse::<f64>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        sample = sample.with_weights(ws)?;
    }

    let opts = Options {
        starts,
        seed,
        ..Options::default()
    };
    let models = enumerate(&sample, kmax, opts, boot)?;
    let last_fit = &models.last().unwrap().fit;

    // Optional 3-step BCH and R3STEP auxiliary regressions on last K
    let mut bch_res: Option<BchResult> = None;
    let mut r3_res: Option<R3StepResult> = None;
    if distal_col.is_some() || !cov_cols.is_empty() {
        let k = last_fit.weights.len();
        let mut aux_indices = Vec::new();
        for (fit_idx, &ri) in kept_rows.iter().enumerate() {
            let row = &tbl.rows[ri];
            let distal_ok = distal_col.is_none_or(|c| !is_missing_token(&row[c]));
            let cov_ok = cov_cols.iter().all(|&c| !is_missing_token(&row[c]));
            let cl_ok = cluster_col.is_none_or(|c| !is_missing_token(&row[c]));
            if distal_ok && cov_ok && cl_ok {
                aux_indices.push((fit_idx, ri));
            }
        }
        let mut sub_fit = last_fit.clone();
        if aux_indices.len() != kept_rows.len() {
            let mut post = Vec::with_capacity(aux_indices.len() * k);
            for &(fi, _) in &aux_indices {
                post.extend_from_slice(&last_fit.posterior[fi * k..(fi + 1) * k]);
            }
            sub_fit.posterior = post;
        }
        let p = 1 + cov_cols.len();
        let mut design = Vec::with_capacity(aux_indices.len() * p);
        for &(_, ri) in &aux_indices {
            design.push(1.0);
            for &c in &cov_cols {
                design.push(tbl.rows[ri][c].parse::<f64>()?);
            }
        }
        let clusters: Option<Vec<usize>> = if let Some(cc) = cluster_col {
            let mut cmap: HashMap<String, usize> = HashMap::new();
            let mut out = Vec::with_capacity(aux_indices.len());
            for &(_, ri) in &aux_indices {
                let key = tbl.rows[ri][cc].clone();
                let next_id = cmap.len();
                let id = *cmap.entry(key).or_insert(next_id);
                out.push(id);
            }
            Some(out)
        } else {
            None
        };
        if let Some(dc) = distal_col {
            let y: Vec<f64> = aux_indices
                .iter()
                .map(|&(_, ri)| tbl.rows[ri][dc].parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            bch_res = Some(bch_infer(
                &sub_fit,
                &design,
                p,
                &y,
                se_type,
                clusters.as_deref(),
            )?);
        }
        if !cov_cols.is_empty() {
            r3_res = Some(r3step_infer(
                &sub_fit,
                &design,
                p,
                se_type,
                clusters.as_deref(),
            )?);
        }
    }

    if emit_json {
        let mut model_json = Vec::new();
        for m in &models {
            let f = &m.fit;
            let comp = match &m.comparison {
                Some(c) => format!(
                    "{{\"lr\":{},\"adjusted_lr\":{},\"vlmr_p\":{},\"lmr_p\":{},\"blrt_p\":{}}}",
                    json_num(c.lr),
                    json_num(c.adjusted_lr),
                    json_opt(c.vlmr_p),
                    json_opt(c.lmr_p),
                    json_opt(c.blrt_p),
                ),
                None => "null".to_string(),
            };
            model_json.push(format!(
                "{{\"k\":{},\"loglik\":{},\"parameters\":{},\"aic\":{},\"aic3\":{},\"caic\":{},\"bic\":{},\"sabic\":{},\"icl\":{},\"entropy\":{},\"min_class_prop\":{},\"avepp_diag\":{},\"iterations\":{},\"converged\":{},\"weights\":{},\"probabilities\":{},\"means\":{},\"covariance\":{},\"comparison\":{}}}",
                f.weights.len(),
                json_num(f.loglik),
                f.parameters,
                json_num(f.aic),
                json_num(f.aic3),
                json_num(f.caic),
                json_num(f.bic),
                json_num(f.sabic),
                json_num(f.icl),
                json_num(f.entropy),
                json_num(f.min_class_prop),
                json_vec(&f.avepp_diagonal()),
                f.iterations,
                f.converged,
                json_vec(&f.weights),
                json_vec(&f.probabilities),
                json_vec(&f.means),
                json_vec(&f.covariance),
                comp
            ));
        }
        let bch_json = match bch_res {
            Some(ref b) => {
                let pairs: Vec<String> = b
                    .pairwise_wald
                    .iter()
                    .map(|&(a, c, w, p)| {
                        format!(
                            "{{\"a\":{a},\"b\":{c},\"wald\":{},\"p\":{}}}",
                            json_num(w),
                            json_num(p)
                        )
                    })
                    .collect();
                format!(
                    "{{\"coefficients\":{},\"se\":{},\"z_stats\":{},\"p_values\":{},\"overall_wald\":{},\"overall_df\":{},\"overall_p\":{},\"pairwise_wald\":[{}],\"rank_deficient\":{},\"effective_rank\":{}}}",
                    json_vec(&b.coefficients),
                    json_vec(&b.se),
                    json_vec(&b.z_stats),
                    json_vec(&b.p_values),
                    json_num(b.overall_wald),
                    b.overall_df,
                    json_num(b.overall_p),
                    pairs.join(","),
                    b.rank_deficient,
                    b.effective_rank
                )
            }
            None => "null".to_string(),
        };
        let r3_json = match r3_res {
            Some(ref r) => format!(
                "{{\"coefficients\":{},\"se\":{},\"z_stats\":{},\"p_values\":{},\"odds_ratios\":{},\"loglik\":{},\"iterations\":{},\"rank_deficient\":{},\"effective_rank\":{}}}",
                json_vec(&r.coefficients),
                json_vec(&r.se),
                json_vec(&r.z_stats),
                json_vec(&r.p_values),
                json_vec(&r.odds_ratios),
                json_num(r.loglik),
                r.iterations,
                r.rank_deficient,
                r.effective_rank
            ),
            None => "null".to_string(),
        };
        println!(
            "{{\"mode\":{},\"n\":{},\"n_effective\":{},\"dropped\":{},\"has_missing\":{},\"models\":[{}],\"bch\":{},\"r3step\":{}}}",
            json_escape(mode),
            sample.n(),
            json_num(sample.n_effective()),
            dropped,
            sample.has_missing(),
            model_json.join(","),
            bch_json,
            r3_json
        );
    } else {
        println!(
            "# mode={mode} N={} N_eff={:.1} dropped={dropped} missing={}",
            sample.n(),
            sample.n_effective(),
            sample.has_missing()
        );
        if !codebooks.is_empty() {
            for (name, labels) in &codebooks {
                println!("# codebook {name}: {}", labels.join(", "));
            }
        }
        println!(
            "K,LL,params,AIC,BIC,SABIC,ICL,entropy,min_prop,converged,LR,adjusted_LR,VLMR_p,LMR_p,BLRT_p"
        );
        for m in &models {
            let f = &m.fit;
            print!(
                "{},{:.6},{},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{}",
                f.weights.len(),
                f.loglik,
                f.parameters,
                f.aic,
                f.bic,
                f.sabic,
                f.icl,
                f.entropy,
                f.min_class_prop,
                f.converged
            );
            let disp = |v: Option<f64>| v.map_or("NA".to_string(), |p| format!("{p:.5}"));
            if let Some(c) = &m.comparison {
                println!(
                    ",{:.4},{:.4},{},{},{}",
                    c.lr,
                    c.adjusted_lr,
                    disp(c.vlmr_p),
                    disp(c.lmr_p),
                    disp(c.blrt_p)
                );
            } else {
                println!(",NA,NA,NA,NA,NA");
            }
        }
        if let Some(b) = bch_res {
            println!(
                "BCH ({:?}) overall_wald={:.4} df={} p={:.6} coef={:?} se={:?}",
                b.se_type, b.overall_wald, b.overall_df, b.overall_p, b.coefficients, b.se
            );
        }
        if let Some(r) = r3_res {
            println!(
                "R3STEP ({:?}) ll={:.4} coef={:?} se={:?} OR={:?}",
                r.se_type, r.loglik, r.coefficients, r.se, r.odds_ratios
            );
        }
    }
    Ok(())
}

fn run_twostep_cmd(args: &[String]) -> std::result::Result<(), Error> {
    let input = flag_val(args, "--input").ok_or("missing --input FILE")?;
    let kmax: usize = flag_val(args, "--kmax").unwrap_or("8").parse()?;
    let fixed_k: Option<usize> = match flag_val(args, "--fixed-k") {
        Some(v) => Some(v.parse()?),
        None => None,
    };
    let threshold: f64 = flag_val(args, "--threshold").unwrap_or("0.2").parse()?;
    let criterion = match flag_val(args, "--criterion").unwrap_or("bic") {
        "bic" => Criterion::Bic,
        "aic" => Criterion::Aic,
        _ => return Err("criterion must be bic or aic".into()),
    };
    let standardize = !has_flag(args, "--no-standardize");
    let emit_json = has_flag(args, "--json");

    let tbl = Table::load(input)?;
    let cont_cols: Vec<usize> = match flag_val(args, "--cont") {
        Some(spec) => spec
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|c| tbl.col_index(c.trim()))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let cat_cols: Vec<usize> = match flag_val(args, "--cat") {
        Some(spec) => spec
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|c| tbl.col_index(c.trim()))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    if cont_cols.is_empty() && cat_cols.is_empty() {
        return Err("provide at least one --cont or --cat column".into());
    }
    let weight_col = match flag_val(args, "--weight") {
        Some(c) => Some(tbl.col_index(c)?),
        None => None,
    };

    let mut kept = Vec::new();
    for (ri, row) in tbl.rows.iter().enumerate() {
        let ok = cont_cols.iter().all(|&c| !is_missing_token(&row[c]))
            && cat_cols.iter().all(|&c| !is_missing_token(&row[c]))
            && weight_col.is_none_or(|c| !is_missing_token(&row[c]));
        if ok {
            kept.push(ri);
        }
    }
    let mut values = Vec::with_capacity(kept.len() * cont_cols.len());
    for &ri in &kept {
        for &c in &cont_cols {
            values.push(tbl.rows[ri][c].parse::<f64>()?);
        }
    }
    let mut cat_encoded = Vec::with_capacity(cat_cols.len());
    let mut levels = Vec::with_capacity(cat_cols.len());
    for &c in &cat_cols {
        let (enc, labels) = encode_categorical_column(&tbl.rows, &kept, c)?;
        levels.push(labels.len());
        cat_encoded.push(enc);
    }
    let mut codes = Vec::with_capacity(kept.len() * cat_cols.len());
    for i in 0..kept.len() {
        for col in &cat_encoded {
            codes.push(col[i].unwrap());
        }
    }
    let ws: Option<Vec<f64>> = match weight_col {
        Some(wc) => Some(
            kept.iter()
                .map(|&ri| tbl.rows[ri][wc].parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        None => None,
    };

    let res = two_step_detailed(
        &values,
        cont_cols.len(),
        &codes,
        &levels,
        ws.as_deref(),
        TreeConfig {
            options: TreeOptions {
                threshold,
                fan: 32,
                max: kmax,
                criterion,
                leaf_limit: 1024,
            },
            standardize,
            fixed_k,
            outlier_fraction: 0.0,
        },
    )?;

    if emit_json {
        let feature_names: Vec<String> = cont_cols
            .iter()
            .chain(&cat_cols)
            .map(|&c| json_escape(&tbl.headers[c]))
            .collect();
        let summaries_json: Vec<String> = res
            .summaries
            .iter()
            .map(|s| {
                format!(
                    "{{\"cluster\":{},\"size\":{},\"share\":{},\"continuous_means\":{},\"continuous_stds\":{},\"categorical_props\":{}}}",
                    s.cluster,
                    json_num(s.size),
                    json_num(s.share),
                    json_vec(&s.continuous_means),
                    json_vec(&s.continuous_stds),
                    json_vec(&s.categorical_props)
                )
            })
            .collect();
        println!(
            "{{\"n\":{},\"clusters\":{},\"preclusters\":{},\"threshold\":{},\"silhouette\":{},\"features\":[{}],\"predictor_importance\":{},\"scores\":{},\"summaries\":[{}]}}",
            kept.len(),
            res.partition.clusters,
            res.partition.preclusters,
            json_num(res.partition.threshold),
            json_num(res.silhouette),
            feature_names.join(","),
            json_vec(&res.predictor_importance),
            json_vec(&res.partition.scores),
            summaries_json.join(",")
        );
    } else {
        println!(
            "TwoStep N={} K={} preclusters={} threshold={:.4} silhouette={:.4}",
            kept.len(),
            res.partition.clusters,
            res.partition.preclusters,
            res.partition.threshold,
            res.silhouette
        );
        let names: Vec<&str> = cont_cols
            .iter()
            .chain(&cat_cols)
            .map(|&c| tbl.headers[c].as_str())
            .collect();
        for (name, &imp) in names.iter().zip(&res.predictor_importance) {
            println!("  importance {name}: {imp:.4}");
        }
        for s in &res.summaries {
            println!(
                "  cluster {}: n={:.0} ({:.1}%) means={:?}",
                s.cluster,
                s.size,
                100.0 * s.share,
                s.continuous_means
            );
        }
    }
    Ok(())
}

// Legacy headerless CSV positional mode preserved for backward compatibility.
fn read_legacy(path: &str) -> std::result::Result<(Vec<f64>, usize), Error> {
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
            x.push(a);
        }
        if d == 0 {
            d = x.len();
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
fn split_legacy(x: &[f64], d: usize, num: usize) -> std::result::Result<Mixed, Error> {
    if num > d {
        return Err("too many continuous columns".into());
    }
    let mut levels = vec![0; d - num];
    let mut values = vec![];
    let mut codes = vec![];
    for row in x.chunks_exact(d) {
        values.extend_from_slice(&row[..num]);
        for (&v, l) in row[num..].iter().zip(&mut levels) {
            if v.fract() != 0.0 || v < 0.0 || v >= (x.len() / d) as f64 {
                return Err("use compact zero-based category codes".into());
            }
            codes.push(v as usize);
            *l = (*l).max(v as usize + 1);
        }
    }
    Ok((values, codes, levels))
}

fn run() -> std::result::Result<(), Error> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "Usage:\n  lca-cli fit --mode lca|EEI|VVI|EEE|VVV --input FILE [--cols c1,c2] [--kmax 4] [--starts 500] [--boot 0] [--missing fiml|listwise] [--standardize] [--weight col] [--distal col] [--cov c1,c2] [--se hc1] [--cluster col] [--json]\n  lca-cli twostep --input FILE [--cont c1,c2] [--cat c3,c4] [--kmax 8] [--fixed-k K] [--threshold 0.2] [--criterion bic|aic] [--no-standardize] [--json]\n  lca-cli lca|EEI|VVI|EEE|VVV FILE KMAX STARTS BOOT [AUX]\n  lca-cli tree FILE KMAX CONTINUOUS THRESHOLD bic|aic";
    if args.is_empty() {
        return Err(usage.into());
    }
    if args[0] == "fit" {
        return run_fit_cmd(&args[1..]);
    }
    if args[0] == "twostep" {
        return run_twostep_cmd(&args[1..]);
    }
    if args.len() < 5 || args.len() > 6 {
        return Err(usage.into());
    }
    let (x, d) = read_legacy(&args[1])?;
    let max = args[2].parse()?;
    let s = match args[0].as_str() {
        "tree" => {
            let num = args[3].parse()?;
            let (v, c, l) = split_legacy(&x, d, num)?;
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
            let (_, c, l) = split_legacy(&x, d, 0)?;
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
            );
        } else {
            println!(",NA,NA,NA,NA");
        }
    }
    let f = &models.last().unwrap().fit;
    if let Some(path) = args.get(5) {
        let (a, p) = read_legacy(path)?;
        let mut design = vec![];
        let mut y = vec![];
        for row in a.chunks_exact(p) {
            design.push(1.0);
            design.extend_from_slice(&row[1..]);
            y.push(row[0]);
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
