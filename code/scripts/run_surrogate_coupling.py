#!/usr/bin/env python3
"""Experiment 3: Linear Spectral/Aperiodic vs Nonlinear Complexity Decomposition.

Directly resolves:
- IAAFT phase-randomized surrogate control quantifying
  what fraction of complexity co-variation is purely linear-spectral vs genuinely nonlinear.
- Linear vs. nonlinear B-spline GAM sleep-depth adjustment and residual diagnostics
  residual diagnostics (R^2, residual-vs-fitted, Breusch-Pagan heteroscedasticity, kurtosis).
- Residual serial autocorrelation (lags 1..5) and autocorrelation-preserving
  circular-shift permutation null vs naive independent column permutation null.
- Explicit recording-level and channel-level aggregation
  channels are never treated as independent samples.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler


CORE_4 = ["lzc", "pe", "se", "ae"]
CORE_4_LL = ["lzc", "pe", "se", "ae_loglog"]
PAIRS = [("lzc", "pe"), ("lzc", "se"), ("lzc", "ae"), ("pe", "se"), ("pe", "ae"), ("se", "ae")]
PAIRS_LL = [("lzc", "pe"), ("lzc", "se"), ("lzc", "ae_loglog"), ("pe", "se"), ("pe", "ae_loglog"), ("se", "ae_loglog")]
CAUSAL_DEPTH_COLS = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "tso_min", "elapsed_bout_min", "log_cum_swa"]


def mean_abs_offdiag(mat: np.ndarray) -> float:
    idx = np.triu_indices(mat.shape[0], k=1)
    return float(np.nanmean(np.abs(mat[idx])))


def compute_lag_autocorr(df: pd.DataFrame, cols: list[str], group_col: str = "rid", max_lag: int = 5) -> dict:
    """Compute within-recording lag-1..max_lag autocorrelation across consecutive N3 epochs."""
    out = {}
    df_s = df.sort_values([group_col, "epoch_idx"])
    for col in cols:
        lags = {}
        for lag in range(1, max_lag + 1):
            xs, ys = [], []
            for _, g in df_s.groupby(group_col, sort=False):
                ep = g["epoch_idx"].to_numpy()
                v = g[col].to_numpy(dtype=np.float64)
                if len(v) <= lag:
                    continue
                # Strictly consecutive epochs (gap == lag)
                m = (ep[lag:] - ep[:-lag]) == lag
                m &= np.isfinite(v[lag:]) & np.isfinite(v[:-lag])
                if m.any():
                    xs.append(v[:-lag][m])
                    ys.append(v[lag:][m])
            if xs:
                xcat = np.concatenate(xs)
                ycat = np.concatenate(ys)
                r = float(np.corrcoef(xcat, ycat)[0, 1]) if len(xcat) > 10 else np.nan
            else:
                r = np.nan
            lags[f"lag{lag}"] = r
        out[col] = lags
    return out


def residualize_linear_vs_spline(df: pd.DataFrame, target_cols: list[str], cov_cols: list[str], group_col: str = "rid") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Within-recording centered (subject/night FE) Linear vs B-spline GAM residualization.
    Strictly causal covariates ONLY (zero bout_position_fraction!).
    Returns (resid_linear_df, resid_spline_df, diagnostics_dict).
    """
    use_covs = [c for c in cov_cols if c in df.columns and df[c].notna().mean() > 0.8]
    sub = df.dropna(subset=target_cols + use_covs).copy()

    # Within-recording demeaning (exact recording fixed effect)
    Xc_raw = sub[use_covs].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    Xc_z = scaler.fit_transform(Xc_raw)

    # Natural cubic B-spline expansion (5 knots -> nonlinear basis)
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    X_spline = sp.fit_transform(Xc_z)

    # Demean design matrices and targets within recording (Frisch-Waugh-Lovell exact FE!)
    g_codes, _ = pd.factorize(sub[group_col])
    n_groups = int(g_codes.max()) + 1

    def demean_by_group(A: np.ndarray) -> np.ndarray:
        out = A.copy()
        counts = np.bincount(g_codes, minlength=n_groups).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        if A.ndim == 1:
            means = np.bincount(g_codes, weights=A, minlength=n_groups) / counts
            return out - means[g_codes]
        for j in range(A.shape[1]):
            means = np.bincount(g_codes, weights=A[:, j], minlength=n_groups) / counts
            out[:, j] -= means[g_codes]
        return out

    X_lin_dm = demean_by_group(Xc_z)
    X_spl_dm = demean_by_group(X_spline)

    res_lin = pd.DataFrame({group_col: sub[group_col].to_numpy(), "epoch_idx": sub["epoch_idx"].to_numpy()})
    res_spl = pd.DataFrame({group_col: sub[group_col].to_numpy(), "epoch_idx": sub["epoch_idx"].to_numpy()})
    diag = {"n_rows": int(len(sub)), "n_recordings": int(n_groups), "covariates": use_covs, "features": {}}

    for col in target_cols:
        y_raw = sub[col].to_numpy(dtype=np.float64)
        y_z = (y_raw - np.mean(y_raw)) / max(np.std(y_raw), 1e-12)
        y_dm = demean_by_group(y_z)
        var_tot = float(np.var(y_z))
        var_within = float(np.var(y_dm))

        # Linear FE model (small ridge alpha=1e-4 for numerical stability)
        m_lin = Ridge(alpha=1e-4, fit_intercept=False).fit(X_lin_dm, y_dm)
        yhat_lin = m_lin.predict(X_lin_dm)
        e_lin = y_dm - yhat_lin
        r2_within_lin = float(1.0 - np.var(e_lin) / max(var_within, 1e-12))
        r2_cond_lin = float(1.0 - np.var(e_lin) / max(var_tot, 1e-12))

        # Nonlinear B-spline GAM FE model
        m_spl = Ridge(alpha=1.0, fit_intercept=False).fit(X_spl_dm, y_dm)
        yhat_spl = m_spl.predict(X_spl_dm)
        e_spl = y_dm - yhat_spl
        r2_within_spl = float(1.0 - np.var(e_spl) / max(var_within, 1e-12))
        r2_cond_spl = float(1.0 - np.var(e_spl) / max(var_tot, 1e-12))

        # Formal diagnostics (R2 #1): quadratic curvature in residuals vs fitted & Breusch-Pagan (e^2 vs fitted)
        quad_lin_r = float(np.corrcoef(yhat_lin ** 2, e_lin)[0, 1]) if np.std(yhat_lin) > 0 else np.nan
        quad_spl_r = float(np.corrcoef(yhat_spl ** 2, e_spl)[0, 1]) if np.std(yhat_spl) > 0 else np.nan
        bp_lin_r = float(np.corrcoef(yhat_lin, e_lin ** 2)[0, 1]) if np.std(yhat_lin) > 0 else np.nan
        bp_spl_r = float(np.corrcoef(yhat_spl, e_spl ** 2)[0, 1]) if np.std(yhat_spl) > 0 else np.nan

        res_lin[col] = e_lin
        res_spl[col] = e_spl
        diag["features"][col] = {
            "r2_within_linear": r2_within_lin,
            "r2_within_spline": r2_within_spl,
            "delta_r2_nonlinear": r2_within_spl - r2_within_lin,
            "r2_conditional_linear": r2_cond_lin,
            "r2_conditional_spline": r2_cond_spl,
            "resid_quad_corr_linear": quad_lin_r,
            "resid_quad_corr_spline": quad_spl_r,
            "heterosced_corr_linear": bp_lin_r,
            "heterosced_corr_spline": bp_spl_r,
            "skew_spline": float(stats.skew(e_spl)),
            "kurtosis_spline": float(stats.kurtosis(e_spl)),
        }

    return res_lin, res_spl, diag


def circular_vs_naive_null(res_df: pd.DataFrame, cols: list[str], group_col: str = "rid", n_perm: int = 1000, seed: int = 20261205) -> dict:
    """Compare observed residual correlation against:
    (a) Independent epoch shuffling within recording, and
    (b) Autocorrelation-preserving circular shift within each recording.
    """
    rng = np.random.default_rng(seed)
    df_s = res_df.sort_values([group_col, "epoch_idx"])
    X = df_s[cols].to_numpy(dtype=np.float64)
    obs_corr = np.corrcoef(X, rowvar=False)
    obs_stat = mean_abs_offdiag(obs_corr)

    # Precompute recording slices
    g_vals = df_s[group_col].to_numpy()
    _, idx_start, counts = np.unique(g_vals, return_index=True, return_counts=True)
    # Sort slices by start order
    order = np.argsort(idx_start)
    slices = [(int(idx_start[i]), int(idx_start[i] + counts[i])) for i in order]

    naive_stats = np.empty(n_perm, dtype=np.float64)
    circ_stats = np.empty(n_perm, dtype=np.float64)
    p_cols = X.shape[1]

    for it in range(n_perm):
        # Naive within-recording shuffle
        Xn = np.empty_like(X)
        Xc = np.empty_like(X)
        for s, e in slices:
            ln = e - s
            if ln <= 1:
                Xn[s:e] = X[s:e]
                Xc[s:e] = X[s:e]
                continue
            for j in range(p_cols):
                Xn[s:e, j] = X[s + rng.permutation(ln), j]
                shift = int(rng.integers(0, ln))
                Xc[s:e, j] = np.roll(X[s:e, j], shift)
        naive_stats[it] = mean_abs_offdiag(np.corrcoef(Xn, rowvar=False))
        circ_stats[it] = mean_abs_offdiag(np.corrcoef(Xc, rowvar=False))

    p_naive = float((1 + np.sum(naive_stats >= obs_stat)) / (1 + n_perm))
    p_circ = float((1 + np.sum(circ_stats >= obs_stat)) / (1 + n_perm))
    return {
        "observed_mean_abs_r": obs_stat,
        "observed_matrix": {f"{cols[i]}_{cols[j]}": float(obs_corr[i, j]) for i in range(p_cols) for j in range(i + 1, p_cols)},
        "naive_null_mean": float(np.mean(naive_stats)),
        "naive_null_95": [float(np.percentile(naive_stats, 2.5)), float(np.percentile(naive_stats, 97.5))],
        "naive_p": p_naive,
        "circ_null_mean": float(np.mean(circ_stats)),
        "circ_null_95": [float(np.percentile(circ_stats, 2.5)), float(np.percentile(circ_stats, 97.5))],
        "circ_p": p_circ,
        "n_perm": n_perm,
    }


def analyze_iaaft_surrogates(df: pd.DataFrame, cohort_name: str, ch_prefix: str = "c4_", group_col: str = "rid") -> dict:
    """Quantify linear-spectral (IAAFT) vs genuine nonlinear complexity coupling & excess."""
    df = df.copy()
    # Normalize prefixed IAAFT columns (e.g. ANPHY c4_lzc_iaaft -> lzc_iaaft)
    for base in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
        if base not in df.columns and f"{ch_prefix}{base}" in df.columns:
            df[base] = df[f"{ch_prefix}{base}"]
    if "ae_loglog_iaaft" not in df.columns and f"{ch_prefix}ae_loglog" in df.columns:
        df["ae_loglog_iaaft"] = df[f"{ch_prefix}ae_loglog"]  # IAAFT preserves linear PSD exactly
    if "se_nl_excess" not in df.columns and f"{ch_prefix}se" in df.columns and "se_iaaft" in df.columns:
        df["se_nl_excess"] = df[f"{ch_prefix}se"] - df["se_iaaft"]
    need = [f"{ch_prefix}lzc", f"{ch_prefix}pe", f"{ch_prefix}se", f"{ch_prefix}ae_loglog",
            "lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft",
            "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"]
    if not all(c in df.columns for c in need):
        return {"status": "missing_iaaft_columns", "missing": [c for c in need if c not in df.columns]}
    sub = df[(df["stage"] == 3)].dropna(subset=need).copy()
    if len(sub) < 50:
        return {"status": "too_few_rows", "n_rows": len(sub)}

    orig_cols = [f"{ch_prefix}lzc", f"{ch_prefix}pe", f"{ch_prefix}se", f"{ch_prefix}ae_loglog"]
    surr_cols = ["lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft"]
    names = ["lzc", "pe", "se", "ae_loglog"]

    # 1. Raw pairwise correlations: original vs IAAFT linear-spectral surrogates
    c_orig = np.corrcoef(sub[orig_cols].to_numpy(dtype=np.float64), rowvar=False)
    c_surr = np.corrcoef(sub[surr_cols].to_numpy(dtype=np.float64), rowvar=False)

    # 2. Spline-residualized pairwise correlations: original vs IAAFT surrogates (EXACT same GAM adjustment!)
    sub_orig_tmp = sub[[group_col, "epoch_idx"] + CAUSAL_DEPTH_COLS].copy()
    sub_surr_tmp = sub[[group_col, "epoch_idx"] + CAUSAL_DEPTH_COLS].copy()
    for n, oc, sc in zip(names, orig_cols, surr_cols):
        sub_orig_tmp[n] = sub[oc].to_numpy()
        sub_surr_tmp[n] = sub[sc].to_numpy()
    _, rspl_orig, _ = residualize_linear_vs_spline(sub_orig_tmp, names, CAUSAL_DEPTH_COLS, group_col=group_col)
    _, rspl_surr, _ = residualize_linear_vs_spline(sub_surr_tmp, names, CAUSAL_DEPTH_COLS, group_col=group_col)
    rc_orig = np.corrcoef(rspl_orig[names].to_numpy(dtype=np.float64), rowvar=False)
    rc_surr = np.corrcoef(rspl_surr[names].to_numpy(dtype=np.float64), rowvar=False)

    # 3. Subject/recording-level nonlinear excess (orig - IAAFT)
    rec_means = sub.groupby(group_col)[["lzc_nl_excess", "pe_nl_excess", "se_nl_excess"]].mean()
    excess_stats = {}
    for col in ("lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
        v = rec_means[col].dropna().to_numpy()
        w_stat, w_p = stats.wilcoxon(v) if len(v) >= 5 else (np.nan, np.nan)
        t_stat, t_p = stats.ttest_1samp(v, 0.0) if len(v) >= 5 else (np.nan, np.nan)
        excess_stats[col] = {
            "n_recordings": int(len(v)),
            "mean": float(np.mean(v)),
            "sd": float(np.std(v, ddof=1)),
            "cohen_d": float(np.mean(v) / max(np.std(v, ddof=1), 1e-12)),
            "wilcoxon_p": float(w_p),
            "ttest_p": float(t_p),
        }

    # 4. Pairwise comparison table
    raw_pairs, resid_pairs = {}, {}
    for i in range(4):
        for j in range(i + 1, 4):
            key = f"{names[i]}_{names[j]}"
            ro, rs = float(c_orig[i, j]), float(c_surr[i, j])
            rro, rrs = float(rc_orig[i, j]), float(rc_surr[i, j])
            raw_pairs[key] = {
                "r_orig": ro, "r_iaaft": rs,
                "pct_explained_by_linear_spectrum": float(100.0 * rs / ro) if abs(ro) > 0.05 else np.nan,
            }
            resid_pairs[key] = {
                "r_orig_spline_resid": rro, "r_iaaft_spline_resid": rrs,
                "pct_explained_by_linear_spectrum": float(100.0 * rrs / rro) if abs(rro) > 0.05 else np.nan,
            }

    # Nonlinear excess correlation between lzc_nl_excess and pe_nl_excess
    r_nl = float(np.corrcoef(sub["lzc_nl_excess"], sub["pe_nl_excess"])[0, 1])

    return {
        "cohort": cohort_name,
        "n_n3_epochs": int(len(sub)),
        "n_recordings": int(sub[group_col].nunique()),
        "raw_mean_abs_r_orig": mean_abs_offdiag(c_orig),
        "raw_mean_abs_r_iaaft": mean_abs_offdiag(c_surr),
        "raw_pct_linear_spectral": float(100.0 * mean_abs_offdiag(c_surr) / max(mean_abs_offdiag(c_orig), 1e-12)),
        "spline_resid_mean_abs_r_orig": mean_abs_offdiag(rc_orig),
        "spline_resid_mean_abs_r_iaaft": mean_abs_offdiag(rc_surr),
        "spline_resid_pct_linear_spectral": float(100.0 * mean_abs_offdiag(rc_surr) / max(mean_abs_offdiag(rc_orig), 1e-12)),
        "raw_pairs": raw_pairs,
        "spline_resid_pairs": resid_pairs,
        "nonlinear_excess_lzc_pe_corr": r_nl,
        "nonlinear_excess_summary": excess_stats,
    }


def run_cohort_exp3(name: str, df: pd.DataFrame, group_col: str, ch_prefix: str, n_perm: int = 500) -> dict:
    print(f"[Exp3] Analyzing {name} (total rows={len(df):,})...", flush=True)
    # Filter to QC-passing N3 epochs with good specparam fit (sp_err <= 0.15)
    n3 = df[df["stage"] == 3].copy()
    if "sp_err" in n3.columns:
        n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = n3.dropna(subset=CORE_4 + ["delta_rel", "sw_density", "tso_min", "elapsed_bout_min"]).copy()

    # Keep recordings with >= 20 N3 epochs (10 min) for stable within-recording FE/autocorr
    counts = n3.groupby(group_col).size()
    keep_rids = counts[counts >= 20].index
    n3 = n3[n3[group_col].isin(keep_rids)].copy()

    res_lin, res_spl, diag = residualize_linear_vs_spline(n3, CORE_4, CAUSAL_DEPTH_COLS, group_col=group_col)
    ac_raw = compute_lag_autocorr(n3, CORE_4, group_col=group_col, max_lag=5)
    ac_spl = compute_lag_autocorr(res_spl, CORE_4, group_col=group_col, max_lag=5)

    # For very large SHHS-1, subsample 500 recordings for 500-iter circular-shift permutation speed while keeping full-cohort observed!
    if res_spl[group_col].nunique() > 600:
        rng = np.random.default_rng(20261205)
        sample_g = rng.choice(res_spl[group_col].unique(), size=500, replace=False)
        null_res_lin = circular_vs_naive_null(res_lin[res_lin[group_col].isin(sample_g)], CORE_4, group_col=group_col, n_perm=n_perm)
        null_res_spl = circular_vs_naive_null(res_spl[res_spl[group_col].isin(sample_g)], CORE_4, group_col=group_col, n_perm=n_perm)
        # Also record exact full-cohort observed
        null_res_spl["full_cohort_observed_mean_abs_r"] = mean_abs_offdiag(np.corrcoef(res_spl[CORE_4].to_numpy(), rowvar=False))
        null_res_lin["full_cohort_observed_mean_abs_r"] = mean_abs_offdiag(np.corrcoef(res_lin[CORE_4].to_numpy(), rowvar=False))
    else:
        null_res_lin = circular_vs_naive_null(res_lin, CORE_4, group_col=group_col, n_perm=n_perm)
        null_res_spl = circular_vs_naive_null(res_spl, CORE_4, group_col=group_col, n_perm=n_perm)

    iaaft_res = analyze_iaaft_surrogates(df, name, ch_prefix=ch_prefix, group_col=group_col)
    return {
        "cohort": name,
        "diagnostics_linear_vs_spline": diag,
        "autocorr_raw": ac_raw,
        "autocorr_spline_resid": ac_spl,
        "null_test_linear_resid": null_res_lin,
        "null_test_spline_resid": null_res_spl,
        "iaaft_surrogate_decomposition": iaaft_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    results = {}
    # 1. SHHS-1 (all 5 folds)
    shhs_folds = sorted(args.features.glob("shhs1_features_fold*.csv.gz"))
    if shhs_folds:
        df_shhs = pd.concat([pd.read_csv(f) for f in shhs_folds], ignore_index=True)
        results["shhs1"] = run_cohort_exp3("shhs1", df_shhs, "rid", "c4_", n_perm=args.n_perm)
        del df_shhs

    # 2. DOD-H (Healthy, 5 human scorers)
    dodh_p = args.features / "dodh_features_64hz.csv.gz"
    if dodh_p.exists():
        results["dodh"] = run_cohort_exp3("dodh", pd.read_csv(dodh_p), "rid", "ch0_", n_perm=args.n_perm)

    # 2b. DOD-O (Clinical OSA, 5 human scorers)
    dodo_p = args.features / "dodo_features_64hz.csv.gz"
    if dodo_p.exists():
        results["dodo"] = run_cohort_exp3("dodo", pd.read_csv(dodo_p), "rid", "ch0_", n_perm=args.n_perm)

    # 3. Sleep-EDF SC
    sc_p = args.features / "sleep_edf_sc_features_64hz.csv.gz"
    if sc_p.exists():
        results["sleep_edf_sc"] = run_cohort_exp3("sleep_edf_sc", pd.read_csv(sc_p), "rid", "fpz_", n_perm=args.n_perm)

    # 4. Sleep-EDF ST
    st_p = args.features / "sleep_edf_st_features_64hz.csv.gz"
    if st_p.exists():
        results["sleep_edf_st"] = run_cohort_exp3("sleep_edf_st", pd.read_csv(st_p), "rid", "fpz_", n_perm=args.n_perm)

    # 5. ANPHY-Sleep
    anphy_p = args.features / "anphy_epoch_features_64hz.csv.gz"
    if anphy_p.exists():
        df_a = pd.read_csv(anphy_p).rename(columns={"subject_id": "rid"})
        results["anphy"] = run_cohort_exp3("anphy", df_a, "rid", "c4_", n_perm=args.n_perm)

    out_json = args.out / "exp3_surrogate_gam_autocorr.json"
    out_json.write_text(json.dumps(results, indent=2, default=str))
    print(f"[Exp3] Saved {out_json} in {time.time()-t0:.1f}s", flush=True)

    # Print crisp executive summary
    for k, v in results.items():
        ia = v["iaaft_surrogate_decomposition"]
        ns = v["null_test_spline_resid"]
        ac = v["autocorr_spline_resid"]
        print(f"=== {k.upper()} ===")
        print(f"  Spline resid mean|r|={ns['observed_mean_abs_r']:.4f} | naive_null={ns['naive_null_mean']:.4f} (p={ns['naive_p']:.4f}) | circ_null={ns['circ_null_mean']:.4f} (p={ns['circ_p']:.4f})")
        print(f"  Lag-1 autocorr (spline resid): AE={ac['ae']['lag1']:.3f}, LZc={ac['lzc']['lag1']:.3f}, PE={ac['pe']['lag1']:.3f}, SE={ac['se']['lag1']:.3f}")
        if "spline_resid_pct_linear_spectral" in ia:
            print(f"  IAAFT linear-spectral explanation: raw={ia['raw_pct_linear_spectral']:.1f}% ({ia['raw_mean_abs_r_iaaft']:.4f}/{ia['raw_mean_abs_r_orig']:.4f}), spline_resid={ia['spline_resid_pct_linear_spectral']:.1f}% ({ia['spline_resid_mean_abs_r_iaaft']:.4f}/{ia['spline_resid_mean_abs_r_orig']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
