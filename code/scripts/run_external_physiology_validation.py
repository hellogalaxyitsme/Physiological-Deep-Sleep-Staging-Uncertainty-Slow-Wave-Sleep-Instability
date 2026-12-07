#!/usr/bin/env python3
"""Experiments 5, 6, and 7:
- Exp 5: Causal Pharmacological Perturbation Validation in Sleep-EDF ST
         (Within-subject Temazepam vs Placebo crossover, N=22 paired subjects; R2 #7).
- Exp 6: High-Density EEG Spatial Topography in CAR-referenced, 64 Hz harmonized
         ANPHY-Sleep (71 scalp channels, MNE-ready channel contrasts + 5-fold stability
         and 5-fold subject-held-out spatial stability verification at 64 Hz CAR).
- Exp 7: Night-to-Night Trait vs State Test-Retest Reliability (ICC(2,1)) in
         Sleep-EDF SC paired subjects (benchmarked against Tucker 2007 & Mullins 2022/2024).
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, single rater/measurement ICC(2,1)."""
    mat = np.column_stack([x, y]).astype(np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, k = mat.shape
    if n < 3:
        return np.nan
    mean_total = mat.mean()
    ss_total = np.sum((mat - mean_total) ** 2)
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    ss_rows = k * np.sum((row_means - mean_total) ** 2)
    ss_cols = n * np.sum((col_means - mean_total) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    return float((ms_rows - ms_err) / denom) if denom > 0 else np.nan


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values preserving NaN positions."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_ok = np.empty(m, dtype=np.float64)
    out_ok[order] = adj
    q[ok] = out_ok
    return q


def bootstrap_ci_dz(diffs: np.ndarray, n_boot: int = 5000, seed: int = 20261205) -> list[float]:
    if len(diffs) < 4:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    samp = diffs[idx]
    means = samp.mean(axis=1)
    sds = np.maximum(samp.std(axis=1, ddof=1), 1e-12)
    dz = means / sds
    return [float(np.percentile(dz, 2.5)), float(np.percentile(dz, 97.5))]


def bootstrap_ci_icc(x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 20261205) -> list[float]:
    if len(x) < 5:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(icc_2_1(x[idx], y[idx]))
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) else [np.nan, np.nan]


def sign_flip_perm_p(diffs: np.ndarray, n_perm: int = 10000, seed: int = 20261205) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((1 + np.sum(null_means >= obs)) / (1 + n_perm))


def run_exp5_temazepam(features_dir: Path, stagers_dir: Path, out_dir: Path) -> dict:
    """Exp 5: Within-subject Temazepam vs Placebo crossover in Sleep-EDF ST."""
    df = pd.read_csv(features_dir / "sleep_edf_st_features_64hz.csv.gz")
    for mode in ("bidir", "causal"):
        zp = stagers_dir / f"sleep_edf_st_zeroshot_{mode}.csv.gz"
        if zp.exists():
            z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore")
            df = df.merge(z, on=["rid", "epoch_idx"], how="left")

    n3 = df[(df["stage"] == 3) & (df["treatment"].isin(["placebo", "temazepam"]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()

    # Compute subject-by-treatment means
    metrics = [
        "ae", "ao", "ae_loglog", "delta_rel", "sigma_rel", "beta_rel",
        "sw_density", "sw_occupancy", "sw_amp_p90", "lzc", "pe", "se",
        "lzc_nl_excess", "pe_nl_excess", "exit_2min",
    ]
    for c in ("causal_p_n3", "causal_entropy", "causal_n3_n2_logodds", "bidir_p_n3", "bidir_entropy"):
        if c in n3.columns and n3[c].notna().any():
            metrics.append(c)

    # Filter exit_2min properly to 0/1 when aggregating
    agg_rows = []
    for (sid, trt), g in n3.groupby(["subject_id", "treatment"]):
        r = {"subject_id": sid, "treatment": trt, "n_n3_epochs": int(len(g))}
        for m in metrics:
            if m == "exit_2min":
                v = g.loc[g["exit_2min"].isin([0, 1]), "exit_2min"]
                r[m] = float(v.mean()) if len(v) else np.nan
            else:
                r[m] = float(g[m].mean())
        agg_rows.append(r)
    agg = pd.DataFrame(agg_rows)

    piv_p = agg[agg["treatment"] == "placebo"].set_index("subject_id")
    piv_t = agg[agg["treatment"] == "temazepam"].set_index("subject_id")
    common = sorted(set(piv_p.index) & set(piv_t.index))
    print(f"[Exp5] Sleep-EDF ST paired subjects with N3 in both Placebo & Temazepam: {len(common)}", flush=True)

    paired_rows = []
    for m in metrics + ["n_n3_epochs"]:
        vp = piv_p.loc[common, m].to_numpy(dtype=np.float64)
        vt = piv_t.loc[common, m].to_numpy(dtype=np.float64)
        ok = np.isfinite(vp) & np.isfinite(vt)
        vp, vt = vp[ok], vt[ok]
        d = vt - vp  # Temazepam minus Placebo
        w_stat, w_p = stats.wilcoxon(d) if len(d) >= 5 else (np.nan, np.nan)
        t_stat, t_p = stats.ttest_rel(vt, vp) if len(d) >= 5 else (np.nan, np.nan)
        p_perm = sign_flip_perm_p(d) if len(d) >= 5 else np.nan
        dz = float(np.mean(d) / max(np.std(d, ddof=1), 1e-12))
        dz_ci = bootstrap_ci_dz(d)
        paired_rows.append({
            "metric": m,
            "n_paired": int(len(d)),
            "placebo_mean": float(np.mean(vp)),
            "placebo_sd": float(np.std(vp, ddof=1)),
            "temazepam_mean": float(np.mean(vt)),
            "temazepam_sd": float(np.std(vt, ddof=1)),
            "diff_temaz_minus_plac": float(np.mean(d)),
            "cohen_dz": dz,
            "cohen_dz_ci95": dz_ci,
            "wilcoxon_p": float(w_p),
            "ttest_p": float(t_p),
            "perm_p_10k": p_perm,
        })

    # Apply Benjamini-Hochberg FDR across all paired pharmacology metrics
    q_vals = bh_fdr([r["wilcoxon_p"] for r in paired_rows])
    for r, qv in zip(paired_rows, q_vals):
        r["fdr_q"] = float(qv)

    # Crossover order/period sensitivity check (Placebo-first vs Temazepam-first!)
    night_map = n3[["subject_id", "treatment", "night"]].drop_duplicates()
    p_night = night_map[night_map["treatment"] == "placebo"].set_index("subject_id")["night"]
    order_check = {}
    for m in ("ae", "ae_loglog", "pe", "pe_nl_excess", "sw_density", "sigma_rel"):
        if m not in piv_p.columns:
            continue
        d_all = (piv_t.loc[common, m] - piv_p.loc[common, m])
        plac_first = [s for s in common if s in p_night.index and int(p_night.loc[s]) == 1]
        temaz_first = [s for s in common if s in p_night.index and int(p_night.loc[s]) == 2]
        d1 = d_all.loc[plac_first].dropna().to_numpy()
        d2 = d_all.loc[temaz_first].dropna().to_numpy()
        _, p_ord = stats.mannwhitneyu(d1, d2, alternative="two-sided") if (len(d1) >= 3 and len(d2) >= 3) else (np.nan, np.nan)
        order_check[m] = {
            "n_plac_first": int(len(d1)), "mean_plac_first": float(d1.mean()) if len(d1) else np.nan,
            "n_temaz_first": int(len(d2)), "mean_temaz_first": float(d2.mean()) if len(d2) else np.nan,
            "order_interaction_mwu_p": float(p_ord),
        }

    # Save subject-level paired table for plotting state-space shift arrows!
    pair_subj = pd.DataFrame({"subject_id": common})
    for m in ("ae", "delta_rel", "sw_occupancy", "sigma_rel", "beta_rel", "lzc", "pe", "exit_2min", "causal_p_n3", "causal_entropy"):
        if m in piv_p.columns:
            pair_subj[f"plac_{m}"] = piv_p.loc[common, m].to_numpy()
            pair_subj[f"temaz_{m}"] = piv_t.loc[common, m].to_numpy()
    pair_subj.to_csv(out_dir / "exp5_st_temazepam_paired_subjects.csv", index=False)
    df_pr = pd.DataFrame(paired_rows)
    df_pr.to_csv(out_dir / "exp5_st_temazepam_summary.csv", index=False)
    for _, r in df_pr.iterrows():
        if r["wilcoxon_p"] < 0.05:
            print(f"  [Temaz vs Plac] {r['metric']:18s}: diff={r['diff_temaz_minus_plac']:+.4f}, dz={r['cohen_dz']:+.2f}, p_w={r['wilcoxon_p']:.4g}, q_fdr={r['fdr_q']:.4g}", flush=True)
    return {"n_paired_subjects": len(common), "paired_tests": paired_rows, "crossover_order_check": order_check}


def run_exp6_anphy_hd_eeg(features_dir: Path, stagers_dir: Path, out_dir: Path) -> dict:
    """Exp 6: ANPHY-Sleep 64 Hz CAR HD-EEG topography + 5-fold stability check."""
    ep = pd.read_csv(features_dir / "anphy_epoch_features_64hz.csv.gz")
    ch = pd.read_csv(features_dir / "anphy_hd_channel_features_64hz.csv.gz")
    pos = pd.read_csv(features_dir / "anphy_scalp71_positions.csv")

    for mode in ("bidir", "causal"):
        zp = stagers_dir / f"anphy_zeroshot_{mode}.csv.gz"
        if zp.exists():
            z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore").rename(columns={"rid": "subject_id"})
            ep = ep.merge(z, on=["subject_id", "epoch_idx"], how="left")

    # 1. Verify 5-fold subject-held-out stability of harmonized 64 Hz ANPHY residual correlation!
    n3_ep = ep[(ep["stage"] == 3)].copy()
    n3_ep = n3_ep[n3_ep["sp_err"].isna() | (n3_ep["sp_err"] <= 0.15)].copy()
    core = ["lzc", "pe", "se", "ae"]
    covs = ["delta_rel", "sw_density", "sw_occupancy", "tso_min", "elapsed_bout_min", "log_cum_swa"]
    n3_f = n3_ep.dropna(subset=core + covs).copy()

    gkf = GroupKFold(n_splits=5)
    fold_sims = []
    X_c = n3_f[covs].to_numpy(dtype=np.float64)
    Y_c = n3_f[core].to_numpy(dtype=np.float64)
    g_s = n3_f["subject_id"].to_numpy()
    iu = np.triu_indices(4, k=1)

    for fi, (tr, te) in enumerate(gkf.split(X_c, Y_c, g_s), 1):
        sc = StandardScaler().fit(X_c[tr])
        sp = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(sc.transform(X_c[tr]))
        Xtr_s = sp.transform(sc.transform(X_c[tr]))
        Xte_s = sp.transform(sc.transform(X_c[te]))
        # Demean targets within subject
        Ytr_r = np.empty_like(Y_c[tr])
        Yte_r = np.empty_like(Y_c[te])
        for j in range(4):
            mu, sd = Y_c[tr, j].mean(), max(Y_c[tr, j].std(), 1e-12)
            ytr_z = (Y_c[tr, j] - mu) / sd
            yte_z = (Y_c[te, j] - mu) / sd
            reg = Ridge(alpha=1.0).fit(Xtr_s, ytr_z)
            Ytr_r[:, j] = ytr_z - reg.predict(Xtr_s)
            Yte_r[:, j] = yte_z - reg.predict(Xte_s)
        c_tr = np.corrcoef(Ytr_r, rowvar=False)[iu]
        c_te = np.corrcoef(Yte_r, rowvar=False)[iu]
        sim = float(np.corrcoef(c_tr, c_te)[0, 1])
        fold_sims.append({"fold": fi, "similarity": sim, "pe_ae_te": float(c_te[4]), "lzc_pe_te": float(c_te[0])})

    # Overall 64 Hz CAR ANPHY pairwise correlations
    full_corr = np.corrcoef(n3_f[core].to_numpy(), rowvar=False)
    # 2. Spatial topography: Contrast PRE-EXIT N3 (exit_2min==1) vs STABLE N3 (exit_2min==0)
    # AND Top-20% vs Bottom-20% Causal Instability (1 - causal_p_n3, or signed AE flattening)
    ch_n3 = ch[(ch["qc_pass"] > 0.5) & (ch["sp_err"].isna() | (ch["sp_err"] <= 0.15))].copy()
    ep_key = n3_ep[["subject_id", "epoch_idx", "exit_2min", "causal_p_n3", "causal_entropy"] if "causal_p_n3" in n3_ep.columns else ["subject_id", "epoch_idx", "exit_2min"]].copy()
    ch_m = ch_n3.merge(ep_key, on=["subject_id", "epoch_idx"], how="inner")

    topo_metrics = ["ae", "delta_rel", "sigma_rel", "beta_rel", "sw_density", "lzc", "pe", "se"]
    # Primary spatial contrast: Pre-exit N3 (exit_2min == 1) minus Stable N3 (exit_2min == 0) per subject & channel!
    subj_ch_rows = []
    for (sid, chan, reg), g in ch_m[ch_m["exit_2min"].isin([0, 1])].groupby(["subject_id", "channel", "region"]):
        g1 = g[g["exit_2min"] == 1]
        g0 = g[g["exit_2min"] == 0]
        if len(g1) >= 3 and len(g0) >= 5:
            row = {"subject_id": sid, "channel": chan, "region": reg}
            for m in topo_metrics:
                row[f"delta_{m}"] = float(g1[m].mean() - g0[m].mean())
            subj_ch_rows.append(row)
    df_sc = pd.DataFrame(subj_ch_rows)

    # Channel-level group summary (for MNE plot_topomap!)
    ch_summary_rows = []
    for (chan, reg), g in df_sc.groupby(["channel", "region"]):
        r = {"channel": chan, "region": reg, "n_subjects": int(len(g))}
        for m in topo_metrics:
            v = g[f"delta_{m}"].dropna().to_numpy()
            t_st, p_val = stats.ttest_1samp(v, 0.0) if len(v) >= 5 else (np.nan, np.nan)
            r[f"{m}_mean_diff"] = float(np.mean(v))
            r[f"{m}_t"] = float(t_st)
            r[f"{m}_p"] = float(p_val)
        ch_summary_rows.append(r)
    df_ch_sum = pd.DataFrame(ch_summary_rows).merge(pos[["key", "x", "y", "z"]], left_on="channel", right_on="key", how="left")
    df_ch_sum.to_csv(out_dir / "exp6_anphy_car_channel_topomap_preexit_vs_stable.csv", index=False)

    # Regional subject-level means & Frontoparietal minus Occipital paired contrasts!
    reg_subj = df_sc.groupby(["subject_id", "region"])[[f"delta_{m}" for m in topo_metrics]].mean().reset_index()
    reg_subj.to_csv(out_dir / "exp6_anphy_car_regional_subject_deltas.csv", index=False)

    fp_occ_tests = []
    for m in topo_metrics:
        col = f"delta_{m}"
        piv = reg_subj.pivot(index="subject_id", columns="region", values=col)
        if all(r in piv.columns for r in ("Frontal", "Parietal", "Occipital")):
            fp = 0.5 * (piv["Frontal"] + piv["Parietal"])
            occ = piv["Occipital"]
            fr = piv["Frontal"]
            ok_fp = fp.notna() & occ.notna()
            d_fp = (fp[ok_fp] - occ[ok_fp]).to_numpy()
            d_fr = (fr[ok_fp] - occ[ok_fp]).to_numpy()
            _, p_fp_w = stats.wilcoxon(d_fp) if len(d_fp) >= 5 else (np.nan, np.nan)
            _, p_fp_t = stats.ttest_1samp(d_fp, 0.0) if len(d_fp) >= 5 else (np.nan, np.nan)
            _, p_fr_w = stats.wilcoxon(d_fr) if len(d_fr) >= 5 else (np.nan, np.nan)
            fp_occ_tests.append({
                "metric": m,
                "n_subjects": int(len(d_fp)),
                "frontal_mean": float(fr[ok_fp].mean()),
                "parietal_mean": float(piv.loc[ok_fp, "Parietal"].mean()),
                "occipital_mean": float(occ[ok_fp].mean()),
                "fp_minus_occ_mean": float(d_fp.mean()),
                "fp_minus_occ_dz": float(d_fp.mean() / max(d_fp.std(ddof=1), 1e-12)),
                "fp_minus_occ_dz_ci95": bootstrap_ci_dz(d_fp),
                "fp_minus_occ_wilcoxon_p": float(p_fp_w),
                "fp_minus_occ_ttest_p": float(p_fp_t),
                "frontal_minus_occ_mean": float(d_fr.mean()),
                "frontal_minus_occ_wilcoxon_p": float(p_fr_w),
            })
    if fp_occ_tests:
        q_fp = bh_fdr([r["fp_minus_occ_wilcoxon_p"] for r in fp_occ_tests])
        for r, qv in zip(fp_occ_tests, q_fp):
            r["fp_minus_occ_fdr_q"] = float(qv)

    # Causal exit AUROC on ANPHY (external zero-shot validation!)
    anphy_auc = {}
    anphy_ex = n3_ep[n3_ep["exit_2min"].isin([0, 1])].copy()
    if "causal_p_n3" in anphy_ex.columns and anphy_ex["causal_p_n3"].notna().any():
        anphy_auc["zeroshot_causal_1_minus_pn3"] = float(roc_auc_score(anphy_ex["exit_2min"], 1.0 - anphy_ex["causal_p_n3"].fillna(0.5)))
        anphy_auc["zeroshot_causal_entropy"] = float(roc_auc_score(anphy_ex["exit_2min"], anphy_ex["causal_entropy"].fillna(0.0)))
    anphy_auc["ae_flattening_alone"] = float(roc_auc_score(anphy_ex["exit_2min"], -anphy_ex["ae"].fillna(anphy_ex["ae"].median())))

    mean_sim = float(np.mean([f["similarity"] for f in fold_sims]))
    min_sim = float(np.min([f["similarity"] for f in fold_sims]))
    print(f"[Exp6] ANPHY 64 Hz CAR 5-fold stability: mean={mean_sim:.4f}, min={min_sim:.4f} (was 0.626 / -0.536 at 1000 Hz!)", flush=True)
    for r in fp_occ_tests:
        print(f"  [ANPHY PreExit-Stable] {r['metric']:10s}: Fr={r['frontal_mean']:+.4f} Occ={r['occipital_mean']:+.4f} FP-Occ={r['fp_minus_occ_mean']:+.4f} (p_w={r['fp_minus_occ_wilcoxon_p']:.4g})", flush=True)

    return {
        "n_subjects": int(n3_ep["subject_id"].nunique()),
        "n_n3_epochs": int(len(n3_ep)),
        "fold_stability_64hz_car": fold_sims,
        "mean_fold_similarity_64hz_car": mean_sim,
        "min_fold_similarity_64hz_car": min_sim,
        "raw_pe_ae_corr_64hz_car": float(full_corr[1, 3]),
        "frontoparietal_vs_occipital_preexit": fp_occ_tests,
        "zeroshot_exit_auroc": anphy_auc,
    }


def run_exp7_test_retest_sc(features_dir: Path, stagers_dir: Path, out_dir: Path) -> dict:
    """Exp 7: Night-to-Night Trait vs State Reliability (ICC(2,1)) in Sleep-EDF SC."""
    df = pd.read_csv(features_dir / "sleep_edf_sc_features_64hz.csv.gz")
    for mode in ("bidir", "causal"):
        zp = stagers_dir / f"sleep_edf_sc_zeroshot_{mode}.csv.gz"
        if zp.exists():
            z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore")
            df = df.merge(z, on=["rid", "epoch_idx"], how="left")

    n3 = df[(df["stage"] == 3)].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()

    # Keep nights with >= 20 N3 epochs (10 min) for stable night-level trait estimation
    metrics = [
        "ae", "ao", "delta_rel", "sigma_rel", "sw_density", "sw_occupancy", "sw_amp_p90",
        "lzc", "pe", "se", "lzc_nl_excess", "pe_nl_excess", "exit_2min",
    ]
    for c in ("causal_p_n3", "causal_entropy", "bidir_p_n3", "bidir_entropy"):
        if c in n3.columns and n3[c].notna().any():
            metrics.append(c)

    rows = []
    for (sid, night), g in n3.groupby(["subject_id", "night"]):
        if len(g) < 20:
            continue
        r = {"subject_id": sid, "night": int(night), "n_n3": int(len(g)), "ae_sd": float(g["ae"].std(ddof=1))}
        for m in metrics:
            if m == "exit_2min":
                v = g.loc[g["exit_2min"].isin([0, 1]), "exit_2min"]
                r[m] = float(v.mean()) if len(v) else np.nan
            else:
                r[m] = float(g[m].mean())
        rows.append(r)
    agg = pd.DataFrame(rows)
    n1 = agg[agg["night"] == 1].set_index("subject_id")
    n2 = agg[agg["night"] == 2].set_index("subject_id")
    common = sorted(set(n1.index) & set(n2.index))
    print(f"[Exp7] Sleep-EDF SC paired Night 1 vs Night 2 subjects (>=10 min N3): {len(common)}", flush=True)

    rel_rows = []
    for m in metrics + ["ae_sd", "n_n3"]:
        v1 = n1.loc[common, m].to_numpy(dtype=np.float64)
        v2 = n2.loc[common, m].to_numpy(dtype=np.float64)
        ok = np.isfinite(v1) & np.isfinite(v2)
        v1, v2 = v1[ok], v2[ok]
        pr, pp = stats.pearsonr(v1, v2) if len(v1) >= 5 else (np.nan, np.nan)
        sr, sp = stats.spearmanr(v1, v2) if len(v1) >= 5 else (np.nan, np.nan)
        icc = icc_2_1(v1, v2)
        icc_ci = bootstrap_ci_icc(v1, v2)
        rel_rows.append({
            "metric": m,
            "n_paired": int(len(v1)),
            "icc_2_1": icc,
            "icc_2_1_ci95_lo": icc_ci[0],
            "icc_2_1_ci95_hi": icc_ci[1],
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "night1_mean": float(v1.mean()),
            "night2_mean": float(v2.mean()),
        })

    q_rel = bh_fdr([r["pearson_p"] for r in rel_rows])
    for r, qv in zip(rel_rows, q_rel):
        r["fdr_q"] = float(qv)

    df_rel = pd.DataFrame(rel_rows)
    df_rel.to_csv(out_dir / "exp7_sc_night_to_night_icc.csv", index=False)
    for _, r in df_rel.iterrows():
        print(f"  [SC ICC] {r['metric']:18s}: ICC(2,1)={r['icc_2_1']:.3f} [{r['icc_2_1_ci95_lo']:.3f}, {r['icc_2_1_ci95_hi']:.3f}] (q={r['fdr_q']:.3g})", flush=True)
    return {"n_paired_subjects": len(common), "reliability_table": rel_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    out = {
        "exp5_temazepam_st": run_exp5_temazepam(args.features, args.stagers, args.out),
        "exp6_anphy_hd_eeg": run_exp6_anphy_hd_eeg(args.features, args.stagers, args.out),
        "exp7_sc_test_retest": run_exp7_test_retest_sc(args.features, args.stagers, args.out),
    }
    (args.out / "exp567_validation_results.json").write_text(json.dumps(out, indent=2))
    print(f"[Exp567] ALL DONE in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
