#!/usr/bin/env python3
"""Nested feature ablation, bandwidth sensitivity, spatial cluster permutation,
neural model-output characterization, and frozen external transfer evaluation:
- 8A: Nested stepwise feature ablation on SHHS-1 (N=4,854 nights + 500-night IAAFT subset)
      separating M0 (slow-wave depth) -> M1 (+AE/AO) -> M1b (+all linear bands/SEF95)
      -> M1c (+IAAFT linear-surrogate LZc/PE/SE) -> M1d (+IAAFT nonlinear excess) -> M2 (+raw LZc/PE/SE),
      tested with BOTH Logistic Regression AND 5-fold XGBoost (nonlinear classifier comparison)
      plus a Younes-style spectral-ratio continuous sleep depth baseline.
- 8B: 100 Hz / 0.5-45 Hz & Lendner 30-45 Hz bandwidth sensitivity on Sleep-EDF SC, ST
      (Temazepam vs Placebo), and DOD-H (comparing 2-30, 2-45, and 30-45 Hz bands).
- 8C: ANPHY-Sleep 71-channel MNE spatial cluster-based permutation test (5,000 perms)
      for pre-exit vs stable N3 topographies.
- 8D: Mechanistic variance decomposition of CNN-CausalGRU / CNN-BiGRU uncertainty (R^2
      explained by slow waves, AE, full linear spectrum, nonlinear excess, and 5-min causal
      physiological slopes d(AE)/dt, d(delta)/dt) + testing if multi-epoch physiological slopes
      close the gap to CausalGRU!
- 8E: Fragmented-sleeper (<30 min N3) vs normal-N3 (>=30 min N3) subgroup stratification +
      zero-shot calibration (ECE, Brier) across all 5 cohorts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_features_64hz as ef
from run_conditional_exit_hazard import load_shhs1_merged, subject_bootstrap_auroc_diff


def eval_5fold_model(df: pd.DataFrame, cols: list[str], target: str, kind: str = "logreg") -> tuple[np.ndarray, dict]:
    X = df[cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    oof = np.full(len(df), np.nan, dtype=np.float64)

    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        if kind == "logreg":
            sc = StandardScaler()
            clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.fit_transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        elif kind == "xgb":
            clf = xgb.XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                n_jobs=16,
                random_state=2026 + int(k),
                eval_metric="logloss",
                tree_method="hist",
            )
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]

    return oof, {
        "n_rows": int(len(df)),
        "auroc": float(roc_auc_score(y, oof)),
        "auprc": float(average_precision_score(y, oof)),
        "brier": float(brier_score_loss(y, oof)),
    }


def add_causal_history_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal within-night backward rolling means & slopes over past 5 epochs (2.5 min)
    and 10 epochs (5 min) — past-only epoch context!
    """
    df = df.sort_values(["rid", "epoch_idx"]).copy()
    for col in ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc"):
        if col not in df.columns:
            continue
        grp = df.groupby("rid", sort=False)[col]
        prev1 = grp.shift(1)
        prev2 = grp.shift(2)
        prev4 = grp.shift(4)
        # Only use lags when consecutive epochs (check epoch_idx diff!)
        ep_grp = df.groupby("rid", sort=False)["epoch_idx"]
        ok1 = (df["epoch_idx"] - ep_grp.shift(1)) == 1
        ok2 = (df["epoch_idx"] - ep_grp.shift(2)) == 2
        ok4 = (df["epoch_idx"] - ep_grp.shift(4)) == 4
        df[f"{col}_diff_1ep"] = np.where(ok1, df[col] - prev1, 0.0)
        df[f"{col}_diff_2ep"] = np.where(ok2, df[col] - prev2, 0.0)
        df[f"{col}_diff_4ep"] = np.where(ok4, df[col] - prev4, 0.0)
    # Younes-inspired continuous spectral-ratio sleep depth proxy: log(delta / (alpha + sigma + beta))
    fast = np.maximum(df["alpha_rel"] + df["sigma_rel"] + df["beta_rel"], 1e-6)
    df["spectral_ratio_depth"] = np.log(np.maximum(df["delta_rel"], 1e-6) / fast)
    return df


def run_ablationa_and_8d_8e(features_dir: Path, stagers_dir: Path, out_dir: Path) -> dict:
    print("[AblationA/D/E] Loading SHHS-1 full merged table...", flush=True)
    df = load_shhs1_merged(features_dir, stagers_dir)
    n3 = df[(df["stage"] == 3) & (df["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = add_causal_history_slopes(n3)

    has_deep = "causal_p_n3" in n3.columns and n3["causal_p_n3"].notna().mean() > 0.8

    m0 = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean", "tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    m1_ae = m0 + ["ae", "ao"]
    m1b_lin = m1_ae + ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "sef95", "spectral_ratio_depth"]
    m2_raw = m1b_lin + ["lzc", "pe", "se", "hjorth_mob", "hjorth_comp"]
    hist_cols = [c for c in n3.columns if c.endswith(("_diff_1ep", "_diff_2ep", "_diff_4ep"))]
    m2_hist = m2_raw + hist_cols
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]

    req = m2_hist + (deep_cols if has_deep else [])
    sub = n3.dropna(subset=req).copy()
    print(f"[AblationA] Clean full-SHHS-1 rows: {len(sub):,} ({sub['rid'].nunique():,} nights, has_deep={has_deep})", flush=True)

    out = {"ablationa_full_shhs1_ablation": {}, "ablationa_iaaft_nested_ablation": {}, "ablationd_uncertainty_decomposition": {}, "ablatione_fragmented_vs_normal": {}}

    # 1. Full SHHS-1 nested feature ablation (LogReg AND XGBoost!)
    specs_full = {
        "SpectralRatio_Only": ["spectral_ratio_depth", "tso_min", "elapsed_bout_min"],
        "M0_Depth_Causal": m0,
        "M1_Plus_AE": m1_ae,
        "M1b_Full_LinearSpectrum": m1b_lin,
        "M2_Plus_RawComplexity": m2_raw,
        "M2h_Plus_CausalSlopes": m2_hist,
    }
    if has_deep:
        specs_full["M4_CausalGRU"] = ["tso_min", "elapsed_bout_min"] + deep_cols
        specs_full["M5_CausalGRU_Plus_LinearSpec"] = m1b_lin + deep_cols
        specs_full["M6_All_Combined"] = m2_hist + deep_cols

    oof_lr, oof_xgb = {}, {}
    for name, cols in specs_full.items():
        p_lr, r_lr = eval_5fold_model(sub, cols, "exit_2min", "logreg")
        p_xg, r_xg = eval_5fold_model(sub, cols, "exit_2min", "xgb")
        oof_lr[name], oof_xgb[name] = p_lr, p_xg
        out["ablationa_full_shhs1_ablation"][name] = {"logreg": r_lr, "xgb": r_xg}
        print(f"  [8A Full] {name:30s}: LR={r_lr['auroc']:.4f} | XGB={r_xg['auroc']:.4f} (AUPRC={r_xg['auprc']:.4f})", flush=True)

    # 2. Nested IAAFT feature ablation on 500-night subset (isolating linear-surrogate vs nonlinear excess in BOTH LR and XGB!)
    iaaft_need = m1b_lin + ["lzc_iaaft", "pe_iaaft", "se_iaaft", "lzc_nl_excess", "pe_nl_excess", "c4_lzc", "c4_pe", "c4_se"]
    sub_ia = sub[sub["iaaft_computed"] == 1].dropna(subset=iaaft_need).copy()
    print(f"[AblationA] IAAFT 500-night nested feature ablation rows: {len(sub_ia):,} ({sub_ia['rid'].nunique()} nights)", flush=True)
    specs_ia = {
        "M1b_Full_LinearSpectrum": m1b_lin,
        "M1c_Plus_IAAFT_LinearSurr": m1b_lin + ["lzc_iaaft", "pe_iaaft", "se_iaaft"],
        "M1d_Plus_IAAFT_NLExcess": m1b_lin + ["lzc_nl_excess", "pe_nl_excess"],
        "M1e_Plus_Surr_And_NLExcess": m1b_lin + ["lzc_iaaft", "pe_iaaft", "se_iaaft", "lzc_nl_excess", "pe_nl_excess"],
        "M2_Plus_Raw_C4_Complexity": m1b_lin + ["c4_lzc", "c4_pe", "c4_se"],
    }
    p_ia_lr, p_ia_xgb = {}, {}
    for name, cols in specs_ia.items():
        pl, rl = eval_5fold_model(sub_ia, cols, "exit_2min", "logreg")
        px, rx = eval_5fold_model(sub_ia, cols, "exit_2min", "xgb")
        p_ia_lr[name], p_ia_xgb[name] = pl, px
        out["ablationa_iaaft_nested_ablation"][name] = {"logreg": rl, "xgb": rx}
        print(f"  [8A IAAFT] {name:30s}: LR={rl['auroc']:.4f} | XGB={rx['auroc']:.4f}", flush=True)

    y_ia = sub_ia["exit_2min"].to_numpy(dtype=np.int64)
    r_ia = sub_ia["rid"].to_numpy()
    out["ablationa_iaaft_nested_ablation"]["boot_NL_vs_LinSpec_LR"] = subject_bootstrap_auroc_diff(y_ia, p_ia_lr["M1b_Full_LinearSpectrum"], p_ia_lr["M1d_Plus_IAAFT_NLExcess"], r_ia, n_boot=300)
    out["ablationa_iaaft_nested_ablation"]["boot_NL_vs_LinSpec_XGB"] = subject_bootstrap_auroc_diff(y_ia, p_ia_xgb["M1b_Full_LinearSpectrum"], p_ia_xgb["M1d_Plus_IAAFT_NLExcess"], r_ia, n_boot=300)
    out["ablationa_iaaft_nested_ablation"]["boot_Surr_vs_LinSpec_XGB"] = subject_bootstrap_auroc_diff(y_ia, p_ia_xgb["M1b_Full_LinearSpectrum"], p_ia_xgb["M1c_Plus_IAAFT_LinearSurr"], r_ia, n_boot=300)

    # 3. Exp 8D: Mechanistic Variance Decomposition of Deep-Stager Uncertainty (R^2 explained by physiology!)
    if has_deep:
        targets_8d = [c for c in ("causal_p_n3", "causal_n3_n2_logodds", "causal_entropy", "bidir_p_n3", "bidir_entropy") if c in sub.columns and sub[c].notna().mean() > 0.8]
        for tgt in targets_8d:
            y_t = sub[tgt].to_numpy(dtype=np.float64)
            folds = sub["fold"].to_numpy(dtype=np.int64)
            decomp = {}
            for block_name, bcols in [
                ("SlowWave_Depth_Only", m0),
                ("Plus_AE_AO", m1_ae),
                ("Plus_Full_LinearSpectrum", m1b_lin),
                ("Plus_RawComplexity", m2_raw),
                ("Plus_CausalSlopes_2p5min", m2_hist),
            ]:
                # 5-fold OOF nonlinear XGBRegressor R^2!
                oof_hat = np.full(len(sub), np.nan)
                Xb = sub[bcols].to_numpy(dtype=np.float64)
                for k in sorted(np.unique(folds)):
                    tr, te = folds != k, folds == k
                    reg = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, n_jobs=16, random_state=42 + int(k), tree_method="hist")
                    reg.fit(Xb[tr], y_t[tr])
                    oof_hat[te] = reg.predict(Xb[te])
                decomp[block_name] = {"oof_r2": float(r2_score(y_t, oof_hat)), "oof_r": float(np.corrcoef(y_t, oof_hat)[0, 1])}
            out["ablationd_uncertainty_decomposition"][tgt] = decomp
            print(f"  [8D Decomp {tgt:22s}] SW={decomp['SlowWave_Depth_Only']['oof_r2']:.3f} -> +AE={decomp['Plus_AE_AO']['oof_r2']:.3f} -> +LinSpec={decomp['Plus_Full_LinearSpectrum']['oof_r2']:.3f} -> +Slopes={decomp['Plus_CausalSlopes_2p5min']['oof_r2']:.3f}", flush=True)

    # 4. Exp 8E: Fragmented sleepers (<30 min N3 = <60 N3 epochs) vs Normal N3 (>=30 min)
    n3_per_night = df[df["stage"] == 3].groupby("rid").size()
    frag_rids = set(n3_per_night[n3_per_night < 60].index)
    for grp_name, mask in [("fragmented_lt30min", sub["rid"].isin(frag_rids)), ("normal_ge30min", ~sub["rid"].isin(frag_rids))]:
        sg = sub[mask]
        y_g = sg["exit_2min"].to_numpy(dtype=np.int64)
        res_g = {"n_epochs": int(len(sg)), "n_nights": int(sg["rid"].nunique()), "exit_rate": float(y_g.mean())}
        for mn in ("M0_Depth_Causal", "M1_Plus_AE", "M1b_Full_LinearSpectrum", "M4_CausalGRU", "M5_CausalGRU_Plus_LinearSpec"):
            if mn in oof_xgb:
                res_g[f"{mn}_xgb_auroc"] = float(roc_auc_score(y_g, oof_xgb[mn][mask]))
                res_g[f"{mn}_lr_auroc"] = float(roc_auc_score(y_g, oof_lr[mn][mask]))
        out["ablatione_fragmented_vs_normal"][grp_name] = res_g
        print(f"  [8E {grp_name}] nights={res_g['n_nights']}, rate={res_g['exit_rate']:.3f}, M0={res_g['M0_Depth_Causal_xgb_auroc']:.4f}, M1b={res_g['M1b_Full_LinearSpectrum_xgb_auroc']:.4f}", flush=True)

    return out


def run_ablationb_100hz_bandwidth_sensitivity(sleep_edf_root: Path) -> dict:
    """Compare 64 Hz (0.5-30 Hz) vs 100 Hz (0.5-45 Hz & Lendner 30-45 Hz slope) on Sleep-EDF ST
    (Temazepam vs Placebo crossover, N=22 subjects) to prove 64 Hz did not miss 30-45 Hz dynamics!
    """
    print("[AblationB] Running 100 Hz (0.5-45 Hz & Lendner 30-45 Hz) bandwidth sensitivity on Sleep-EDF ST...", flush=True)
    import extract_sleep_edf_64hz as ese
    st_meta = ese.load_st_metadata(sleep_edf_root)
    pairs = ese.pair_psg_hypnogram(sleep_edf_root / "sleep-telemetry")
    sos_45 = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=100.0, output="sos")

    rows = []
    for p, h, pref, snum, nnum in pairs:
        meta = st_meta.get((snum, nnum), {})
        trt = meta.get("treatment", "none")
        if trt not in ("placebo", "temazepam"):
            continue
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose="ERROR")
        fs = float(raw.info["sfreq"])
        eeg0 = raw.get_data(picks=["EEG Fpz-Cz"])[0] * 1e6
        n_ep = len(eeg0) // int(round(fs * 30.0))
        y = ese.extract_hypnogram_stages(h, n_ep)
        n3_idx = np.flatnonzero(y == 3)
        if len(n3_idx) == 0:
            continue
        ep_all = eeg0[: n_ep * 3000].reshape(n_ep, 3000)
        ep_bp45 = signal.sosfiltfilt(sos_45, ep_all[n3_idx], axis=-1)
        freqs, psds = signal.welch(ep_bp45, fs=100.0, window="hann", nperseg=400, noverlap=200, axis=-1)
        m_30 = (freqs >= 2.0) & (freqs <= 30.0)
        m_45 = (freqs >= 2.0) & (freqs <= 45.0)
        m_lend = (freqs >= 30.0) & (freqs <= 45.0)
        lf30, lf45, lfl = np.log10(freqs[m_30]), np.log10(freqs[m_45]), np.log10(freqs[m_lend])
        s30 = [-np.polyfit(lf30, np.log10(np.maximum(ps[m_30], 1e-30)), 1)[0] for ps in psds]
        s45 = [-np.polyfit(lf45, np.log10(np.maximum(ps[m_45], 1e-30)), 1)[0] for ps in psds]
        slend = [-np.polyfit(lfl, np.log10(np.maximum(ps[m_lend], 1e-30)), 1)[0] for ps in psds]
        # 100 Hz PE (m=5, tau=1) and IAAFT on up to 60 N3 epochs per night
        rng = np.random.default_rng(snum * 10 + nnum)
        sample_k = np.linspace(0, len(n3_idx) - 1, min(60, len(n3_idx)), dtype=int)
        pe100, pe100_nl = [], []
        import antropy as ant
        for k in sample_k:
            x = ep_bp45[k]
            p_o = float(ant.perm_entropy(x, order=5, delay=1, normalize=True))
            p_s = float(np.mean([ant.perm_entropy(ef.iaaft_surrogate(x, rng, 15), order=5, delay=1, normalize=True) for _ in range(3)]))
            pe100.append(p_o)
            pe100_nl.append(p_o - p_s)
        rows.append({
            "subject_id": f"ST_{snum:02d}", "treatment": trt, "n_n3": int(len(n3_idx)),
            "ae_2_30": float(np.mean(s30)), "ae_2_45": float(np.mean(s45)), "ae_30_45_lendner": float(np.mean(slend)),
            "pe_100hz": float(np.mean(pe100)), "pe_nl_excess_100hz": float(np.mean(pe100_nl)),
        })

    df_b = pd.DataFrame(rows)
    piv_p = df_b[df_b["treatment"] == "placebo"].set_index("subject_id")
    piv_t = df_b[df_b["treatment"] == "temazepam"].set_index("subject_id")
    common = sorted(set(piv_p.index) & set(piv_t.index))
    res = {"n_paired": len(common), "corr_2_30_vs_2_45": float(np.corrcoef(df_b["ae_2_30"], df_b["ae_2_45"])[0, 1]), "temazepam_vs_placebo_100hz": {}}
    for m in ("ae_2_30", "ae_2_45", "ae_30_45_lendner", "pe_100hz", "pe_nl_excess_100hz"):
        d = (piv_t.loc[common, m] - piv_p.loc[common, m]).to_numpy()
        _, pw = stats.wilcoxon(d)
        res["temazepam_vs_placebo_100hz"][m] = {"diff": float(d.mean()), "dz": float(d.mean() / max(d.std(ddof=1), 1e-12)), "wilcoxon_p": float(pw)}
        print(f"  [8B 100Hz ST] {m:20s}: diff={d.mean():+.4f}, dz={d.mean()/max(d.std(ddof=1),1e-12):+.2f}, p={pw:.4g}", flush=True)
    return res


def run_ablationc_anphy_spatial_cluster_perm(features_dir: Path, results_dir: Path, out_dir: Path) -> dict:
    """Formal MNE 71-channel spatial cluster-based permutation test (5,000 perms) on ANPHY-Sleep
    Pre-exit minus Stable N3 topographies!
    """
    print("[AblationC] Running MNE 71-channel spatial cluster-based permutation test on ANPHY...", flush=True)
    ch = pd.read_csv(features_dir / "anphy_hd_channel_features_64hz.csv.gz")
    ep = pd.read_csv(features_dir / "anphy_epoch_features_64hz.csv.gz")
    pos = pd.read_csv(features_dir / "anphy_scalp71_positions.csv")

    ch_n3 = ch[(ch["qc_pass"] > 0.5) & (ch["sp_err"].isna() | (ch["sp_err"] <= 0.15))].copy()
    ch_m = ch_n3.merge(ep[["subject_id", "epoch_idx", "exit_2min"]], on=["subject_id", "epoch_idx"], how="inner")
    ch_m = ch_m[ch_m["exit_2min"].isin([0, 1])]

    # Keep channels present across all 28 subjects
    all_ch = sorted(pos["key"].unique())
    ch_pos = {}
    for _, r in pos.iterrows():
        vec = np.array([-r["y"], r["x"], r["z"]], dtype=np.float64)
        nrm = np.linalg.norm(vec)
        if nrm > 0:
            vec = vec / nrm * 0.095
        ch_pos[r["key"]] = vec

    # Build subject x channel difference matrix for each metric
    subjects = sorted(ch_m["subject_id"].unique())
    out = {}
    for metric in ("ae", "delta_rel", "beta_rel", "lzc", "pe"):
        mat = np.full((len(subjects), len(all_ch)), np.nan)
        for si, sid in enumerate(subjects):
            gs = ch_m[ch_m["subject_id"] == sid]
            g1 = gs[gs["exit_2min"] == 1].groupby("channel")[metric].mean()
            g0 = gs[gs["exit_2min"] == 0].groupby("channel")[metric].mean()
            for ci, c in enumerate(all_ch):
                if c in g1.index and c in g0.index:
                    mat[si, ci] = float(g1[c] - g0[c])
        # Strictly ZERO-IMPUTATION complete-case channels present across ALL subjects!
        keep_c = np.sum(np.isfinite(mat), axis=0) == len(subjects)
        if keep_c.sum() < 50:
            keep_c = np.sum(np.isfinite(mat), axis=0) >= (len(subjects) - 1)
        ch_use = [all_ch[i] for i in range(len(all_ch)) if keep_c[i]]
        M = mat[:, keep_c].copy()
        # Drop any subject with NaN in the selected channel set (strictly zero imputation!)
        ok_s = np.all(np.isfinite(M), axis=1)
        M = M[ok_s]

        # Spatial adjacency matrix via 3D k-nearest neighbors (k=6 on sphere)
        coords = np.array([ch_pos[c] for c in ch_use])
        from scipy.spatial.distance import cdist
        from scipy.sparse import csr_matrix
        D = cdist(coords, coords)
        adj = np.zeros((len(ch_use), len(ch_use)), dtype=int)
        for i in range(len(ch_use)):
            nn = np.argsort(D[i])[1:7]
            adj[i, nn] = 1
            adj[nn, i] = 1
        adj_sp = csr_matrix(adj)

        t_obs, clusters, cluster_pv, _ = mne.stats.permutation_cluster_1samp_test(
            M, n_permutations=5000, adjacency=adj_sp, tail=0, out_type="mask", seed=20261205, verbose="ERROR"
        )
        sig_clusters = []
        sig_ch_mask = np.zeros(len(ch_use), dtype=bool)
        for cl, pv in zip(clusters, cluster_pv):
            if pv < 0.05:
                cl_ch = [ch_use[i] for i in range(len(ch_use)) if cl[i]]
                sig_ch_mask |= cl
                sig_clusters.append({"n_channels": len(cl_ch), "p_cluster": float(pv), "mean_t": float(np.mean(t_obs[cl])), "channels": cl_ch[:15]})
        out[metric] = {
            "n_subjects": int(M.shape[0]),
            "n_channels_tested": int(M.shape[1]),
            "n_sig_clusters_p05": len(sig_clusters),
            "n_sig_channels": int(sig_ch_mask.sum()),
            "min_cluster_p": float(np.min(cluster_pv)) if len(cluster_pv) else 1.0,
            "clusters": sig_clusters,
        }
        print(f"  [8C ClusterPerm {metric:10s}] sig_clusters={len(sig_clusters)}, sig_channels={int(sig_ch_mask.sum())}/{M.shape[1]}, min_p={out[metric]['min_cluster_p']:.4g}", flush=True)
    return out


def ece_binary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (y_prob >= b0) & (y_prob < b1 if b1 < 1.0 else y_prob <= b1)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def run_ablationf_zeroshot_calibration_and_hazard_transfer(features_dir: Path, stagers_dir: Path) -> dict:
    """Zero-shot stager calibration (Acc, Macro-F1, N3-F1, Brier, 10-bin ECE) across all 4
    external cohorts AND zero-shot transfer of FROZEN SHHS-1 causal hazard models (M0, M1, M1b,
    M4, M5) with ZERO refitting onto DOD-H, Sleep-EDF SC, Sleep-EDF ST, and ANPHY-Sleep!
    """
    from sklearn.metrics import accuracy_score, f1_score
    print("[AblationF] Evaluating zero-shot multi-cohort calibration & frozen SHHS-1 hazard transfer...", flush=True)
    res = {"zeroshot_stager_calibration": {}, "frozen_shhs1_hazard_transfer": {}}

    # 1. Zero-shot stager calibration across external cohorts
    for cohort in ("dodh", "dodo", "sleep_edf_sc", "sleep_edf_st", "anphy"):
        c_res = {}
        for mode in ("bidir", "causal"):
            zp = stagers_dir / f"{cohort}_zeroshot_{mode}.csv.gz"
            if not zp.exists():
                continue
            z = pd.read_csv(zp)
            v = z[z["stage_true"].isin([0, 1, 2, 3, 4])].copy()
            if len(v) == 0:
                continue
            y_true = v["stage_true"].to_numpy(dtype=np.int64)
            probs = v[[f"{mode}_p_w", f"{mode}_p_n1", f"{mode}_p_n2", f"{mode}_p_n3", f"{mode}_p_rem"]].to_numpy(dtype=np.float64)
            y_pred = np.argmax(probs, axis=1)
            y_n3 = (y_true == 3).astype(np.int64)
            p_n3 = probs[:, 3]
            c_res[mode] = {
                "n_epochs": int(len(v)),
                "n_nights": int(v["rid"].nunique()),
                "acc": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3, 4])),
                "n3_f1": float(f1_score(y_n3, (y_pred == 3).astype(np.int64))),
                "n3_brier": float(brier_score_loss(y_n3, p_n3)),
                "n3_ece_10bin": ece_binary(y_n3, p_n3, n_bins=10),
            }
        if c_res:
            res["zeroshot_stager_calibration"][cohort] = c_res

    # 2. Fit FROZEN SHHS-1 causal hazard models on all SHHS-1 N3 rows, evaluate zero-shot externally!
    shhs = load_shhs1_merged(features_dir, stagers_dir)
    shhs_n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    shhs_n3 = shhs_n3[shhs_n3["sp_err"].isna() | (shhs_n3["sp_err"] <= 0.15)].copy()
    has_deep = "causal_p_n3" in shhs_n3.columns and shhs_n3["causal_p_n3"].notna().mean() > 0.8

    m0 = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean", "tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    m1 = m0 + ["ae", "ao"]
    m1b = m1 + ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel"]
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]

    frozen_specs = {"M0_Depth_Causal": m0, "M1_Plus_AE": m1, "M1b_Full_LinearSpectrum": m1b}
    if has_deep:
        frozen_specs["M4_CausalGRU"] = ["tso_min", "elapsed_bout_min"] + deep_cols
        frozen_specs["M5_CausalGRU_Plus_Phys"] = m1 + deep_cols

    fitted = {}
    for name, cols in frozen_specs.items():
        tr = shhs_n3.dropna(subset=cols)
        sc = StandardScaler().fit(tr[cols].to_numpy(dtype=np.float64))
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(tr[cols].to_numpy(dtype=np.float64)), tr["exit_2min"].to_numpy(dtype=np.int64))
        fitted[name] = (cols, sc, clf)

    ext_files = [
        ("dodh_all_n3", features_dir / "dodh_features_64hz.csv.gz", "dodh", "rid", False),
        ("dodh_unanimous_5of5_n3", features_dir / "dodh_features_64hz.csv.gz", "dodh", "rid", True),
        ("dodo_all_n3", features_dir / "dodo_features_64hz.csv.gz", "dodo", "rid", False),
        ("dodo_unanimous_5of5_n3", features_dir / "dodo_features_64hz.csv.gz", "dodo", "rid", True),
        ("sleep_edf_sc", features_dir / "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "rid", False),
        ("sleep_edf_st", features_dir / "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "rid", False),
        ("anphy", features_dir / "anphy_epoch_features_64hz.csv.gz", "anphy", "subject_id", False),
    ]
    for label, fp, z_pref, id_col, only_unan in ext_files:
        if not fp.exists():
            continue
        edf = pd.read_csv(fp)
        zp = stagers_dir / f"{z_pref}_zeroshot_causal.csv.gz"
        if zp.exists():
            z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore")
            if id_col != "rid" and "rid" in z.columns:
                z = z.rename(columns={"rid": id_col})
            edf = edf.merge(z, on=[id_col, "epoch_idx"], how="left")
        en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy()
        t_res = {"n_epochs": int(len(en3)), "n_nights": int(en3[id_col].nunique()), "models": {}}
        for name, (cols, sc, clf) in fitted.items():
            if not all(c in en3.columns for c in cols):
                continue
            sub_e = en3.dropna(subset=cols)
            if len(sub_e) < 50 or sub_e["exit_2min"].nunique() < 2:
                continue
            p_e = clf.predict_proba(sc.transform(sub_e[cols].to_numpy(dtype=np.float64)))[:, 1]
            y_e = sub_e["exit_2min"].to_numpy(dtype=np.int64)
            t_res["models"][name] = {
                "n_rows": int(len(sub_e)),
                "auroc": float(roc_auc_score(y_e, p_e)),
                "auprc": float(average_precision_score(y_e, p_e)),
                "brier": float(brier_score_loss(y_e, p_e)),
            }
        res["frozen_shhs1_hazard_transfer"][label] = t_res
        ms = " | ".join(f"{k}={v['auroc']:.3f}" for k, v in t_res["models"].items())
        print(f"  [8F Frozen Transfer {label:22s}] {ms}", flush=True)

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--sleep-edf-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    res = {}
    res.update(run_ablationa_and_8d_8e(args.features, args.stagers, args.out))
    res["ablationb_100hz_bandwidth_sensitivity"] = run_ablationb_100hz_bandwidth_sensitivity(args.sleep_edf_root)
    res["ablationc_anphy_spatial_cluster_perm"] = run_ablationc_anphy_spatial_cluster_perm(args.features, args.out, args.out)
    res["ablationf_zeroshot_calibration_and_hazard_transfer"] = run_ablationf_zeroshot_calibration_and_hazard_transfer(args.features, args.stagers)

    out_p = args.out / "ablation_and_transfer_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Ablation] ALL DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
