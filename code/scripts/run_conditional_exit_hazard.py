#!/usr/bin/env python3
"""Experiment 4: Strictly Causal N3-Exit Hazard Modeling, Exit-Aligned Real-Time
Trajectories, and 2D Signed Physiological State-Space Geometry on SHHS-1 (N=5,127)
and external cohorts.

Past-only epoch context design:
- NO bout_position_fraction or total bout duration anywhere.
- Deep stager predictions used in causal hazard models come STRICTLY from the
  unidirectional CNN-CausalGRU (window [t-20..t], past-only epoch context), evaluated
  strictly out-of-fold (subject-level nsrrid % 5).
- Nested models evaluated via out-of-fold AUROC, AUPRC, Brier score, calibration slope,
  and subject-clustered bootstrap 95% CIs + paired delta-AUROC p-values.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler


DEPTH_CAUSAL = [
    "delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean",
    "tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar",
]
AE_SIGNED = ["ae", "ao"]
COMPLEXITY_SIGNED = ["lzc", "pe", "se", "sigma_rel", "beta_rel"]
NL_EXCESS = ["lzc_nl_excess", "pe_nl_excess"]
DEEP_CAUSAL = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
ARTIFACT_COVS = ["eog_rms", "eog_hf", "emg_rms", "emg_hf"]


def load_shhs1_merged(features_dir: Path, stager_dir: Path) -> pd.DataFrame:
    folds = sorted(features_dir.glob("shhs1_features_fold*.csv.gz"))
    df = pd.concat([pd.read_csv(f) for f in folds], ignore_index=True)
    # Attach strictly causal & bidirectional OOF stager outputs aligned by (rid, epoch_idx)
    meta_path = features_dir.parent / "cache" / "shhs1_meta.json"
    if not meta_path.exists():
        print(f"[Exp4] Note: {meta_path} not ready yet; running physiological-only pass", flush=True)
        return df
    meta = json.loads(meta_path.read_text())
    starts = {r: int(s) for r, s in zip(meta["rids"], meta["starts"])}

    for mode in ("causal", "bidir"):
        p_npz = stager_dir / f"shhs1_oof_{mode}_summary.npz"
        if not p_npz.exists():
            print(f"[Exp4] WARN: {p_npz} not found; skipping {mode} columns", flush=True)
            continue
        z = np.load(p_npz)
        # Packed order: [p_w, p_n1, p_n2, p_n3, p_rem, entropy, epistemic_jsd, n3_n2_logodds]
        p_n3 = np.full(len(df), np.nan, dtype=np.float32)
        p_n2 = np.full(len(df), np.nan, dtype=np.float32)
        ent = np.full(len(df), np.nan, dtype=np.float32)
        jsd = np.full(len(df), np.nan, dtype=np.float32)
        margin = np.full(len(df), np.nan, dtype=np.float32)

        for rid, idx_arr in df.groupby("rid", sort=False).groups.items():
            if rid not in z.files or rid not in starts:
                continue
            arr = z[rid]  # (ln, 8)
            s0 = starts[rid]
            ep = df.loc[idx_arr, "epoch_idx"].to_numpy(dtype=np.int64) - s0
            ok = (ep >= 0) & (ep < len(arr))
            if not ok.any():
                continue
            pos_idx = np.asarray(idx_arr)[ok]
            ep_ok = ep[ok]
            p_n2[pos_idx] = arr[ep_ok, 2]
            p_n3[pos_idx] = arr[ep_ok, 3]
            ent[pos_idx] = arr[ep_ok, 5]
            jsd[pos_idx] = arr[ep_ok, 6]
            margin[pos_idx] = arr[ep_ok, 7]

        df[f"{mode}_p_n2"] = p_n2
        df[f"{mode}_p_n3"] = p_n3
        df[f"{mode}_entropy"] = ent
        df[f"{mode}_epistemic_jsd"] = jsd
        df[f"{mode}_n3_n2_logodds"] = margin
    return df


def eval_oof_logistic(df: pd.DataFrame, feature_cols: list[str], target_col: str, fold_col: str = "fold") -> tuple[np.ndarray, dict]:
    """5-fold subject-held-out logistic hazard model with standardized predictors."""
    X_all = df[feature_cols].to_numpy(dtype=np.float64)
    y_all = df[target_col].to_numpy(dtype=np.int64)
    folds = df[fold_col].to_numpy(dtype=np.int64)
    oof_p = np.full(len(df), np.nan, dtype=np.float64)
    coefs = []

    for k in sorted(np.unique(folds)):
        tr = folds != k
        te = folds == k
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_all[tr])
        Xte = sc.transform(X_all[te])
        clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        clf.fit(Xtr, y_all[tr])
        oof_p[te] = clf.predict_proba(Xte)[:, 1]
        coefs.append(clf.coef_[0])

    auroc = float(roc_auc_score(y_all, oof_p))
    auprc = float(average_precision_score(y_all, oof_p))
    brier = float(brier_score_loss(y_all, oof_p))
    # Calibration slope
    logit_p = np.log(np.clip(oof_p, 1e-6, 1 - 1e-6) / np.clip(1 - oof_p, 1e-6, 1 - 1e-6))
    cal_clf = LogisticRegression(C=1e6, solver="lbfgs").fit(logit_p[:, None], y_all)
    cal_slope = float(cal_clf.coef_[0, 0])
    mean_coef = np.mean(coefs, axis=0)
    ors = {c: float(np.exp(b)) for c, b in zip(feature_cols, mean_coef)}

    return oof_p, {
        "n_rows": int(len(df)),
        "event_rate": float(y_all.mean()),
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "calibration_slope": cal_slope,
        "mean_standardized_or": ors,
    }


def subject_bootstrap_auroc_diff(y: np.ndarray, p_base: np.ndarray, p_new: np.ndarray, rids: np.ndarray, n_boot: int = 500, seed: int = 20261205) -> dict:
    """Subject-clustered bootstrap 95% CI for AUROC and paired delta-AUROC."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(rids, return_inverse=True)
    # Pre-group indices per subject
    by_s = [[] for _ in range(len(uniq))]
    for i, g in enumerate(inv):
        by_s[g].append(i)
    by_s = [np.asarray(v, dtype=np.int64) for v in by_s]

    diffs, aucs_new = [], []
    n_s = len(uniq)
    # For very large N (>1000 subjects), subsample 1000 subjects per bootstrap draw? No, sample n_s with replacement via weights!
    for _ in range(n_boot):
        w_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s))
        w = w_s[inv].astype(np.float64)
        a_b = roc_auc_score(y, p_base, sample_weight=w)
        a_n = roc_auc_score(y, p_new, sample_weight=w)
        diffs.append(a_n - a_b)
        aucs_new.append(a_n)
    diffs = np.asarray(diffs)
    aucs_new = np.asarray(aucs_new)
    p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "auroc_ci95": [float(np.percentile(aucs_new, 2.5)), float(np.percentile(aucs_new, 97.5))],
        "delta_auroc": float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base)),
        "delta_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_boot": max(p_val, 1.0 / (n_boot + 1)),
    }


def compute_exit_aligned_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """Real-time exit-aligned trajectories (-10.0 to -0.5 min before exit), stratified by
    exit destination (N2 vs N1/Wake vs REM), plus duration-matched continuing N3 controls!
    Avoids normalized bout-time distortion by aligning directly to exit time.
    """
    n3 = df[(df["stage"] == 3) & (df["elapsed_bout_min"] >= 0.5)].copy()
    # Standardize key signed physiological signals across dataset
    track_cols = ["ae", "delta_rel", "sw_density", "sw_occupancy", "lzc", "pe", "sigma_rel", "beta_rel"]
    for c in ["causal_p_n3", "causal_entropy", "causal_n3_n2_logodds"]:
        if c in n3.columns and n3[c].notna().any():
            track_cols.append(c)

    for c in track_cols:
        mu, sd = n3[c].mean(), n3[c].std()
        n3[f"{c}_z"] = (n3[c] - mu) / max(sd, 1e-12)

    # Restrict to bouts that had elapsed at least 3 min by exit or continuing >=10 min
    rows = []
    # Exiting epochs: time_to_exit_ep in 1..20 (-0.5 min to -10.0 min)
    exiting = n3[n3["time_to_exit_ep"].between(1, 20)].copy()
    exiting["dest_group"] = exiting["exit_dest"].map({0: "N1_Wake", 1: "N1_Wake", 2: "N2", 4: "REM"}).fillna("Other")
    exiting["mins_before_exit"] = -0.5 * exiting["time_to_exit_ep"]

    # Continuing controls: epochs still >10 min away from exit (time_to_exit_ep > 20)
    continuing = n3[n3["time_to_exit_ep"] > 20].copy()

    for dest in ("N2", "N1_Wake", "REM"):
        sub_d = exiting[exiting["dest_group"] == dest]
        for k_ep in range(1, 21):
            g = sub_d[sub_d["time_to_exit_ep"] == k_ep]
            if len(g) < 30:
                continue
            r = {"group": dest, "mins_before_exit": -0.5 * k_ep, "n_epochs": int(len(g)), "n_nights": int(g["rid"].nunique())}
            for c in track_cols:
                # Subject-level mean first, then grand mean & SE across nights
                nm = g.groupby("rid")[f"{c}_z"].mean()
                r[f"{c}_z_mean"] = float(nm.mean())
                r[f"{c}_z_se"] = float(nm.std(ddof=1) / np.sqrt(max(len(nm), 1)))
                r[f"{c}_raw_mean"] = float(g.groupby("rid")[c].mean().mean())
            rows.append(r)

    # Continuing control baseline (overall + matched elapsed bout duration >= 3 min)
    for label, sub_c in [("Continuing_All", continuing), ("Continuing_Elapsed_ge3m", continuing[continuing["elapsed_bout_min"] >= 3.0])]:
        if len(sub_c) < 30:
            continue
        r = {"group": label, "mins_before_exit": np.nan, "n_epochs": int(len(sub_c)), "n_nights": int(sub_c["rid"].nunique())}
        for c in track_cols:
            nm = sub_c.groupby("rid")[f"{c}_z"].mean()
            r[f"{c}_z_mean"] = float(nm.mean())
            r[f"{c}_z_se"] = float(nm.std(ddof=1) / np.sqrt(max(len(nm), 1)))
            r[f"{c}_raw_mean"] = float(sub_c.groupby("rid")[c].mean().mean())
        rows.append(r)

    return pd.DataFrame(rows)


def compute_2d_statespace_hazard(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Construct 2D signed N3 state space:
    Axis 1: Slow-Wave Depth = mean(z(delta_rel), z(sw_occupancy))
    Axis 2: Signed Aperiodic Flattening = -z(spline-residualized AE | Slow-Wave Depth & TSO)
            (higher = flatter 1/f spectrum / higher cortical E:I proxy at SAME slow-wave depth!)
    Computes 2D empirical 2-min N3-exit hazard grid across (Axis 1 x Axis 2).
    """
    n3 = df[(df["stage"] == 3) & (df["exit_2min"].isin([0, 1]))].dropna(
        subset=["delta_rel", "sw_occupancy", "sw_density", "ae", "tso_min", "elapsed_bout_min"]
    ).copy()

    def zcol(s):
        return (s - s.mean()) / max(s.std(), 1e-12)

    n3["axis1_sw_depth"] = 0.5 * (zcol(n3["delta_rel"]) + zcol(n3["sw_occupancy"]))
    # Residualize AE smoothly against slow-wave depth + TSO + elapsed_bout_min (causal!)
    covs = n3[["delta_rel", "sw_occupancy", "sw_density", "tso_min", "elapsed_bout_min"]].to_numpy()
    covs_z = StandardScaler().fit_transform(covs)
    X_spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit_transform(covs_z)
    from sklearn.linear_model import Ridge
    ae_z = zcol(n3["ae"]).to_numpy()
    ae_hat = Ridge(alpha=1.0).fit(X_spl, ae_z).predict(X_spl)
    ae_resid = ae_z - ae_hat
    # Negate so higher Axis 2 = FLATTER spectrum (arousal/instability direction!)
    n3["axis2_ae_flattening"] = -ae_resid / max(np.std(ae_resid), 1e-12)

    # Bin into 10 x 10 grid over [-2.5, 2.5] x [-2.5, 2.5]
    edges = np.linspace(-2.5, 2.5, 11)
    n3["b1"] = pd.cut(n3["axis1_sw_depth"], bins=edges, labels=False)
    n3["b2"] = pd.cut(n3["axis2_ae_flattening"], bins=edges, labels=False)
    grid_rows = []
    for i in range(10):
        for j in range(10):
            cell = n3[(n3["b1"] == i) & (n3["b2"] == j)]
            grid_rows.append({
                "bin_x": i, "bin_y": j,
                "x_center": float(0.5 * (edges[i] + edges[i + 1])),
                "y_center": float(0.5 * (edges[j] + edges[j + 1])),
                "n_epochs": int(len(cell)),
                "exit_2min_rate": float(cell["exit_2min"].mean()) if len(cell) >= 20 else np.nan,
                "causal_p_n3_mean": float(cell["causal_p_n3"].mean()) if ("causal_p_n3" in cell.columns and len(cell) >= 20) else np.nan,
            })

    # Also test signed vs unsigned L2 norm STRICTLY 5-fold subject-out-of-fold (zero in-sample leakage!)
    folds = n3["fold"].to_numpy(dtype=np.int64)
    oof_l2 = np.full(len(n3), np.nan, dtype=np.float64)
    oof_signed = np.full(len(n3), np.nan, dtype=np.float64)
    oof_ae_flat = np.full(len(n3), np.nan, dtype=np.float64)
    Y_raw = n3[["lzc", "pe", "se", "ae"]].to_numpy(dtype=np.float64)
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        sc_k = StandardScaler().fit(covs[tr])
        sp_k = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(sc_k.transform(covs[tr]))
        Xtr_k = sp_k.transform(sc_k.transform(covs[tr]))
        Xte_k = sp_k.transform(sc_k.transform(covs[te]))
        R_te = np.empty((int(te.sum()), 4), dtype=np.float64)
        for j in range(4):
            mu_j, sd_j = float(Y_raw[tr, j].mean()), max(float(Y_raw[tr, j].std()), 1e-12)
            ytr_j = (Y_raw[tr, j] - mu_j) / sd_j
            yte_j = (Y_raw[te, j] - mu_j) / sd_j
            reg_j = Ridge(alpha=1.0).fit(Xtr_k, ytr_j)
            r_tr = ytr_j - reg_j.predict(Xtr_k)
            r_sd = max(float(np.std(r_tr)), 1e-12)
            R_te[:, j] = (yte_j - reg_j.predict(Xte_k)) / r_sd
        oof_l2[te] = np.sqrt(np.sum(R_te ** 2, axis=1))
        oof_signed[te] = (R_te[:, 0] + R_te[:, 1] - R_te[:, 3]) / np.sqrt(3.0)
        oof_ae_flat[te] = -R_te[:, 3]

    n3["unsigned_l2_norm"] = oof_l2
    n3["signed_instability_idx"] = oof_signed
    n3["axis2_ae_flattening_oof"] = oof_ae_flat

    y_ss = n3["exit_2min"].to_numpy(dtype=np.int64)
    r_ss = n3["rid"].to_numpy()
    auc_unsigned = float(roc_auc_score(y_ss, oof_l2))
    auc_signed = float(roc_auc_score(y_ss, oof_signed))
    auc_ae_flat = float(roc_auc_score(y_ss, oof_ae_flat))
    boot_signed_vs_l2 = subject_bootstrap_auroc_diff(y_ss, oof_l2, oof_signed, r_ss, n_boot=300)
    # Check asymmetric tails of OOF Axis 2: bottom decile (extra steep) vs middle vs top decile (extra flat)
    q = pd.qcut(n3["axis2_ae_flattening_oof"], 10, labels=False)
    tail_rates = {f"decile_{d}": float(n3.loc[q == d, "exit_2min"].mean()) for d in range(10)}
    q_l2 = pd.qcut(n3["unsigned_l2_norm"], 10, labels=False)
    l2_rates = {f"decile_{d}": float(n3.loc[q_l2 == d, "exit_2min"].mean()) for d in range(10)}

    summary = {
        "n_epochs": int(len(n3)),
        "auroc_unsigned_l2_norm": auc_unsigned,
        "auroc_signed_instability_idx": auc_signed,
        "auroc_axis2_ae_flattening_alone": auc_ae_flat,
        "signed_vs_unsigned_boot": boot_signed_vs_l2,
        "axis2_decile_exit_rates": tail_rates,
        "unsigned_l2_decile_exit_rates": l2_rates,
    }
    return pd.DataFrame(grid_rows), summary


def compute_within_subject_auroc(y: np.ndarray, oof_preds: dict[str, np.ndarray], rids: np.ndarray) -> dict:
    """Evaluate strictly within-subject AUROC (separately inside each night with >=3 exit and >=3 stay epochs)
    to reduce the influence of between-subject baseline differences.
    """
    df_idx = pd.DataFrame({"rid": rids, "y": y})
    groups = [np.asarray(idx, dtype=np.int64) for _, idx in df_idx.groupby("rid", sort=False).groups.items()]
    valid_groups = [g for g in groups if (y[g].sum() >= 3) and ((len(g) - y[g].sum()) >= 3)]
    per_model = {}
    subj_scores = {}
    for mname, p in oof_preds.items():
        vals = np.array([roc_auc_score(y[g], p[g]) for g in valid_groups], dtype=np.float64)
        subj_scores[mname] = vals
        per_model[mname] = {
            "n_nights": int(len(vals)),
            "mean_within_subj_auroc": float(np.mean(vals)),
            "median_within_subj_auroc": float(np.median(vals)),
            "iqr_within_subj_auroc": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
            "frac_gt_05": float(np.mean(vals > 0.5)),
        }
    paired = {}
    for a, b in [
        ("M0_Depth_Causal", "M1_Depth_Plus_AE"),
        ("M1_Depth_Plus_AE", "M2_Depth_AE_Complexity"),
        ("M0_Depth_Causal", "M4_CausalDeep_Only"),
        ("M0_Depth_Causal", "M5_CausalDeep_Plus_Phys"),
        ("M4_CausalDeep_Only", "M5_CausalDeep_Plus_Phys"),
    ]:
        if a in subj_scores and b in subj_scores:
            d = subj_scores[b] - subj_scores[a]
            _, pw = stats.wilcoxon(d)
            paired[f"{b}_vs_{a}"] = {
                "mean_delta": float(np.mean(d)),
                "median_delta": float(np.median(d)),
                "wilcoxon_p": float(pw),
                "frac_improved": float(np.mean(d > 0)),
            }
    return {"per_model": per_model, "paired_within_subject_tests": paired}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[Exp4] Loading SHHS-1 features + OOF stager probabilities...", flush=True)
    df = load_shhs1_merged(args.features, args.stagers)

    # Filter to valid N3 epochs with sp_err <= 0.15 and valid exit_2min
    n3 = df[(df["stage"] == 3) & (df["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    has_deep = "causal_p_n3" in n3.columns and n3["causal_p_n3"].notna().mean() > 0.8

    req_cols = DEPTH_CAUSAL + AE_SIGNED + COMPLEXITY_SIGNED + (DEEP_CAUSAL if has_deep else [])
    n3_clean = n3.dropna(subset=req_cols).copy()
    print(f"[Exp4] Clean SHHS-1 N3 rows for hazard modeling: {len(n3_clean):,} across {n3_clean['rid'].nunique():,} nights (has_deep={has_deep})", flush=True)

    results = {"n_epochs": int(len(n3_clean)), "n_nights": int(n3_clean["rid"].nunique()), "models": {}, "comparisons": {}}
    oof_preds = {}

    model_specs = {
        "M0_Depth_Causal": DEPTH_CAUSAL,
        "M1_Depth_Plus_AE": DEPTH_CAUSAL + AE_SIGNED,
        "M2_Depth_AE_Complexity": DEPTH_CAUSAL + AE_SIGNED + COMPLEXITY_SIGNED,
    }
    if has_deep:
        model_specs["M4_CausalDeep_Only"] = ["tso_min", "elapsed_bout_min"] + DEEP_CAUSAL
        model_specs["M5_CausalDeep_Plus_Phys"] = DEPTH_CAUSAL + AE_SIGNED + DEEP_CAUSAL
        model_specs["M6_Full_Causal"] = DEPTH_CAUSAL + AE_SIGNED + COMPLEXITY_SIGNED + DEEP_CAUSAL

    for mname, cols in model_specs.items():
        p, met = eval_oof_logistic(n3_clean, cols, "exit_2min")
        oof_preds[mname] = p
        results["models"][mname] = met
        print(f"  [2-min exit] {mname:26s}: AUROC={met['auroc']:.4f} AUPRC={met['auprc']:.4f} Brier={met['brier']:.4f}", flush=True)

    # Subject-clustered bootstrap CIs & paired delta-AUROC tests
    y_bin = n3_clean["exit_2min"].to_numpy(dtype=np.int64)
    rids_arr = n3_clean["rid"].to_numpy()
    for pair in [
        ("M0_Depth_Causal", "M1_Depth_Plus_AE"),
        ("M1_Depth_Plus_AE", "M2_Depth_AE_Complexity"),
        ("M0_Depth_Causal", "M4_CausalDeep_Only"),
        ("M0_Depth_Causal", "M5_CausalDeep_Plus_Phys"),
        ("M4_CausalDeep_Only", "M5_CausalDeep_Plus_Phys"),
    ]:
        if pair[0] in oof_preds and pair[1] in oof_preds:
            diff = subject_bootstrap_auroc_diff(y_bin, oof_preds[pair[0]], oof_preds[pair[1]], rids_arr, n_boot=300)
            results["comparisons"][f"{pair[1]}_vs_{pair[0]}"] = diff
            print(f"  [Boot] {pair[1]} vs {pair[0]}: delta={diff['delta_auroc']:+.4f} CI95={diff['delta_ci95']} p={diff['p_boot']:.4g}", flush=True)

    # Strictly within-subject night-by-night AUROC (rules out between-subject trait confounding!)
    results["within_subject_auroc"] = compute_within_subject_auroc(y_bin, oof_preds, rids_arr)
    for mn, wm in results["within_subject_auroc"]["per_model"].items():
        print(f"  [Within-Subj] {mn:26s}: mean={wm['mean_within_subj_auroc']:.4f} median={wm['median_within_subj_auroc']:.4f} (n={wm['n_nights']})", flush=True)

    # Secondary horizons (30s, 5min), Post-entry >=5min sensitivity, Artifact-controlled, Destination-stratified
    results["sensitivities"] = {}
    for label, sub_df, tgt in [
        ("horizon_30s", n3_clean[n3_clean["exit_30s"].isin([0, 1])], "exit_30s"),
        ("horizon_5min", n3_clean[n3_clean["exit_5min"].isin([0, 1])], "exit_5min"),
        ("post_entry_ge5min", n3_clean[n3_clean["elapsed_bout_min"] >= 5.0], "exit_2min"),
        ("dest_N2_vs_stay", n3_clean[(n3_clean["exit_2min"] == 0) | (n3_clean["exit_dest"] == 2)], "exit_2min"),
        ("dest_N1W_vs_stay", n3_clean[(n3_clean["exit_2min"] == 0) | (n3_clean["exit_dest"].isin([0, 1]))], "exit_2min"),
    ]:
        if len(sub_df) < 500:
            continue
        s_res = {}
        for mn in ("M0_Depth_Causal", "M1_Depth_Plus_AE", "M2_Depth_AE_Complexity", "M4_CausalDeep_Only", "M5_CausalDeep_Plus_Phys"):
            if mn in model_specs:
                _, m_s = eval_oof_logistic(sub_df, model_specs[mn], tgt)
                s_res[mn] = {"auroc": m_s["auroc"], "auprc": m_s["auprc"], "brier": m_s["brier"], "n": m_s["n_rows"], "rate": m_s["event_rate"]}
        results["sensitivities"][label] = s_res

    # Artifact-controlled sensitivity
    n3_art = n3_clean.dropna(subset=ARTIFACT_COVS)
    if len(n3_art) > 500:
        _, m0a = eval_oof_logistic(n3_art, DEPTH_CAUSAL + ARTIFACT_COVS, "exit_2min")
        _, m1a = eval_oof_logistic(n3_art, DEPTH_CAUSAL + ARTIFACT_COVS + AE_SIGNED, "exit_2min")
        s_art = {"M0_Art": m0a["auroc"], "M1_Art_Plus_AE": m1a["auroc"]}
        if has_deep:
            _, m5a = eval_oof_logistic(n3_art, DEPTH_CAUSAL + ARTIFACT_COVS + AE_SIGNED + DEEP_CAUSAL, "exit_2min")
            s_art["M5_Art_Deep_AE"] = m5a["auroc"]
        results["sensitivities"]["artifact_controlled"] = s_art

    # IAAFT Nonlinear Excess Causal Hazard Test (500-night subset!)
    n3_nl = n3_clean[n3_clean["iaaft_computed"] == 1].dropna(subset=NL_EXCESS)
    if len(n3_nl) > 500:
        p1, m1_nl = eval_oof_logistic(n3_nl, DEPTH_CAUSAL + AE_SIGNED, "exit_2min")
        p2, m2_nl = eval_oof_logistic(n3_nl, DEPTH_CAUSAL + AE_SIGNED + NL_EXCESS, "exit_2min")
        p3, m3_nl = eval_oof_logistic(n3_nl, DEPTH_CAUSAL + AE_SIGNED + COMPLEXITY_SIGNED, "exit_2min")
        diff_nl = subject_bootstrap_auroc_diff(n3_nl["exit_2min"].to_numpy(), p1, p2, n3_nl["rid"].to_numpy(), n_boot=300)
        results["iaaft_nonlinear_hazard_test"] = {
            "n_epochs": int(len(n3_nl)), "n_nights": int(n3_nl["rid"].nunique()),
            "M1_Depth_AE": m1_nl, "M1_Plus_NL_Excess": m2_nl, "M2_Depth_AE_Complexity": m3_nl,
            "delta_NL_excess_vs_M1": diff_nl,
        }
        print(f"  [IAAFT Hazard] M1={m1_nl['auroc']:.4f} vs M1+NL_excess={m2_nl['auroc']:.4f} (delta={diff_nl['delta_auroc']:+.4f}, p={diff_nl['p_boot']:.4g})", flush=True)

    # Exit-aligned real-time causal trajectories
    traj_df = compute_exit_aligned_trajectories(n3_clean)
    traj_df.to_csv(args.out / "exp4_shhs1_exit_aligned_trajectories.csv", index=False)

    # 2D Signed State Space & Signed vs Unsigned L2 norm comparison
    grid_df, ss_summary = compute_2d_statespace_hazard(n3_clean)
    grid_df.to_csv(args.out / "exp4_shhs1_2d_statespace_grid.csv", index=False)
    results["statespace_and_signed_vs_unsigned"] = ss_summary
    print(f"  [Signed vs Unsigned] Unsigned L2 AUROC={ss_summary['auroc_unsigned_l2_norm']:.4f} vs Signed idx={ss_summary['auroc_signed_instability_idx']:.4f} vs AE flat alone={ss_summary['auroc_axis2_ae_flattening_alone']:.4f}", flush=True)

    (args.out / "exp4_causal_hazard_results.json").write_text(json.dumps(results, indent=2))
    print(f"[Exp4] DONE in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
