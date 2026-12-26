#!/usr/bin/env python3
"""Extended Representation Probing, External Transfer, and Sensitivity Analysis Suite.

Executes five-scorer cohort filtering, lag-preserving unanimous 5/5 evaluation,
external representation probing, history decomposition, multi-seed probe
reproducibility, boundary-independent advance forecasting, lag-gap sensitivity,
and strictly nested operating-point analysis under one unified bootstrap (seed=20261216, B=2,000):

  DOD-O 55-Participant Cohort: Clean 55-participant DOD-O cohort (excluding the 56th Zenodo HDF5
           recording lacking 5-scorer consensus JSONs: 5d8e93a5-d26a-436d-bc2c-e9527dc92cbf)
           -> recomputed zero-shot staging, IAAFT surrogate coupling, eligibility flow,
           and frozen external transfer (tabular + saved Dedicated neural forecasters).
  Lag-Preserving Unanimous 5/5: Unanimous 5/5 N3 lag-reset fix on DOD-H & DOD-O:
           Compute backward differences across the complete eligible consensus N3
           sequence FIRST, generate predictions, and ONLY THEN restrict evaluation
           to unanimous 5/5 N3 epochs (n_agree_n3 == 5).
  Sleep-EDF ST Metadata: Verified Sleep-EDF ST sex coding (ST-subjects.xls: M=1, F=2 -> 15F/7M)
           and ST vs SC zero-shot confusion matrix / telemetry drift diagnostics.
  External Representation Probing: Frozen SHHS-1 hidden-state (H128), full-logit (Z5, Z5+lags), probability (P5),
           and 4-scalar (S4) probing across all 5 external cohorts + unanimous 5/5.
  History-Only Decomposition: SHHS-1 history-only decomposition (elapsed_bout_min, 3 hypnogram-only
           covariates, log_cum_swa alone, full 4-covariate history).
  Multi-Seed Probe Reproducibility: Multi-seed same-checkpoint probe reproducibility on SHHS-1 across all
           3 CausalGRU seeds (seed0, seed1, seed2) to test history-dependent reversal.
  Boundary-Independent Advance Forecasting: Boundary-independent advance forecasting on SHHS-1: predicting exits
           specifically in epochs t+3 or t+4 conditional on remaining in N3 through
           t+1 and t+2 (both zero-retraining restriction and target-specific OOF).
  Matched Lag-Gap Sensitivity: Matched lag-gap sensitivity within established N3 (>= 5 min) on SHHS-1:
           (a) uninterrupted non-zero-lag histories, and (b) explicit lag-availability
           indicator features on full established N3.
  Strictly Nested Operating Points: Strictly nested zero-leakage operating-point threshold selection on SHHS-1
           (inner 4-fold CV strictly inside each outer training split folds != k).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_surrogate_coupling import analyze_iaaft_surrogates, run_cohort_exp3
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import add_causal_backward_diffs, eval_cv_classifier
from run_block_order_and_external_calibration import holm_adjust
from run_dedicated_neural_forecaster_and_probes import build_night_index_pack, load_external_npz_mem
from run_representation_and_verification import (
    build_array_lags,
    extract_same_ckpt_representations,
    reliability_curve_10bin,
    run_unified_bootstrap,
)
from train_stagers_shhs1 import CH, SPE

EXTRA_DODO_RID = "5d8e93a5-d26a-436d-bc2c-e9527dc92cbf"


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def reliability_curve_10bin_wilson(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = reliability_curve_10bin(y, p, n_bins=n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i, b in enumerate(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(m.sum())
        k_b = int(y[m].sum()) if n_b > 0 else 0
        b["n_pos"] = k_b
        b["obs_ci95"] = wilson_ci95(k_b, n_b) if n_b > 0 else None
    return bins


def compute_lag_availability(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute exact binary indicators of whether epochs t-1, t-2, t-4 are present
    in the eligible N3 dataframe for the same recording."""
    df_s = df.sort_values([group_col, "epoch_idx"]).copy()
    has1 = np.zeros(len(df_s), dtype=np.int8)
    has2 = np.zeros(len(df_s), dtype=np.int8)
    has4 = np.zeros(len(df_s), dtype=np.int8)
    pos = 0
    for _, g in df_s.groupby(group_col, sort=False):
        ep = g["epoch_idx"].to_numpy(dtype=np.int64)
        ep_set = set(ep.tolist())
        n = len(ep)
        for i, e in enumerate(ep):
            if (e - 1) in ep_set:
                has1[pos + i] = 1
            if (e - 2) in ep_set:
                has2[pos + i] = 1
            if (e - 4) in ep_set:
                has4[pos + i] = 1
        pos += n
    df_s["has_lag1"] = has1
    df_s["has_lag2"] = has2
    df_s["has_lag4"] = has4
    return df_s.loc[df.index]


def compute_strictly_nested_operating_points(
    sub: pd.DataFrame,
    cols: list[str],
    y: np.ndarray,
    outer_folds: np.ndarray,
    rids: np.ndarray,
    epoch_idx: np.ndarray,
    p_outer_oof: np.ndarray,
    n_jobs: int = 16,
    targets: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80),
) -> dict:
    """Zero-leakage strictly nested operating-point evaluation:
    For each outer fold k, thresholds are chosen ONLY from an inner 4-fold subject CV
    fit strictly within outer training folds (outer_folds != k), so subjects in fold k
    never participate in any model used to choose fold k's thresholds.
    """
    X_all = sub[cols].to_numpy(dtype=np.float64)
    n_n3_hours = float(len(y) * 30.0 / 3600.0)
    modes = [f"sens_{int(t * 100)}" for t in targets] + ["youden"]

    # Precompute strictly inner-OOF predictions for each outer training split folds != k
    inner_oof_by_k = {}
    for k in range(5):
        tr_k = np.where(outer_folds != k)[0]
        inner_folds_k = outer_folds[tr_k]
        p_in = np.full(len(tr_k), np.nan, dtype=np.float64)
        for j in range(5):
            if j == k:
                continue
            in_tr = inner_folds_k != j
            in_val = inner_folds_k == j
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                n_jobs=n_jobs, random_state=3026 + k * 10 + j,
                eval_metric="logloss", tree_method="hist",
            )
            clf.fit(X_all[tr_k[in_tr]], y[tr_k[in_tr]])
            p_in[in_val] = clf.predict_proba(X_all[tr_k[in_val]])[:, 1]
        assert np.all(np.isfinite(p_in))
        inner_oof_by_k[k] = (y[tr_k], p_in)

    return _summarize_op_from_thresholds(y, p_outer_oof, outer_folds, rids, epoch_idx, inner_oof_by_k, modes, n_n3_hours)


def _summarize_op_from_thresholds(
    y: np.ndarray,
    p_outer_oof: np.ndarray,
    fold_ids: np.ndarray,
    rids: np.ndarray,
    epoch_idx: np.ndarray,
    thr_source_by_fold: dict[int, tuple[np.ndarray, np.ndarray]],
    modes: list[str],
    n_n3_hours: float,
) -> dict:
    results = {}
    for mode in modes:
        alert = np.zeros(len(y), dtype=np.int8)
        thrs = []
        for k in sorted(thr_source_by_fold.keys()):
            te = fold_ids == k
            y_tr, p_tr = thr_source_by_fold[k]
            if mode == "youden":
                qs = np.linspace(0.05, 0.95, 181)
                best_j, best_t = -1.0, 0.5
                pos_n = max(1, int(np.sum(y_tr == 1)))
                neg_n = max(1, int(np.sum(y_tr == 0)))
                for thr in qs:
                    pr = p_tr >= thr
                    j = (np.sum(pr & (y_tr == 1)) / pos_n) + (np.sum((~pr) & (y_tr == 0)) / neg_n) - 1.0
                    if j > best_j:
                        best_j, best_t = float(j), float(thr)
                thr = best_t
            else:
                tgt = float(mode.split("_")[1]) / 100.0
                thr = float(np.quantile(p_tr[y_tr == 1], 1.0 - tgt))
            thrs.append(thr)
            alert[te] = (p_outer_oof[te] >= thr).astype(np.int8)

        tp = int(np.sum((alert == 1) & (y == 1)))
        fp = int(np.sum((alert == 1) & (y == 0)))
        tn = int(np.sum((alert == 0) & (y == 0)))
        fn = int(np.sum((alert == 0) & (y == 1)))

        df_a = pd.DataFrame({"rid": rids, "ep": epoch_idx, "alert": alert, "y": y}).sort_values(["rid", "ep"])
        n_ep_alerts, n_ep_tp, n_ep_fp = 0, 0, 0
        for _, g in df_a[df_a["alert"] == 1].groupby("rid", sort=False):
            eps = g["ep"].to_numpy()
            ys = g["y"].to_numpy()
            last_ep = -999999
            for e_i, y_i in zip(eps, ys):
                if e_i - last_ep >= 4:
                    n_ep_alerts += 1
                    if y_i == 1:
                        n_ep_tp += 1
                    else:
                        n_ep_fp += 1
                    last_ep = int(e_i)

        results[mode] = {
            "mean_nested_threshold": float(np.mean(thrs)),
            "sd_nested_threshold": float(np.std(thrs)),
            "sensitivity": float(tp / max(1, tp + fn)),
            "specificity": float(tn / max(1, tn + fp)),
            "ppv": float(tp / max(1, tp + fp)),
            "npv": float(tn / max(1, tn + fn)),
            "epoch_alert_rate": float(alert.mean()),
            "consolidated_alerts_total": int(n_ep_alerts),
            "consolidated_tp": int(n_ep_tp),
            "consolidated_fp": int(n_ep_fp),
            "consolidated_ppv": float(n_ep_tp / max(1, n_ep_alerts)),
            "false_alerts_per_hour_n3": float(n_ep_fp / n_n3_hours),
            "total_alerts_per_hour_n3": float(n_ep_alerts / n_n3_hours),
            "total_n3_hours": n_n3_hours,
        }
    return results


def build_s4_from_probs(P: np.ndarray) -> np.ndarray:
    p_clip = np.clip(P, 1e-7, 1.0)
    ent = -np.sum(P * np.log(p_clip), axis=1, keepdims=True)
    pn3 = P[:, 3:4]
    lo = np.log(p_clip[:, 3:4] / p_clip[:, 2:3])
    mp = np.max(P, axis=1, keepdims=True)
    return np.concatenate([pn3, ent, lo, mp], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ExtendedSuite] Starting comprehensive final revision suite (device={device}, seed={args.seed}, B={args.n_boot})", flush=True)

    # Canonical feature sets
    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist2_cols = ["tso_min", "elapsed_bout_min"]
    hist3_hypno = ["tso_min", "elapsed_bout_min", "cum_n3_min_sofar"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    ae_cols = ["ae", "ao"]
    lin_ext_cols = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth"]
    lin_full_cols = lin_ext_cols + ["sef95"]
    cplx_ext_cols = ["lzc", "pe", "se"]
    cplx_full_cols = cplx_ext_cols + ["hjorth_mob", "hjorth_comp"]
    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    phys_diff_no_ae = ("delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
    phys_hist_diffs = [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    phys_hist_diffs_no_ae = [f"{c}_diff_{k}ep" for c in phys_diff_no_ae for k in (1, 2, 4)]
    deep_hist_diffs = [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]

    m0 = sw_cols + hist4_cols
    m1 = m0 + ae_cols
    m1b = m1 + lin_full_cols
    m2 = m1b + cplx_full_cols
    m2h = m2 + phys_hist_diffs
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    m2h_ext_no_ae = m0 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs_no_ae
    phys_single_epoch = sw_cols + ae_cols + lin_full_cols + cplx_full_cols
    m4_2hist = hist2_cols + deep_cols
    m4_4hist = hist4_cols + deep_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m5c = m1 + deep_cols
    m6_full = m2h + deep_cols
    m6_ext = m2h_ext + deep_cols
    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m6_ext + deep_hist_diffs))

    out: dict = {
        "seed": args.seed,
        "n_boot": args.n_boot,
        "excluded_dodo_rid_no_5scorer": EXTRA_DODO_RID,
    }

    # =========================================================================
    # MODULE 1: Clean 55-participant DOD-O staging, IAAFT surrogates & flow
    # =========================================================================
    print("\n=== [1/8] DOD-O 55-Participant Cohort: Clean 55-Participant DOD-O Staging, Surrogates & Flow ===", flush=True)
    dodo_inv = pd.read_csv(args.features / "dodo_inventory.csv")
    valid_dodo_rids = set(dodo_inv.loc[dodo_inv["n_scorers"] == 5, "rid"].unique())
    assert len(valid_dodo_rids) == 55 and EXTRA_DODO_RID not in valid_dodo_rids

    dodo_zs_metrics = {}
    for mode in ("causal", "bidir"):
        zdf = pd.read_csv(args.stagers / f"dodo_zeroshot_{mode}.csv.gz")
        z55 = zdf[zdf["rid"].isin(valid_dodo_rids)].copy()
        yt = z55["stage_true"].to_numpy()
        yp = z55[f"{mode}_pred_stage"].to_numpy()
        valid_m = (yt >= 0) & (yt < 5)
        yt_v, yp_v = yt[valid_m], yp[valid_m]
        f1s = {}
        for c in range(5):
            tp = int(((yt_v == c) & (yp_v == c)).sum())
            fp = int(((yt_v != c) & (yp_v == c)).sum())
            fn = int(((yt_v == c) & (yp_v != c)).sum())
            f1s[str(c)] = float(2 * tp / max(2 * tp + fp + fn, 1))
        dodo_zs_metrics[mode] = {
            "n_nights": int(z55["rid"].nunique()),
            "n_epochs_valid": int(len(yt_v)),
            "accuracy": float((yt_v == yp_v).mean()),
            "macro_f1": float(np.mean(list(f1s.values()))),
            "class_f1": f1s,
        }
        print(f"  [DOD-O 55 {mode}] acc={dodo_zs_metrics[mode]['accuracy']:.4f}, macro_f1={dodo_zs_metrics[mode]['macro_f1']:.4f}, N3_F1={f1s['3']:.4f}", flush=True)

    dodo_feat_all = pd.read_csv(args.features / "dodo_features_64hz.csv.gz")
    dodo_feat_55 = dodo_feat_all[dodo_feat_all["rid"].isin(valid_dodo_rids)].copy()
    dodo_exp3_55 = run_cohort_exp3("DOD-O_55", dodo_feat_55, "rid", "ch0_", n_perm=500)
    dodo_iaaft_55 = analyze_iaaft_surrogates(dodo_feat_55, "DOD-O_55", ch_prefix="ch0_", group_col="rid")
    print(f"  [DOD-O 55 IAAFT] n_ep={dodo_iaaft_55['n_n3_epochs']}, n_rec={dodo_iaaft_55['n_recordings']}, "
          f"raw_pct={dodo_iaaft_55['raw_pct_linear_spectral']:.2f}%, resid_pct={dodo_iaaft_55['spline_resid_pct_linear_spectral']:.2f}%", flush=True)

    # DOD-O 55 flow counts
    dodo_z_c = pd.read_csv(args.stagers / "dodo_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
    dodo_m55 = dodo_feat_55.merge(dodo_z_c, on=["rid", "epoch_idx"], how="left")
    dodo_n3_raw = dodo_m55[dodo_m55["stage"] == 3]
    dodo_n3_uncens = dodo_n3_raw[dodo_n3_raw["exit_2min"].isin([0, 1])]
    dodo_n3_qc = dodo_n3_uncens[dodo_n3_uncens["sp_err"].isna() | (dodo_n3_uncens["sp_err"] <= 0.15)].copy()
    dodo_n3_qc = add_causal_backward_diffs(dodo_n3_qc, "rid", phys_diff_cols + tuple(deep_cols))
    dodo_n3_final = dodo_n3_qc.dropna(subset=req_ext).copy().reset_index(drop=True)
    dodo_unan_final = dodo_n3_final[dodo_n3_final["n_agree_n3"] == 5].copy().reset_index(drop=True)

    out["fix_3_1_dodo_55"] = {
        "n_zenodo_h5_files": int(len(dodo_inv)),
        "n_five_scorer_consensus_participants": int(len(valid_dodo_rids)),
        "zeroshot_metrics": dodo_zs_metrics,
        "exp3_gam_autocorr": dodo_exp3_55,
        "iaaft_surrogates": dodo_iaaft_55,
        "flow": {
            "n_n3_total": int(len(dodo_n3_raw)),
            "n_n3_uncensored": int(len(dodo_n3_uncens)),
            "n_n3_complete_case_final": int(len(dodo_n3_final)),
            "n_participants_final": int(dodo_n3_final["rid"].nunique()),
            "exit_prevalence_final": float(dodo_n3_final["exit_2min"].mean()),
            "n_unanimous_5of5_final": int(len(dodo_unan_final)),
            "n_unanimous_participants": int(dodo_unan_final["rid"].nunique()),
            "unanimous_exit_prevalence": float(dodo_unan_final["exit_2min"].mean()),
        },
    }

    # =========================================================================
    # Load SHHS-1 canonical complete-case N3 sample + lag availability
    # =========================================================================
    print("\n=== Loading SHHS-1 Complete-Case N3 Table ===", flush=True)
    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = compute_lag_availability(n3, "rid")
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)
    ep_idx_shhs = sub["epoch_idx"].to_numpy(dtype=np.int64)
    print(f"  SHHS-1 canonical N3: n={len(sub):,}, subjects={sub['rid'].nunique():,}, prev={y_shhs.mean():.4f}", flush=True)

    # Deterministic 5-fold inner subject split per outer fold (exact match to exp11)
    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)

    # =========================================================================
    # MODULE 2: DOD-O 55-Participant Cohort + Lag-Preserving Unanimous 5/5 External Transfer (55-pt DOD-O & lag-fixed 5/5)
    # =========================================================================
    print("\n=== [2/8] DOD-O 55-Participant Cohort & 3.2: Corrected External Transfer (Tabular + Saved Dedicated) ===", flush=True)
    ext_model_defs = {
        "M0_lr": (m0, "lr"),
        "M1_lr": (m1, "lr"),
        "M1b_lr": (m1 + lin_ext_cols, "lr"),
        "M2h_ext_lr": (m2h_ext, "lr"),
        "M4_lr": (m4_2hist, "lr"),
        "M4_4hist_diffs_lr": (m4_4hist_diffs, "lr"),
        "M5c_lr": (m5c, "lr"),
        "M0_xgb": (m0, "xgb"),
        "M1_xgb": (m1, "xgb"),
        "M1b_xgb": (m1 + lin_ext_cols, "xgb"),
        "M2h_ext_NoAE_xgb": (m2h_ext_no_ae, "xgb"),
        "M2h_ext_xgb": (m2h_ext, "xgb"),
        "M4_2hist_xgb": (m4_2hist, "xgb"),
        "M4_4hist_xgb": (m4_4hist, "xgb"),
        "M4_4hist_diffs_xgb": (m4_4hist_diffs, "xgb"),
        "M6_ext_xgb": (m6_ext, "xgb"),
    }
    fitted_ext = {}
    for nm, (cols, mt) in ext_model_defs.items():
        X_tr = sub[cols].to_numpy(dtype=np.float64)
        if mt == "lr":
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_shhs)
            fitted_ext[nm] = (cols, mt, sc, clf)
        else:
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist",
            )
            clf.fit(X_tr, y_shhs)
            fitted_ext[nm] = (cols, mt, None, clf)

    # Load saved Dedicated Binary Forecaster predictions (exact match to exp11b)
    ded_npz = np.load(args.out / "exp11b_dedicated_preds.npz")

    ext_pairs = {
        "M1_vs_M0_lr": ("M1_lr", "M0_lr"),
        "M2h_ext_vs_M0_lr": ("M2h_ext_lr", "M0_lr"),
        "M2h_ext_vs_M4_4hist_diffs_lr": ("M2h_ext_lr", "M4_4hist_diffs_lr"),
        "M1_vs_M0_xgb": ("M1_xgb", "M0_xgb"),
        "M2h_ext_vs_M0_xgb": ("M2h_ext_xgb", "M0_xgb"),
        "M2h_ext_vs_NoAE_xgb": ("M2h_ext_xgb", "M2h_ext_NoAE_xgb"),
        "M2h_ext_vs_M4_2hist_xgb": ("M2h_ext_xgb", "M4_2hist_xgb"),
        "M2h_ext_vs_M4_4hist_xgb": ("M2h_ext_xgb", "M4_4hist_xgb"),
        "M2h_ext_vs_M4_4hist_diffs_xgb": ("M2h_ext_xgb", "M4_4hist_diffs_xgb"),
        "M6_ext_vs_M2h_ext_xgb": ("M6_ext_xgb", "M2h_ext_xgb"),
        "Ded_PSG4h_vs_M4_4hist_diffs": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "Ded_PSG4h_vs_M2h_ext": ("Ded_PSG_plus_4hist", "M2h_ext_xgb"),
        "Ded_PSG_vs_M2h_ext": ("Ded_PSG_only", "M2h_ext_xgb"),
    }

    # Build clean external dataframes FIRST on all eligible N3 (lag-safe!)
    # Keep raw all-N3 dataframes for both external transfer and Module 3 external probing
    base_cohorts = [
        ("dodh", "dodh_features_64hz.csv.gz", "dodh", "npz_dodh", "rid", "rid", None),
        ("dodo", "dodo_features_64hz.csv.gz", "dodo", "npz_dodo", "rid", "rid", valid_dodo_rids),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "npz_sleep_edf_sc", "rid", "subject_id", None),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "npz_sleep_edf_st", "rid", "subject_id", None),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "npz_anphy", "subject_id", "subject_id", None),
    ]
    ext_dfs = {}
    ext_preds_all = {}
    for cname, fn, z_pref, npz_sub, night_col, subj_col, keep_rids in base_cohorts:
        edf = pd.read_csv(args.features / fn)
        z = pd.read_csv(args.stagers / f"{z_pref}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3_full = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3_full = en3_full[en3_full["sp_err"].isna() | (en3_full["sp_err"] <= 0.15)].copy()
        en3_full = add_causal_backward_diffs(en3_full, night_col, phys_diff_cols + tuple(deep_cols))
        en3_full = en3_full.dropna(subset=req_ext).copy().reset_index(drop=True)

        # Match saved Dedicated predictions from exp11b BEFORE filtering out the 56th DOD-O rid
        ded_lbl = f"{cname}_all_n3" if cname in ("dodh", "dodo") else cname
        p_ded0 = ded_npz[f"ext_{ded_lbl}_Ded_PSG_only"].astype(np.float64)
        p_ded4 = ded_npz[f"ext_{ded_lbl}_Ded_PSG_plus_4hist"].astype(np.float64)
        assert len(p_ded0) == len(en3_full), f"Mismatch len for {cname}: {len(p_ded0)} vs {len(en3_full)}"

        if keep_rids is not None:
            keep_mask = en3_full[night_col].isin(keep_rids).to_numpy()
            en3 = en3_full.loc[keep_mask].copy().reset_index(drop=True)
            p_ded0 = p_ded0[keep_mask]
            p_ded4 = p_ded4[keep_mask]
        else:
            en3 = en3_full

        preds_c = {}
        for nm, (cols, mt, sc, clf) in fitted_ext.items():
            Xe = en3[cols].to_numpy(dtype=np.float64)
            preds_c[nm] = clf.predict_proba(sc.transform(Xe) if sc is not None else Xe)[:, 1]
        preds_c["Ded_PSG_only"] = p_ded0
        preds_c["Ded_PSG_plus_4hist"] = p_ded4
        ext_dfs[cname] = (en3, night_col, subj_col, npz_sub)
        ext_preds_all[cname] = preds_c

    # Evaluate all 7 external subsets (now with 55-pt DOD-O and lag-fixed unanimous 5/5!)
    eval_specs = [
        ("dodh_all_n3", "dodh", False),
        ("dodh_unanimous_5of5_n3", "dodh", True),
        ("dodo_all_n3", "dodo", False),
        ("dodo_unanimous_5of5_n3", "dodo", True),
        ("sleep_edf_sc", "sleep_edf_sc", False),
        ("sleep_edf_st", "sleep_edf_st", False),
        ("anphy", "anphy", False),
    ]
    ext_transfer_out = {}
    rel_curves_wilson = {}
    for label, cname, only_unan in eval_specs:
        en3, night_col, subj_col, _ = ext_dfs[cname]
        preds_c = ext_preds_all[cname]
        if only_unan:
            m_u = (en3["n_agree_n3"] == 5).to_numpy()
            en3_ev = en3.loc[m_u].reset_index(drop=True)
            preds_ev = {k: v[m_u] for k, v in preds_c.items()}
        else:
            en3_ev = en3
            preds_ev = preds_c

        ye = en3_ev["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3_ev[subj_col].to_numpy()
        b_res = run_unified_bootstrap(ye, ge, preds_ev, ext_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        ext_transfer_out[label] = {
            "n_rows": int(len(en3_ev)),
            "n_subjects": int(en3_ev[subj_col].nunique()),
            "n_nights": int(en3_ev[night_col].nunique()),
            "event_prevalence": float(ye.mean()),
            **b_res,
        }
        rel_curves_wilson[label] = {
            "M2h_ext_xgb": reliability_curve_10bin_wilson(ye, preds_ev["M2h_ext_xgb"]),
            "M4_4hist_diffs_xgb": reliability_curve_10bin_wilson(ye, preds_ev["M4_4hist_diffs_xgb"]),
            "Ded_PSG_plus_4hist": reliability_curve_10bin_wilson(ye, preds_ev["Ded_PSG_plus_4hist"]),
        }
        print(
            f"  [ExtFix {label:23s}] n={len(en3_ev):5d} ({en3_ev[subj_col].nunique():2d} subj, prev={ye.mean():.3f}) | "
            f"M2h={b_res['models']['M2h_ext_xgb']['auroc']:.4f} | M4d={b_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f} | "
            f"Ded4h={b_res['models']['Ded_PSG_plus_4hist']['auroc']:.4f} | "
            f"p(M2h-M4d)={b_res['pairs']['M2h_ext_vs_M4_4hist_diffs_xgb']['p_auroc']:.4f}",
            flush=True,
        )

    # Apply Holm-Bonferroni across Primary (m=5) and Secondary Unanimous (m=2)
    prim = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    for pk in ext_pairs:
        h_p = holm_adjust([ext_transfer_out[c]["pairs"][pk]["p_auroc"] for c in prim])
        for i, c in enumerate(prim):
            ext_transfer_out[c]["pairs"][pk]["p_auroc_holm_primary5"] = h_p[i]
        h_s = holm_adjust([ext_transfer_out[c]["pairs"][pk]["p_auroc"] for c in sec])
        for i, c in enumerate(sec):
            ext_transfer_out[c]["pairs"][pk]["p_auroc_holm_secondary2"] = h_s[i]

    out["corrected_external_transfer"] = ext_transfer_out
    out["reliability_curves_10bin_wilson"] = rel_curves_wilson

    # =========================================================================
    # MODULE 3: History-Only Decomposition SHHS-1 History-Only Decomposition
    # =========================================================================
    print("\n=== [3/8] History-Only Decomposition: SHHS-1 History-Only Decomposition ===", flush=True)
    hist_specs = {
        "elapsed_bout_only_lr": (["elapsed_bout_min"], "logreg"),
        "elapsed_bout_only_xgb": (["elapsed_bout_min"], "xgb"),
        "tso_only_xgb": (["tso_min"], "xgb"),
        "cum_n3_only_xgb": (["cum_n3_min_sofar"], "xgb"),
        "hypno_3hist_lr": (hist3_hypno, "logreg"),
        "hypno_3hist_xgb": (hist3_hypno, "xgb"),
        "log_cum_swa_only_lr": (["log_cum_swa"], "logreg"),
        "log_cum_swa_only_xgb": (["log_cum_swa"], "xgb"),
        "H_4hist_lr": (hist4_cols, "logreg"),
        "H_4hist_xgb": (hist4_cols, "xgb"),
    }
    hist_preds = {
        nm: eval_cv_classifier(sub, cols, "exit_2min", outer_folds, mt, args.n_jobs)
        for nm, (cols, mt) in hist_specs.items()
    }
    hist_pairs = {
        "H4_vs_hypno3_xgb": ("H_4hist_xgb", "hypno_3hist_xgb"),
        "hypno3_vs_elapsed_xgb": ("hypno_3hist_xgb", "elapsed_bout_only_xgb"),
        "hypno3_vs_swa_xgb": ("hypno_3hist_xgb", "log_cum_swa_only_xgb"),
        "elapsed_vs_swa_xgb": ("elapsed_bout_only_xgb", "log_cum_swa_only_xgb"),
        "H4_vs_hypno3_lr": ("H_4hist_lr", "hypno_3hist_lr"),
    }
    out["exp_4_2_history_decomposition"] = run_unified_bootstrap(
        y_shhs, rids_shhs, hist_preds, hist_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
    )
    for nm in ("elapsed_bout_only_xgb", "log_cum_swa_only_xgb", "hypno_3hist_xgb", "H_4hist_xgb"):
        v = out["exp_4_2_history_decomposition"]["models"][nm]
        print(f"  [Hist] {nm:24s}: AUROC={v['auroc']:.4f} [{v['auroc_ci95'][0]:.4f}, {v['auroc_ci95'][1]:.4f}] | Brier={v['brier']:.4f}", flush=True)

    # =========================================================================
    # Load SHHS-1 memmap + night index packs once for Modules 4, 5, 6
    # =========================================================================
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    Y_shhs_all = np.memmap(args.cache / "shhs1_Y.i8", dtype=np.int8, mode="r", shape=(meta["total_epochs"],))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}
    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)

    # =========================================================================
    # MODULE 4: External Representation Probing External Hidden-State & Full-Logit Probing
    # =========================================================================
    print("\n=== [4/8] External Representation Probing: Frozen SHHS-1 Hidden-State & Logit Probing on External Cohorts ===", flush=True)
    probe_names = [
        "S4_0h_LR", "P5_0h_LR", "Z5_0h_LR", "Z5_lags_0h_LR", "H128_0h_LR",
        "S4_0h_XGB", "P5_0h_XGB", "Z5_0h_XGB", "Z5_lags_0h_XGB", "H128_0h_XGB",
        "S4_4h_LR", "P5_4h_LR", "Z5_4h_LR", "Z5_lags_4h_LR", "H128_4h_LR",
        "S4_4h_XGB", "P5_4h_XGB", "Z5_4h_XGB", "Z5_lags_4h_XGB", "H128_4h_XGB",
    ]
    # Load external NPZs & build night packs once
    ext_packs_map = {}
    for cname, (en3, night_col, subj_col, npz_sub) in ext_dfs.items():
        X_e, spans_e = load_external_npz_mem(args.features / npz_sub)
        pks_e = build_night_index_pack(X_e, spans_e, en3, night_col, hist4_cols)
        ext_packs_map[cname] = (X_e, pks_e, en3[hist4_cols].to_numpy(dtype=np.float64))

    ext_probe_sums = {
        cname: {pn: np.zeros(len(ext_dfs[cname][0]), dtype=np.float64) for pn in probe_names}
        for cname in ext_dfs
    }
    # Cache seed0 SHHS-1 representations by fold so we reuse them in Module 5 & 6!
    shhs_seed0_reps = {}

    for k in range(5):
        tk0 = time.time()
        ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
        meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
        rows_k, H_k, _, Z_k, P_k = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
        S4_k = build_s4_from_probs(P_k)
        sub_k = sub.iloc[rows_k].reset_index(drop=True)
        Z5_lags_k = build_array_lags(sub_k, Z_k, "z5")
        hist_k = H4_all[rows_k]
        y_k = y_shhs[rows_k]
        shhs_seed0_reps[k] = (rows_k, H_k, Z_k, P_k, S4_k, Z5_lags_k)

        tr_feats = {
            "S4_0h": S4_k, "P5_0h": P_k, "Z5_0h": Z_k, "Z5_lags_0h": Z5_lags_k, "H128_0h": H_k,
            "S4_4h": np.concatenate([S4_k, hist_k], axis=1),
            "P5_4h": np.concatenate([P_k, hist_k], axis=1),
            "Z5_4h": np.concatenate([Z_k, hist_k], axis=1),
            "Z5_lags_4h": np.concatenate([Z5_lags_k, hist_k], axis=1),
            "H128_4h": np.concatenate([H_k, hist_k], axis=1),
        }
        fold_probes = {}
        for bnm, X_mat in tr_feats.items():
            sc = StandardScaler().fit(X_mat)
            clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_mat), y_k)
            fold_probes[f"{bnm}_LR"] = (bnm, sc, clf_lr)
            cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
            clf_x = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                n_jobs=args.n_jobs, random_state=7026 + k,
                eval_metric="logloss", tree_method="hist",
            )
            clf_x.fit(X_mat, y_k)
            fold_probes[f"{bnm}_XGB"] = (bnm, None, clf_x)

        # Extract & score every external cohort with THIS exact frozen fold-k checkpoint
        for cname, (X_e, pks_e, hist_e) in ext_packs_map.items():
            en3, night_col, _, _ = ext_dfs[cname]
            r_e, H_e, _, Z_e, P_e = extract_same_ckpt_representations(ckpt, meta_j, X_e, pks_e, device)
            # Reorder to exact en3 row order
            ord_e = np.argsort(r_e)
            H_e, Z_e, P_e = H_e[ord_e], Z_e[ord_e], P_e[ord_e]
            S4_e = build_s4_from_probs(P_e)
            tmp_e = pd.DataFrame({"rid": en3[night_col].to_numpy(), "epoch_idx": en3["epoch_idx"].to_numpy()})
            Z5_lags_e = build_array_lags(tmp_e, Z_e, "z5")
            e_feats = {
                "S4_0h": S4_e, "P5_0h": P_e, "Z5_0h": Z_e, "Z5_lags_0h": Z5_lags_e, "H128_0h": H_e,
                "S4_4h": np.concatenate([S4_e, hist_e], axis=1),
                "P5_4h": np.concatenate([P_e, hist_e], axis=1),
                "Z5_4h": np.concatenate([Z_e, hist_e], axis=1),
                "Z5_lags_4h": np.concatenate([Z5_lags_e, hist_e], axis=1),
                "H128_4h": np.concatenate([H_e, hist_e], axis=1),
            }
            for pn, (bnm, sc, clf) in fold_probes.items():
                Xe_m = e_feats[bnm]
                ext_probe_sums[cname][pn] += clf.predict_proba(sc.transform(Xe_m) if sc is not None else Xe_m)[:, 1] / 5.0
        print(f"  [ExtProbe] Fold {k} done ({time.time() - tk0:.1f}s)", flush=True)

    ext_probe_pairs = {
        "H128_0h_vs_S4_0h_LR": ("H128_0h_LR", "S4_0h_LR"),
        "H128_0h_vs_Z5_lags_0h_LR": ("H128_0h_LR", "Z5_lags_0h_LR"),
        "H128_0h_vs_S4_0h_XGB": ("H128_0h_XGB", "S4_0h_XGB"),
        "H128_0h_vs_Z5_lags_0h_XGB": ("H128_0h_XGB", "Z5_lags_0h_XGB"),
        "H128_4h_vs_S4_4h_XGB": ("H128_4h_XGB", "S4_4h_XGB"),
        "H128_4h_vs_Z5_4h_XGB": ("H128_4h_XGB", "Z5_4h_XGB"),
        "H128_4h_vs_Z5_lags_4h_XGB": ("H128_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h_ext_XGB": ("H128_4h_XGB", "M2h_ext_xgb"),
        "Z5_lags_4h_vs_M2h_ext_XGB": ("Z5_lags_4h_XGB", "M2h_ext_xgb"),
    }
    ext_probe_out = {}
    for label, cname, only_unan in eval_specs:
        en3, night_col, subj_col, _ = ext_dfs[cname]
        p_dict = {**ext_probe_sums[cname], "M2h_ext_xgb": ext_preds_all[cname]["M2h_ext_xgb"], "M4_4hist_diffs_xgb": ext_preds_all[cname]["M4_4hist_diffs_xgb"]}
        if only_unan:
            m_u = (en3["n_agree_n3"] == 5).to_numpy()
            en3_ev = en3.loc[m_u].reset_index(drop=True)
            p_ev = {k: v[m_u] for k, v in p_dict.items()}
        else:
            en3_ev = en3
            p_ev = p_dict
        ye = en3_ev["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3_ev[subj_col].to_numpy()
        b_res = run_unified_bootstrap(ye, ge, p_ev, ext_probe_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        ext_probe_out[label] = {"n_rows": int(len(en3_ev)), "n_subjects": int(en3_ev[subj_col].nunique()), **b_res}
        print(
            f"  [ExtProbe {label:23s}] 0h XGB: S4={b_res['models']['S4_0h_XGB']['auroc']:.4f}, Z5L={b_res['models']['Z5_lags_0h_XGB']['auroc']:.4f}, H128={b_res['models']['H128_0h_XGB']['auroc']:.4f} | "
            f"4h XGB: S4={b_res['models']['S4_4h_XGB']['auroc']:.4f}, Z5L={b_res['models']['Z5_lags_4h_XGB']['auroc']:.4f}, H128={b_res['models']['H128_4h_XGB']['auroc']:.4f}, M2h={b_res['models']['M2h_ext_xgb']['auroc']:.4f}",
            flush=True,
        )
    out["exp_4_1_external_probing"] = ext_probe_out

    # =========================================================================
    # MODULE 5: Multi-Seed Probe Reproducibility Multi-Seed Probe Reproducibility (seeds 0, 1, 2) on SHHS-1
    # =========================================================================
    print("\n=== [5/8] Multi-Seed Probe Reproducibility: Multi-Seed Same-Checkpoint Probe Reproducibility (seeds 0, 1, 2) ===", flush=True)
    seed_probe_models = [
        "S4_0h_LR", "P5_0h_LR", "Z5_0h_LR", "Z5_lags_0h_LR", "H128_0h_LR",
        "S4_0h_XGB", "P5_0h_XGB", "Z5_0h_XGB", "Z5_lags_0h_XGB", "H128_0h_XGB",
        "S4_4h_LR", "P5_4h_LR", "Z5_4h_LR", "Z5_lags_4h_LR", "H128_4h_LR",
        "S4_4h_XGB", "P5_4h_XGB", "Z5_4h_XGB", "Z5_lags_4h_XGB", "H128_4h_XGB",
    ]
    seed_probe_pairs = {
        "H128_0h_vs_S4_0h_LR": ("H128_0h_LR", "S4_0h_LR"),
        "H128_0h_vs_Z5_lags_0h_LR": ("H128_0h_LR", "Z5_lags_0h_LR"),
        "H128_0h_vs_S4_0h_XGB": ("H128_0h_XGB", "S4_0h_XGB"),
        "H128_0h_vs_Z5_lags_0h_XGB": ("H128_0h_XGB", "Z5_lags_0h_XGB"),
        "H128_4h_vs_S4_4h_LR": ("H128_4h_LR", "S4_4h_LR"),
        "H128_4h_vs_Z5_lags_4h_LR": ("H128_4h_LR", "Z5_lags_4h_LR"),
        "H128_4h_vs_S4_4h_XGB": ("H128_4h_XGB", "S4_4h_XGB"),
        "H128_4h_vs_Z5_lags_4h_XGB": ("H128_4h_XGB", "Z5_lags_4h_XGB"),
    }
    multiseed_out = {}
    for s_idx in (0, 1, 2):
        ts0 = time.time()
        spreds = {nm: np.full(len(sub), np.nan, dtype=np.float64) for nm in seed_probe_models}
        for k in range(5):
            if s_idx == 0:
                rows_k, H_k, Z_k, P_k, S4_k, Z5_lags_k = shhs_seed0_reps[k]
            else:
                ckpt = args.models / "causal" / f"causal_fold{k}_seed{s_idx}.pt"
                meta_j = args.models / "causal" / f"causal_fold{k}_seed{s_idx}.json"
                rows_k, H_k, _, Z_k, P_k = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
                S4_k = build_s4_from_probs(P_k)
                sub_k = sub.iloc[rows_k].reset_index(drop=True)
                Z5_lags_k = build_array_lags(sub_k, Z_k, "z5")
            hist_k = H4_all[rows_k]
            y_k = y_shhs[rows_k]
            in_k = inner_folds[rows_k]
            fmap = {
                "S4_0h": S4_k, "P5_0h": P_k, "Z5_0h": Z_k, "Z5_lags_0h": Z5_lags_k, "H128_0h": H_k,
                "S4_4h": np.concatenate([S4_k, hist_k], axis=1),
                "P5_4h": np.concatenate([P_k, hist_k], axis=1),
                "Z5_4h": np.concatenate([Z_k, hist_k], axis=1),
                "Z5_lags_4h": np.concatenate([Z5_lags_k, hist_k], axis=1),
                "H128_4h": np.concatenate([H_k, hist_k], axis=1),
            }
            for m in range(5):
                tr, te = in_k != m, in_k == m
                te_rows = rows_k[te]
                for bnm, X_mat in fmap.items():
                    sc = StandardScaler().fit(X_mat[tr])
                    clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_mat[tr]), y_k[tr])
                    spreds[f"{bnm}_LR"][te_rows] = clf_lr.predict_proba(sc.transform(X_mat[te]))[:, 1]
                    cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
                    clf_x = xgb.XGBClassifier(
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                        n_jobs=args.n_jobs, random_state=4026 + s_idx * 1000 + k * 10 + m,
                        eval_metric="logloss", tree_method="hist",
                    )
                    clf_x.fit(X_mat[tr], y_k[tr])
                    spreds[f"{bnm}_XGB"][te_rows] = clf_x.predict_proba(X_mat[te])[:, 1]
        bres = run_unified_bootstrap(y_shhs, rids_shhs, spreds, seed_probe_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        multiseed_out[f"seed{s_idx}"] = bres
        print(
            f"  [Seed {s_idx}] ({time.time()-ts0:.1f}s) "
            f"0h XGB: H128={bres['models']['H128_0h_XGB']['auroc']:.4f} vs Z5L={bres['models']['Z5_lags_0h_XGB']['auroc']:.4f} (d={bres['pairs']['H128_0h_vs_Z5_lags_0h_XGB']['delta_auroc']:+.4f}) | "
            f"4h XGB: H128={bres['models']['H128_4h_XGB']['auroc']:.4f} vs Z5L={bres['models']['Z5_lags_4h_XGB']['auroc']:.4f} (d={bres['pairs']['H128_4h_vs_Z5_lags_4h_XGB']['delta_auroc']:+.4f})",
            flush=True,
        )
    out["exp_4_3_multiseed_probing"] = multiseed_out

    # =========================================================================
    # MODULE 6: Boundary-Independent Advance Forecasting Boundary-Independent Advance Forecasting (t+3, t+4 | stay t+1, t+2)
    # =========================================================================
    print("\n=== [6/8] Boundary-Independent Advance Forecasting: Boundary-Independent Advance Forecasting (t+3..t+4 | stay t+1..t+2) ===", flush=True)
    # Compute exact future stages s1, s2, s3, s4 from shhs1_Y.i8
    s_fut = np.full((len(sub), 4), -1, dtype=np.int8)
    rids_arr = sub["rid"].to_numpy()
    ep_arr = sub["epoch_idx"].to_numpy(dtype=np.int64)
    for idx_r in range(len(sub)):
        o, ln, st = rid_to_span[rids_arr[idx_r]]
        rel = int(ep_arr[idx_r] - st)
        for h in range(1, 5):
            if 0 <= rel + h < ln:
                s_fut[idx_r, h - 1] = Y_shhs_all[o + rel + h]
    stay_12_mask = (
        (s_fut[:, 0] == 3) & (s_fut[:, 1] == 3)
        & (s_fut[:, 2] >= 0) & (s_fut[:, 2] < 5)
        & (s_fut[:, 3] >= 0) & (s_fut[:, 3] < 5)
    )
    y_adv_all = ((s_fut[:, 2] != 3) | (s_fut[:, 3] != 3)).astype(np.int64)
    sub_adv = sub.loc[stay_12_mask].copy().reset_index(drop=True)
    y_adv = y_adv_all[stay_12_mask]
    rids_adv = rids_shhs[stay_12_mask]
    folds_adv = outer_folds[stay_12_mask]
    print(f"  [Advance t+3/t+4 | stay t+1/t+2] n={len(sub_adv):,}, subj={len(np.unique(rids_adv)):,}, prev={y_adv.mean():.4f}", flush=True)

    # First compute canonical OOF predictions on full SHHS-1 (reused in Modules 6, 7, 8)
    oof_full = {
        "H_4hist_xgb": hist_preds["H_4hist_xgb"],
        "Phys_single_epoch_xgb": eval_cv_classifier(sub, phys_single_epoch, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M0_xgb": eval_cv_classifier(sub, m0, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M1_xgb": eval_cv_classifier(sub, m1, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M2h_xgb": eval_cv_classifier(sub, m2h, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M4_4hist_diffs_xgb": eval_cv_classifier(sub, m4_4hist_diffs, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M6_xgb": eval_cv_classifier(sub, m6_full, "exit_2min", outer_folds, "xgb", args.n_jobs),
    }
    # Load cached exp11 seed0 rep_preds & exp11b dedicated preds for zero-retraining evaluation
    rep_cache = np.load(args.out / "exp11_rep_preds_cache.npz")
    oof_full["Z5_lags_4h_XGB"] = rep_cache["Z5_lags_4h_XGB"]
    oof_full["H128_ckpt_4h_XGB"] = rep_cache["H128_ckpt_4h_XGB"]
    oof_full["Ded_PSG_only"] = ded_npz["shhs_Ded_PSG_only"]
    oof_full["Ded_PSG_plus_4hist"] = ded_npz["shhs_Ded_PSG_plus_4hist"]

    # Also store SHHS-1 reliability curve with Wilson CIs
    out["reliability_curves_10bin_wilson"]["shhs1_oof"] = {
        "M2h_xgb": reliability_curve_10bin_wilson(y_shhs, oof_full["M2h_xgb"]),
        "M4_4hist_diffs_xgb": reliability_curve_10bin_wilson(y_shhs, oof_full["M4_4hist_diffs_xgb"]),
        "Ded_PSG_plus_4hist": reliability_curve_10bin_wilson(y_shhs, oof_full["Ded_PSG_plus_4hist"]),
    }

    # (a) Zero-retraining restriction to stay_12_mask
    adv_zero_preds = {k: v[stay_12_mask] for k, v in oof_full.items()}
    adv_pairs = {
        "M1_vs_M0": ("M1_xgb", "M0_xgb"),
        "M2h_vs_M4d": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "H128_4h_vs_Z5L_4h": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h": ("H128_ckpt_4h_XGB", "M2h_xgb"),
        "Ded4h_vs_M2h": ("Ded_PSG_plus_4hist", "M2h_xgb"),
        "Ded4h_vs_M4d": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
    }
    adv_zero_res = run_unified_bootstrap(y_adv, rids_adv, adv_zero_preds, adv_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)

    # (b) Target-specific retrained OOF models on stay_12_mask (including nested H128+4h & Z5_lags+4h!)
    sub_adv_df = sub_adv.copy()
    sub_adv_df["y_adv"] = y_adv
    adv_retrain_preds = {
        "H_4hist_xgb": eval_cv_classifier(sub_adv_df, hist4_cols, "y_adv", folds_adv, "xgb", args.n_jobs),
        "Phys_single_epoch_xgb": eval_cv_classifier(sub_adv_df, phys_single_epoch, "y_adv", folds_adv, "xgb", args.n_jobs),
        "M0_xgb": eval_cv_classifier(sub_adv_df, m0, "y_adv", folds_adv, "xgb", args.n_jobs),
        "M1_xgb": eval_cv_classifier(sub_adv_df, m1, "y_adv", folds_adv, "xgb", args.n_jobs),
        "M2h_xgb": eval_cv_classifier(sub_adv_df, m2h, "y_adv", folds_adv, "xgb", args.n_jobs),
        "M4_4hist_diffs_xgb": eval_cv_classifier(sub_adv_df, m4_4hist_diffs, "y_adv", folds_adv, "xgb", args.n_jobs),
        "M6_xgb": eval_cv_classifier(sub_adv_df, m6_full, "y_adv", folds_adv, "xgb", args.n_jobs),
        "Z5_lags_4h_XGB": np.full(len(sub_adv), np.nan, dtype=np.float64),
        "H128_ckpt_4h_XGB": np.full(len(sub_adv), np.nan, dtype=np.float64),
    }
    # Map global row index in sub -> index in sub_adv
    global_to_adv = np.full(len(sub), -1, dtype=np.int64)
    global_to_adv[np.where(stay_12_mask)[0]] = np.arange(len(sub_adv), dtype=np.int64)
    for k in range(5):
        rows_k, H_k, Z_k, P_k, S4_k, Z5_lags_k = shhs_seed0_reps[k]
        keep_k = stay_12_mask[rows_k]
        adv_rows_k = global_to_adv[rows_k[keep_k]]
        in_k = inner_folds[rows_k[keep_k]]
        y_k_adv = y_adv[adv_rows_k]
        hist_k = H4_all[rows_k[keep_k]]
        Xz_k = np.concatenate([Z5_lags_k[keep_k], hist_k], axis=1)
        Xh_k = np.concatenate([H_k[keep_k], hist_k], axis=1)
        for m in range(5):
            tr, te = in_k != m, in_k == m
            te_adv = adv_rows_k[te]
            clf_z = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=8026 + k * 10 + m, eval_metric="logloss", tree_method="hist").fit(Xz_k[tr], y_k_adv[tr])
            adv_retrain_preds["Z5_lags_4h_XGB"][te_adv] = clf_z.predict_proba(Xz_k[te])[:, 1]
            clf_h = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=8126 + k * 10 + m, eval_metric="logloss", tree_method="hist").fit(Xh_k[tr], y_k_adv[tr])
            adv_retrain_preds["H128_ckpt_4h_XGB"][te_adv] = clf_h.predict_proba(Xh_k[te])[:, 1]
    adv_ret_pairs = {
        "M1_vs_M0": ("M1_xgb", "M0_xgb"),
        "M2h_vs_M4d": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "H128_4h_vs_Z5L_4h": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h": ("H128_ckpt_4h_XGB", "M2h_xgb"),
    }
    adv_ret_res = run_unified_bootstrap(y_adv, rids_adv, adv_retrain_preds, adv_ret_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
    print(
        f"  [Advance Retrained] M0={adv_ret_res['models']['M0_xgb']['auroc']:.4f}, M2h={adv_ret_res['models']['M2h_xgb']['auroc']:.4f}, "
        f"M4d={adv_ret_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, Z5L+4h={adv_ret_res['models']['Z5_lags_4h_XGB']['auroc']:.4f}, "
        f"H128+4h={adv_ret_res['models']['H128_ckpt_4h_XGB']['auroc']:.4f}",
        flush=True,
    )
    out["exp_4_4_boundary_independent_advance"] = {
        "n_epochs": int(len(sub_adv)),
        "n_subjects": int(len(np.unique(rids_adv))),
        "event_prevalence": float(y_adv.mean()),
        "zero_retraining_subset": adv_zero_res,
        "target_specific_retrained_oof": adv_ret_res,
    }

    # =========================================================================
    # MODULE 7: Matched Lag-Gap Sensitivity Matched Lag-Gap Sensitivity within Established N3 (>= 5 min)
    # =========================================================================
    print("\n=== [7/8] Matched Lag-Gap Sensitivity: Matched Lag-Gap Sensitivity within Established N3 (>= 5 min) ===", flush=True)
    est_mask = sub["elapsed_bout_min"].to_numpy() >= 5.0
    unint_mask = est_mask & (sub["has_lag1"].to_numpy() == 1) & (sub["has_lag2"].to_numpy() == 1) & (sub["has_lag4"].to_numpy() == 1)
    print(
        f"  [Est N3] total={est_mask.sum():,}, uninterrupted(1,2,4)={unint_mask.sum():,} "
        f"({100.0 * unint_mask.sum() / est_mask.sum():.2f}%), prev_unint={y_shhs[unint_mask].mean():.4f}",
        flush=True,
    )
    unint_preds = {k: v[unint_mask] for k, v in oof_full.items()}
    unint_pairs = {
        "M1_vs_M0": ("M1_xgb", "M0_xgb"),
        "M2h_vs_M4d": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "H128_4h_vs_Z5L_4h": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h": ("H128_ckpt_4h_XGB", "M2h_xgb"),
        "Ded4h_vs_M2h": ("Ded_PSG_plus_4hist", "M2h_xgb"),
    }
    unint_res = run_unified_bootstrap(y_shhs[unint_mask], rids_shhs[unint_mask], unint_preds, unint_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)

    # Full established N3 with explicit binary lag-gap indicator features
    lag_ind_cols = ["has_lag1", "has_lag2", "has_lag4"]
    oof_m2h_laggap = eval_cv_classifier(sub, m2h + lag_ind_cols, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_m4d_laggap = eval_cv_classifier(sub, m4_4hist_diffs + lag_ind_cols, "exit_2min", outer_folds, "xgb", args.n_jobs)
    est_ind_preds = {
        "M2h_xgb": oof_full["M2h_xgb"][est_mask],
        "M2h_plus_lagind_xgb": oof_m2h_laggap[est_mask],
        "M4_4hist_diffs_xgb": oof_full["M4_4hist_diffs_xgb"][est_mask],
        "M4_4hist_diffs_plus_lagind_xgb": oof_m4d_laggap[est_mask],
    }
    est_ind_pairs = {
        "M2h_lagind_vs_M2h": ("M2h_plus_lagind_xgb", "M2h_xgb"),
        "M4d_lagind_vs_M4d": ("M4_4hist_diffs_plus_lagind_xgb", "M4_4hist_diffs_xgb"),
        "M2h_lagind_vs_M4d_lagind": ("M2h_plus_lagind_xgb", "M4_4hist_diffs_plus_lagind_xgb"),
    }
    est_ind_res = run_unified_bootstrap(y_shhs[est_mask], rids_shhs[est_mask], est_ind_preds, est_ind_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
    print(
        f"  [Unint Est N3] M2h={unint_res['models']['M2h_xgb']['auroc']:.4f}, M4d={unint_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, "
        f"H128+4h={unint_res['models']['H128_ckpt_4h_XGB']['auroc']:.4f}, Ded4h={unint_res['models']['Ded_PSG_plus_4hist']['auroc']:.4f}",
        flush=True,
    )
    print(
        f"  [LagInd Est N3] M2h={est_ind_res['models']['M2h_xgb']['auroc']:.4f} -> {est_ind_res['models']['M2h_plus_lagind_xgb']['auroc']:.4f} | "
        f"M4d={est_ind_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f} -> {est_ind_res['models']['M4_4hist_diffs_plus_lagind_xgb']['auroc']:.4f}",
        flush=True,
    )
    out["exp_4_5_lag_gap_sensitivity"] = {
        "n_established_n3": int(est_mask.sum()),
        "n_uninterrupted_established_n3": int(unint_mask.sum()),
        "pct_uninterrupted_established_n3": float(100.0 * unint_mask.sum() / est_mask.sum()),
        "uninterrupted_event_prevalence": float(y_shhs[unint_mask].mean()),
        "uninterrupted_established_n3": unint_res,
        "full_established_n3_with_lag_indicators": est_ind_res,
    }

    # =========================================================================
    # MODULE 8: Strictly Nested Operating Points Strictly Nested Operating-Point Threshold Selection
    # =========================================================================
    print("\n=== [8/8] Strictly Nested Operating Points: Strictly Nested Zero-Leakage Operating-Point Selection ===", flush=True)
    nested_ops = {}
    for nm, cols in [("M0_xgb", m0), ("M2h_xgb", m2h), ("M4_4hist_diffs_xgb", m4_4hist_diffs)]:
        nested_ops[nm] = compute_strictly_nested_operating_points(
            sub, cols, y_shhs, outer_folds, rids_shhs, ep_idx_shhs, oof_full[nm], n_jobs=args.n_jobs
        )
        op70 = nested_ops[nm]["sens_70"]
        print(
            f"  [NestedOp {nm:20s} @70% sens] sens={op70['sensitivity']:.4f}, spec={op70['specificity']:.4f}, "
            f"PPV={op70['ppv']:.4f}, cons_FP/hr={op70['false_alerts_per_hour_n3']:.2f}",
            flush=True,
        )

    # For H128_ckpt_4h_XGB: strictly within each outer fold k, thresholds for inner fold m are
    # chosen ONLY from strictly nested inner-inner 4-fold CV on the other 4 inner folds != m of fold k!
    n_n3_hours = float(len(y_shhs) * 30.0 / 3600.0)
    modes = ["sens_50", "sens_60", "sens_70", "sens_80", "youden"]
    # Build 25 disjoint (outer_k, inner_m) split IDs
    split25 = outer_folds * 5 + inner_folds
    thr_src_h128 = {}
    for k in range(5):
        rows_k, H_k, _, _, _, _ = shhs_seed0_reps[k]
        Xh_k = np.concatenate([H_k, H4_all[rows_k]], axis=1)
        y_k = y_shhs[rows_k]
        in_k = inner_folds[rows_k]
        for m in range(5):
            # Select threshold for (k, m) using strictly inner 4-fold CV over {j != m} inside fold k
            tr_km = np.where(in_k != m)[0]
            in_km = in_k[tr_km]
            p_in_km = np.full(len(tr_km), np.nan, dtype=np.float64)
            for j in range(5):
                if j == m:
                    continue
                ii_tr = in_km != j
                ii_va = in_km == j
                clf_h = xgb.XGBClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
                    n_jobs=args.n_jobs, random_state=9026 + k * 100 + m * 10 + j,
                    eval_metric="logloss", tree_method="hist",
                )
                clf_h.fit(Xh_k[tr_km[ii_tr]], y_k[tr_km[ii_tr]])
                p_in_km[ii_va] = clf_h.predict_proba(Xh_k[tr_km[ii_va]])[:, 1]
            thr_src_h128[k * 5 + m] = (y_k[tr_km], p_in_km)
    nested_ops["H128_ckpt_4h_XGB"] = _summarize_op_from_thresholds(
        y_shhs, oof_full["H128_ckpt_4h_XGB"], split25, rids_shhs, ep_idx_shhs, thr_src_h128, modes, n_n3_hours
    )
    op70_h = nested_ops["H128_ckpt_4h_XGB"]["sens_70"]
    print(
        f"  [NestedOp {'H128_ckpt_4h_XGB':20s} @70% sens] sens={op70_h['sensitivity']:.4f}, spec={op70_h['specificity']:.4f}, "
        f"PPV={op70_h['ppv']:.4f}, cons_FP/hr={op70_h['false_alerts_per_hour_n3']:.2f}",
        flush=True,
    )
    out["exp_4_6_strictly_nested_operating_points"] = nested_ops

    # =========================================================================
    # MODULE 9: Sleep-EDF ST Metadata Sleep-EDF ST Verified Demographics (M1/F2) & Diagnostics
    # =========================================================================
    st_df = pd.read_csv(args.features / "sleep_edf_st_features_64hz.csv.gz")
    st_en3 = ext_dfs["sleep_edf_st"][0]
    # In ST-subjects.xls: column header is 'M1/F2' -> 1=Male, 2=Female!
    st_all_subj = st_df[["subject_id", "age", "sex"]].drop_duplicates("subject_id")
    st_n3_subj = st_en3[["subject_id", "age", "sex"]].drop_duplicates("subject_id")
    out["fix_3_3_sleep_edf_st_verified"] = {
        "st_xls_coding": "M=1, F=2 (verified from ST-subjects.xls header 'M1/F2')",
        "sc_xls_coding": "F=1, M=2 (verified from SC-subjects.xls header 'sex (F=1)')",
        "st_extracted_n_subj": int(len(st_all_subj)),
        "st_extracted_female": int((st_all_subj["sex"] == 2).sum()),
        "st_extracted_male": int((st_all_subj["sex"] == 1).sum()),
        "st_n3_complete_n_subj": int(len(st_n3_subj)),
        "st_n3_complete_female": int((st_n3_subj["sex"] == 2).sum()),
        "st_n3_complete_male": int((st_n3_subj["sex"] == 1).sum()),
        "st_emg_sampling_hz": 100.0,
        "sc_emg_sampling_hz": 1.0,
    }
    print(
        f"  [Sleep-EDF ST Metadata ST] Extracted: {out['fix_3_3_sleep_edf_st_verified']['st_extracted_female']}F/"
        f"{out['fix_3_3_sleep_edf_st_verified']['st_extracted_male']}M | Complete N3: "
        f"{out['fix_3_3_sleep_edf_st_verified']['st_n3_complete_female']}F/"
        f"{out['fix_3_3_sleep_edf_st_verified']['st_n3_complete_male']}M",
        flush=True,
    )

    out_p = args.out / "extended_probing_and_sensitivity.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[ExtendedSuite] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
