#!/usr/bin/env python3
"""Cohort Eligibility Flow, Block-Order Aperiodic Sensitivity,
Matched External Neural Comparator (M4_4hist+diffs), Calibration Intercept/Slope,
Participant-Clustered Bootstrap CIs, and Holm-Bonferroni Multiplicity Control.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import (
    add_causal_backward_diffs,
    eval_cv_classifier,
    run_parallel_cluster_bootstrap,
)


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Cox logistic recalibration intercept & slope + prevalence-only Brier reference."""
    p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500).fit(logit_p[:, None], y)
    # Calibration-in-the-large intercept (fixing slope = 1)
    # Solve mean(sigmoid(a + logit_p)) = mean(y) via Newton's method
    a = 0.0
    y_bar = float(np.mean(y))
    for _ in range(30):
        pr = 1.0 / (1.0 + np.exp(-(a + logit_p)))
        grad = float(np.mean(pr) - y_bar)
        hess = float(np.mean(pr * (1.0 - pr)))
        if hess < 1e-12:
            break
        step = grad / hess
        a -= step
        if abs(step) < 1e-8:
            break
    prev = float(np.mean(y))
    return {
        "cal_intercept": float(clf.intercept_[0]),
        "cal_slope": float(clf.coef_[0, 0]),
        "cal_in_the_large": float(a),
        "brier_ref_prevalence": float(prev * (1.0 - prev)),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def eval_oof_xgb_regressor(df: pd.DataFrame, cols: list[str], target: str, folds: np.ndarray, n_jobs: int = 20) -> dict:
    X = df[cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.float64)
    oof = np.full(len(df), np.nan, dtype=np.float64)
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        reg = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=n_jobs,
            random_state=42 + int(k),
            tree_method="hist",
        )
        reg.fit(X[tr], y[tr])
        oof[te] = reg.predict(X[te])
    return {"oof_r2": float(r2_score(y, oof)), "oof_r": float(np.corrcoef(y, oof)[0, 1])}


def compute_cohort_flow(features_dir: Path, stagers_dir: Path, req_shhs: list[str], req_ext: list[str]) -> dict:
    """Exact eligibility flow across all six cohorts (participants, nights, N3, QC, horizon, complete-case)."""
    flow = {}
    # 1. SHHS-1
    shhs = load_shhs1_merged(features_dir, stagers_dir)
    n3_all = shhs[shhs["stage"] == 3]
    n3_qc = n3_all[n3_all["sp_err"].isna() | (n3_all["sp_err"] <= 0.15)]
    n3_hor = n3_qc[n3_qc["exit_2min"].isin([0, 1])]
    n3_hor = add_causal_backward_diffs(n3_hor, "rid", ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc",
                                                       "causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"))
    n3_cc = n3_hor.dropna(subset=[c for c in req_shhs if c in n3_hor.columns])
    flow["shhs1"] = {
        "n_participants_extracted": int(shhs["rid"].nunique()),
        "n_nights_extracted": int(shhs["rid"].nunique()),
        "n_n3_total": int(len(n3_all)),
        "n_n3_after_specparam_qc": int(len(n3_qc)),
        "n_n3_valid_exit2min": int(len(n3_hor)),
        "n_n3_complete_case_final": int(len(n3_cc)),
        "n_participants_final": int(n3_cc["rid"].nunique()),
        "n_nights_final": int(n3_cc["rid"].nunique()),
        "n_pos_exits_final": int(n3_cc["exit_2min"].sum()),
        "exit_prevalence_final": float(n3_cc["exit_2min"].mean()),
    }

    # 2. Five external cohorts (7 subsets)
    ext_specs = [
        ("dodh_all_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", False),
        ("dodh_unanimous_5of5_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", True),
        ("dodo_all_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", False),
        ("dodo_unanimous_5of5_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", True),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "rid", "subject_id", False),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "rid", "subject_id", False),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "subject_id", "subject_id", False),
    ]
    for label, fn, z_pref, night_col, subj_col, only_unan in ext_specs:
        edf = pd.read_csv(features_dir / fn)
        zp = stagers_dir / f"{z_pref}_zeroshot_causal.csv.gz"
        z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3 = edf[edf["stage"] == 3].copy()
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy()
        en3_qc = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        en3_hor = en3_qc[en3_qc["exit_2min"].isin([0, 1])].copy()
        en3_hor = add_causal_backward_diffs(
            en3_hor, night_col,
            ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc",
             "causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"),
        )
        en3_cc = en3_hor.dropna(subset=[c for c in req_ext if c in en3_hor.columns])
        flow[label] = {
            "n_participants_extracted": int(edf[subj_col].nunique()),
            "n_nights_extracted": int(edf[night_col].nunique()),
            "n_n3_total": int(len(en3)),
            "n_n3_after_specparam_qc": int(len(en3_qc)),
            "n_n3_valid_exit2min": int(len(en3_hor)),
            "n_n3_complete_case_final": int(len(en3_cc)),
            "n_participants_final": int(en3_cc[subj_col].nunique()),
            "n_nights_final": int(en3_cc[night_col].nunique()),
            "n_pos_exits_final": int(en3_cc["exit_2min"].sum()),
            "exit_prevalence_final": float(en3_cc["exit_2min"].mean()),
        }
    return flow


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist2_cols = ["tso_min", "elapsed_bout_min"]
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
    m0_ae_only = m0 + ["ae"]
    m0_ao_only = m0 + ["ao"]
    m1 = m0 + ae_cols
    m0_lin_no_ae = m0 + lin_full_cols
    m1b = m1 + lin_full_cols
    m2 = m1b + cplx_full_cols
    m2h = m2 + phys_hist_diffs
    m2h_no_ae_ao = m0 + lin_full_cols + cplx_full_cols + phys_hist_diffs_no_ae

    # Cross-cohort harmonized (35 features for M2h_ext; 30 for M2h_ext_no_ae_ao)
    m1b_ext_no_ae = m0 + lin_ext_cols
    m1b_ext = m1 + lin_ext_cols
    m2h_ext_no_ae_ao = m0 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs_no_ae
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    m4_2hist = hist2_cols + deep_cols
    m4_4hist = hist4_cols + deep_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m5c = m1 + deep_cols
    m6_ext = m2h_ext + deep_cols
    m6_full = m2h + deep_cols

    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m6_ext + deep_hist_diffs))

    print("[BlockOrder] Computing exact 6-cohort eligibility flow table...", flush=True)
    flow = compute_cohort_flow(args.features, args.stagers, req_shhs, req_ext)
    for k, v in flow.items():
        print(
            f"  [Flow] {k:22s}: subj={v['n_participants_extracted']:4d}->{v['n_participants_final']:4d} | "
            f"N3={v['n_n3_total']:6d} -> QC={v['n_n3_after_specparam_qc']:6d} -> hor={v['n_n3_valid_exit2min']:6d} -> final={v['n_n3_complete_case_final']:6d} "
            f"(pos={v['n_pos_exits_final']}, {v['exit_prevalence_final']:.3f})",
            flush=True,
        )

    # Load SHHS-1 clean table
    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    folds_shhs = sub["fold"].to_numpy(dtype=np.int64)

    out: dict = {
        "cohort_eligibility_flow": flow,
        "feature_counts": {
            "M0": len(m0),
            "M1": len(m1),
            "M0_plus_LinNoAE": len(m0_lin_no_ae),
            "M1b": len(m1b),
            "M2": len(m2),
            "M2h": len(m2h),
            "M2h_minus_AE_AO": len(m2h_no_ae_ao),
            "M2h_ext": len(m2h_ext),
            "M2h_ext_minus_AE_AO": len(m2h_ext_no_ae_ao),
            "M4_2hist": len(m4_2hist),
            "M4_4hist": len(m4_4hist),
            "M4_4hist_diffs": len(m4_4hist_diffs),
        },
    }

    # =========================================================================
    # Block-Order Sensitivity & Unique Aperiodic Contribution (SHHS-1)
    # =========================================================================
    print("\n=== [BlockOrder] Unique Aperiodic Contribution & Block-Order Sensitivity (SHHS-1) ===", flush=True)
    e3_specs = {
        "M0": m0,
        "M0_AE_only": m0_ae_only,
        "M0_AO_only": m0_ao_only,
        "M1_AE_AO": m1,
        "M0_LinNoAE": m0_lin_no_ae,
        "M1b_LinPlusAE": m1b,
        "M2h_NoAE_AO": m2h_no_ae_ao,
        "M2h_Full": m2h,
        "M4_4hist_diffs": m4_4hist_diffs,
    }
    oof_e3_lr, oof_e3_xgb = {}, {}
    cal_e3_lr, cal_e3_xgb = {}, {}
    for name, cols in e3_specs.items():
        oof_e3_lr[name] = eval_cv_classifier(sub, cols, "exit_2min", folds_shhs, "logreg", args.n_jobs)
        oof_e3_xgb[name] = eval_cv_classifier(sub, cols, "exit_2min", folds_shhs, "xgb", args.n_jobs)
        cal_e3_lr[name] = calibration_intercept_slope(y_shhs, oof_e3_lr[name])
        cal_e3_xgb[name] = calibration_intercept_slope(y_shhs, oof_e3_xgb[name])
        print(
            f"  [BlockOrder Clf] {name:16s} ({len(cols):2d}f): LR={roc_auc_score(y_shhs, oof_e3_lr[name]):.4f} | "
            f"XGB={roc_auc_score(y_shhs, oof_e3_xgb[name]):.4f} "
            f"(AUPRC={average_precision_score(y_shhs, oof_e3_xgb[name]):.4f}, "
            f"Brier={brier_score_loss(y_shhs, oof_e3_xgb[name]):.4f}, "
            f"slope={cal_e3_xgb[name]['cal_slope']:.3f})",
            flush=True,
        )

    e3_pairs = [
        ("M0_AE_only", "M0"),
        ("M0_AO_only", "M0"),
        ("M1_AE_AO", "M0"),
        ("M1b_LinPlusAE", "M0_LinNoAE"),
        ("M2h_Full", "M2h_NoAE_AO"),
        ("M2h_Full", "M4_4hist_diffs"),
    ]
    boot_e3_xgb = run_parallel_cluster_bootstrap(y_shhs, oof_e3_xgb, rids_shhs, e3_pairs, args.n_boot, 20261220, args.n_jobs)
    boot_e3_lr = run_parallel_cluster_bootstrap(y_shhs, oof_e3_lr, rids_shhs, e3_pairs, args.n_boot, 20261221, args.n_jobs)

    for k in ("M0_AE_only_vs_M0", "M0_AO_only_vs_M0", "M1b_LinPlusAE_vs_M0_LinNoAE", "M2h_Full_vs_M2h_NoAE_AO"):
        px = boot_e3_xgb["paired"][k]
        pl = boot_e3_lr["paired"][k]
        print(
            f"  [BlockOrder Boot] {k:30s} | XGB dAUC={px['delta_auroc']:+.4f} {px['delta_auroc_ci95']} p={px['p_auroc']:.4g} | "
            f"LR dAUC={pl['delta_auroc']:+.4f} {pl['delta_auroc_ci95']} p={pl['p_auroc']:.4g}",
            flush=True,
        )

    # Neural-output regression R^2 block-order sensitivity check
    print("[BlockOrder] Neural-output regression R^2 block-order sensitivity...", flush=True)
    e3_reg = {}
    reg_specs = {
        "M0": m0,
        "M0_AE_only": m0_ae_only,
        "M0_AO_only": m0_ao_only,
        "M1_AE_AO": m1,
        "M0_LinNoAE": m0_lin_no_ae,
        "M1b_LinPlusAE": m1b,
        "M2h_NoAE_AO": m2h_no_ae_ao,
        "M2h_Full": m2h,
    }
    for tgt in ("causal_n3_n2_logodds", "causal_p_n3", "causal_entropy", "bidir_p_n3", "bidir_entropy"):
        e3_reg[tgt] = {}
        for rname, rcols in reg_specs.items():
            e3_reg[tgt][rname] = eval_oof_xgb_regressor(sub, rcols, tgt, folds_shhs, args.n_jobs)
        d_lin = e3_reg[tgt]["M1b_LinPlusAE"]["oof_r2"] - e3_reg[tgt]["M0_LinNoAE"]["oof_r2"]
        d_full = e3_reg[tgt]["M2h_Full"]["oof_r2"] - e3_reg[tgt]["M2h_NoAE_AO"]["oof_r2"]
        print(
            f"  [BlockOrder Reg {tgt:20s}] LinNoAE={e3_reg[tgt]['M0_LinNoAE']['oof_r2']:.4f} -> +AE/AO={e3_reg[tgt]['M1b_LinPlusAE']['oof_r2']:.4f} ({d_lin:+.4f}) | "
            f"M2hNoAE={e3_reg[tgt]['M2h_NoAE_AO']['oof_r2']:.4f} -> M2h={e3_reg[tgt]['M2h_Full']['oof_r2']:.4f} ({d_full:+.4f})",
            flush=True,
        )

    out["e3_unique_aperiodic_shhs1"] = {
        "xgb_boot2000": boot_e3_xgb,
        "logreg_boot2000": boot_e3_lr,
        "calibration_xgb": cal_e3_xgb,
        "calibration_lr": cal_e3_lr,
        "output_regression_r2": e3_reg,
    }

    # =========================================================================
    # External Frozen Transfer: Matched Neural Comparator, Full CIs, Calibration, and Holm Control
    # =========================================================================
    print("\n=== [ExtTransfer] External Frozen Transfer (M4_4hist+diffs, aperiodic block-order, Full CIs, Calibration, Holm) ===", flush=True)
    m1b_frozen = m1 + ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel"]
    frozen_lr_specs = {
        "M0": m0,
        "M1": m1,
        "M0_LinNoAE_ext": m1b_ext_no_ae,
        "M1b": m1b_frozen,
        "M1b_ext": m1b_ext,
        "M2h_ext_noAE": m2h_ext_no_ae_ao,
        "M2h_ext": m2h_ext,
        "M4": m4_2hist,
        "M4_4hist": m4_4hist,
        "M4_4hist_diffs": m4_4hist_diffs,
        "M5c": m5c,
        "M6_ext": m6_ext,
    }
    frozen_xgb_specs = {
        "M0_xgb": m0,
        "M1_xgb": m1,
        "M0_LinNoAE_ext_xgb": m1b_ext_no_ae,
        "M1b_ext_xgb": m1b_ext,
        "M2h_ext_noAE_xgb": m2h_ext_no_ae_ao,
        "M2h_ext_xgb": m2h_ext,
        "M4_xgb": m4_2hist,
        "M4_4hist_xgb": m4_4hist,
        "M4_4hist_diffs_xgb": m4_4hist_diffs,
        "M6_ext_xgb": m6_ext,
    }

    fitted_lr, fitted_xgb = {}, {}
    for name, cols in frozen_lr_specs.items():
        Xtr = sub[cols].to_numpy(dtype=np.float64)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xtr), y_shhs)
        fitted_lr[name] = (cols, sc, clf)

    for name, cols in frozen_xgb_specs.items():
        Xtr = sub[cols].to_numpy(dtype=np.float64)
        clf = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            n_jobs=args.n_jobs,
            random_state=2026,
            eval_metric="logloss",
            tree_method="hist",
        ).fit(Xtr, y_shhs)
        fitted_xgb[name] = (cols, clf)

    ext_subsets = [
        ("dodh_all_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", False),
        ("dodh_unanimous_5of5_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", True),
        ("dodo_all_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", False),
        ("dodo_unanimous_5of5_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", True),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "rid", "subject_id", False),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "rid", "subject_id", False),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "subject_id", "subject_id", False),
    ]

    ext_pairs = [
        ("M1", "M0"),
        ("M1b_ext", "M0_LinNoAE_ext"),
        ("M2h_ext", "M2h_ext_noAE"),
        ("M1", "M4"),
        ("M2h_ext", "M4"),
        ("M2h_ext", "M4_4hist_diffs"),
        ("M1_xgb", "M0_xgb"),
        ("M1b_ext_xgb", "M0_LinNoAE_ext_xgb"),
        ("M2h_ext_xgb", "M2h_ext_noAE_xgb"),
        ("M2h_ext_xgb", "M0_xgb"),
        ("M2h_ext_xgb", "M4_xgb"),
        ("M2h_ext_xgb", "M4_4hist_xgb"),
        ("M2h_ext_xgb", "M4_4hist_diffs_xgb"),
        ("M6_ext_xgb", "M2h_ext_xgb"),
        ("M6_ext_xgb", "M4_4hist_diffs_xgb"),
    ]

    ext_res = {}
    for label, fn, z_pref, night_col, subj_col, only_unan in ext_subsets:
        edf = pd.read_csv(args.features / fn)
        z = pd.read_csv(args.stagers / f"{z_pref}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy()
        en3 = add_causal_backward_diffs(en3, night_col, phys_diff_cols + tuple(deep_cols))
        en3_cc = en3.dropna(subset=[c for c in req_ext if c in en3.columns]).copy().reset_index(drop=True)
        y_e = en3_cc["exit_2min"].to_numpy(dtype=np.int64)
        cl_e = en3_cc[subj_col].to_numpy()

        preds_e = {}
        cal_e = {}
        for name, (cols, sc, clf) in fitted_lr.items():
            preds_e[name] = clf.predict_proba(sc.transform(en3_cc[cols].to_numpy(dtype=np.float64)))[:, 1]
            cal_e[name] = calibration_intercept_slope(y_e, preds_e[name])
        for name, (cols, clf) in fitted_xgb.items():
            preds_e[name] = clf.predict_proba(en3_cc[cols].to_numpy(dtype=np.float64))[:, 1]
            cal_e[name] = calibration_intercept_slope(y_e, preds_e[name])

        boot_e = run_parallel_cluster_bootstrap(y_e, preds_e, cl_e, ext_pairs, args.n_boot, 20261225, args.n_jobs)
        ext_res[label] = {
            "n_participants": int(en3_cc[subj_col].nunique()),
            "n_nights": int(en3_cc[night_col].nunique()),
            "n_epochs": int(len(en3_cc)),
            "n_pos_exits": int(y_e.sum()),
            "exit_prevalence": float(y_e.mean()),
            "boot2000": boot_e,
            "calibration": cal_e,
        }
        m2h_x = boot_e["models"]["M2h_ext_xgb"]
        m4d_x = boot_e["models"]["M4_4hist_diffs_xgb"]
        p_diff = boot_e["paired"]["M2h_ext_xgb_vs_M4_4hist_diffs_xgb"]
        p_ae = boot_e["paired"]["M2h_ext_xgb_vs_M2h_ext_noAE_xgb"]
        print(
            f"  [MatchedNeural {label:22s}] n={len(en3_cc):5d} | M2h_XGB={m2h_x['auroc']:.4f} vs M4_4h_d={m4d_x['auroc']:.4f} "
            f"(d={p_diff['delta_auroc']:+.4f}, p={p_diff['p_auroc']:.4g}) | "
            f"M2h-noAE d={p_ae['delta_auroc']:+.4f} (p={p_ae['p_auroc']:.4g}) | "
            f"cal_slope={cal_e['M2h_ext_xgb']['cal_slope']:.2f}",
            flush=True,
        )

    # Holm-Bonferroni adjustment across primary 5 all-N3 cohorts & secondary 2 unanimous subsets
    prim5 = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec2 = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    holm_summary = {}
    for pk in ("M1_vs_M0", "M1_vs_M4", "M2h_ext_vs_M4", "M2h_ext_vs_M4_4hist_diffs",
               "M2h_ext_xgb_vs_M0_xgb", "M2h_ext_xgb_vs_M4_xgb", "M2h_ext_xgb_vs_M4_4hist_xgb",
               "M2h_ext_xgb_vs_M4_4hist_diffs_xgb", "M2h_ext_xgb_vs_M2h_ext_noAE_xgb"):
        raw5 = [ext_res[c]["boot2000"]["paired"][pk]["p_auroc"] for c in prim5]
        adj5 = holm_adjust(raw5)
        raw2 = [ext_res[c]["boot2000"]["paired"][pk]["p_auroc"] for c in sec2]
        adj2 = holm_adjust(raw2)
        holm_summary[pk] = {
            "primary5": {c: {"raw_p": float(r), "holm_p": float(a), "delta_auroc": ext_res[c]["boot2000"]["paired"][pk]["delta_auroc"]}
                         for c, r, a in zip(prim5, raw5, adj5)},
            "secondary2": {c: {"raw_p": float(r), "holm_p": float(a), "delta_auroc": ext_res[c]["boot2000"]["paired"][pk]["delta_auroc"]}
                           for c, r, a in zip(sec2, raw2, adj2)},
        }

    out["e4_e6_external_transfer"] = ext_res
    out["e4_holm_multiplicity"] = holm_summary

    out_p = args.out / "block_order_and_external_calibration.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[BlockOrder] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
