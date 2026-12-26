#!/usr/bin/env python3
"""Matched lag-availability probing, Holm-adjusted external probing, and clustered calibration suite.

Executes five unified analyses under participant-clustered bootstrapping (seed=20261216, B=2,000):
  1. Exact consecutive-lag availability reconciliation (ok_lag1, ok_lag2, ok_lag4) within established N3.
  2. DOD-H zero-offset sensitivity using primary spectral_ratio_depth and XGBoost hyperparameters.
  3. Matched lag-availability representation probing on SHHS-1 and 3-seed reversal 95% CIs.
  4. Holm-Bonferroni adjusted AUROC and Brier contrasts for frozen external representation probing.
  5. Participant-clustered bootstrap 95% CIs for 10-bin probability calibration curves.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import add_causal_backward_diffs, eval_cv_classifier
from run_block_order_and_external_calibration import holm_adjust
from run_dedicated_neural_forecaster_and_probes import build_night_index_pack, load_external_npz_mem
from run_representation_and_verification import (
    _exact_weighted_metrics_presorted,
    build_array_lags,
    extract_same_ckpt_representations,
    run_unified_bootstrap,
)
from run_extended_probing_and_sensitivity import EXTRA_DODO_RID, build_s4_from_probs
from train_stagers_shhs1 import CH, SPE

OFFSET_DODH_RIDS = {
    "5bf0f969-304c-581e-949c-50c108f62846",
    "b5d5785d-87ee-5078-b9b9-aac6abd4d8de",
}


def compute_exact_lag_availability(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Exact lag availability matching add_causal_backward_diffs:
      ok1: epoch_idx[i] - epoch_idx[i-1] == 1  (t-1 present)
      ok2: epoch_idx[i] - epoch_idx[i-2] == 2  (t-1 and t-2 present)
      ok4: epoch_idx[i] - epoch_idx[i-4] == 4  (t-1, t-2, t-3, and t-4 all present)
    """
    df_s = df.sort_values([group_col, "epoch_idx"]).copy()
    ep_grp = df_s.groupby(group_col, sort=False)["epoch_idx"]
    df_s["ok_lag1"] = ((df_s["epoch_idx"] - ep_grp.shift(1)) == 1).astype(np.int8)
    df_s["ok_lag2"] = ((df_s["epoch_idx"] - ep_grp.shift(2)) == 2).astype(np.int8)
    df_s["ok_lag4"] = ((df_s["epoch_idx"] - ep_grp.shift(4)) == 4).astype(np.int8)
    return df_s.loc[df.index]


# =============================================================================
# Reversal-magnitude (interaction / change-in-difference) clustered bootstrap
# =============================================================================
_REV_CTX: dict = {}


def _rev_worker(args):
    n_draws, seed = args
    y = _REV_CTX["y"]
    inv = _REV_CTX["inv"]
    n_s = _REV_CTX["n_s"]
    presorted = _REV_CTX["presorted"]
    quads = _REV_CTX["quads"]  # name -> (a_hi, b_hi, a_lo, b_lo) => (a_hi - b_hi) - (a_lo - b_lo)
    names = list(presorted.keys())

    rng = np.random.default_rng(seed)
    rev_vals = {qk: np.empty(n_draws, dtype=np.float64) for qk in quads}
    done = 0
    while done < n_draws:
        w_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s))
        w = w_s[inv].astype(np.float64)
        if w[y == 1].sum() <= 0 or w[y == 0].sum() <= 0:
            continue
        cur = {}
        for nm in names:
            order, y_ord, thresh_idx, sq_err = presorted[nm]
            a, _, _ = _exact_weighted_metrics_presorted(w, order, y_ord, thresh_idx, sq_err)
            cur[nm] = a
        for qk, (a_hi, b_hi, a_lo, b_lo) in quads.items():
            rev_vals[qk][done] = (cur[a_hi] - cur[b_hi]) - (cur[a_lo] - cur[b_lo])
        done += 1
    return rev_vals


def run_reversal_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    preds: dict[str, np.ndarray],
    quads: dict[str, tuple[str, str, str, str]],
    n_boot: int = 2000,
    seed: int = 20261216,
    n_workers: int = 16,
) -> dict:
    uniq, inv = np.unique(groups, return_inverse=True)
    n_s = len(uniq)
    presorted = {}
    for nm, p in preds.items():
        p = np.asarray(p, dtype=np.float64)
        order = np.argsort(-p, kind="mergesort")
        p_ord = p[order]
        y_ord = y[order].astype(np.float64)
        distinct = np.nonzero(np.diff(p_ord))[0]
        thresh_idx = np.r_[distinct, len(p_ord) - 1]
        sq_err = (y - p) ** 2
        presorted[nm] = (order, y_ord, thresh_idx, sq_err)
    _REV_CTX.clear()
    _REV_CTX.update({"y": y, "inv": inv, "n_s": n_s, "presorted": presorted, "quads": quads})

    n_w = min(n_workers, max(1, n_boot // 100))
    base, rem = divmod(n_boot, n_w)
    chunks = [(base + (1 if i < rem else 0), seed + i * 10007) for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        outs = list(ex.map(_rev_worker, chunks))

    res = {}
    point_aucs = {nm: float(roc_auc_score(y, preds[nm])) for nm in preds}
    for qk, (a_hi, b_hi, a_lo, b_lo) in quads.items():
        arr = np.concatenate([o[qk] for o in outs])
        pt = (point_aucs[a_hi] - point_aucs[b_hi]) - (point_aucs[a_lo] - point_aucs[b_lo])
        k_lo = int(np.sum(arr <= 0.0))
        k_hi = int(np.sum(arr >= 0.0))
        pval = float(min(1.0, (2 * min(k_lo, k_hi) + 1) / (n_boot + 1)))
        res[qk] = {
            "d_hi": float(point_aucs[a_hi] - point_aucs[b_hi]),
            "d_lo": float(point_aucs[a_lo] - point_aucs[b_lo]),
            "reversal_magnitude": float(pt),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_value": pval,
        }
    return res


def reliability_curve_10bin_clustered(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int = 20261216,
) -> list[dict]:
    """10-bin calibration curve with participant-clustered multinomial bootstrap 95% CIs."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    uniq, inv = np.unique(groups, return_inverse=True)
    n_s = len(uniq)
    bin_idx = np.clip(np.floor(p * n_bins).astype(np.int64), 0, n_bins - 1)

    # Precompute per-subject counts and positive counts per bin: shape (n_s, n_bins)
    subj_n = np.zeros((n_s, n_bins), dtype=np.float64)
    subj_k = np.zeros((n_s, n_bins), dtype=np.float64)
    np.add.at(subj_n, (inv, bin_idx), 1.0)
    np.add.at(subj_k, (inv, bin_idx), y.astype(np.float64))

    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=n_boot).astype(np.float64)  # (B, n_s)
    boot_n = W @ subj_n  # (B, n_bins)
    boot_k = W @ subj_k  # (B, n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_rate = np.where(boot_n > 0, boot_k / boot_n, np.nan)

    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = bin_idx == i
        cnt = int(m.sum())
        valid_b = boot_rate[:, i][np.isfinite(boot_rate[:, i])]
        ci = [float(np.percentile(valid_b, 2.5)), float(np.percentile(valid_b, 97.5))] if (cnt > 0 and len(valid_b) > 20) else None
        bins.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "n": cnt,
            "n_pos": int(y[m].sum()) if cnt > 0 else 0,
            "mean_pred": float(p[m].mean()) if cnt > 0 else None,
            "obs_rate": float(y[m].mean()) if cnt > 0 else None,
            "obs_ci95_clustered": ci,
        })
    return bins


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
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp14] Starting precision revision suite (device={device}, seed={args.seed}, B={args.n_boot})", flush=True)

    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    ae_cols = ["ae", "ao"]
    lin_ext_cols = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth"]
    lin_full_cols = lin_ext_cols + ["sef95"]
    cplx_ext_cols = ["lzc", "pe", "se"]
    cplx_full_cols = cplx_ext_cols + ["hjorth_mob", "hjorth_comp"]
    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
    phys_hist_diffs = [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    deep_hist_diffs = [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]

    m0 = sw_cols + hist4_cols
    m1 = m0 + ae_cols
    m2h = m1 + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    phys_single_epoch = sw_cols + ae_cols + lin_full_cols + cplx_full_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m6_full = m2h + deep_cols
    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m2h_ext + deep_cols + deep_hist_diffs))

    out: dict = {"seed": args.seed, "n_boot": args.n_boot}

    # Load canonical SHHS-1 N3 table with EXACT lag availability (ok_lag1, ok_lag2, ok_lag4)
    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = compute_exact_lag_availability(n3, "rid")
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)

    # =========================================================================
    # 1. FIX 4B: Exact uninterrupted-lag sensitivity & zero-diff reconciliation
    # =========================================================================
    print("\n=== [1/5] Fix 4B: Exact Uninterrupted-Lag Availability (t-1..t-4) & Reconciliation ===", flush=True)
    est_mask = sub["elapsed_bout_min"].to_numpy() >= 5.0
    ok4_all = sub["ok_lag4"].to_numpy() == 1
    ok4_est = ok4_all & est_mask
    d4_zero_all = sub["delta_rel_diff_4ep"].to_numpy() == 0.0
    d4_zero_est = d4_zero_all[est_mask]

    recon = {
        "all_n3_n": int(len(sub)),
        "all_n3_pct_lag4_unavailable": float(100.0 * np.mean(~ok4_all)),
        "all_n3_pct_lag4_true_zero": float(100.0 * np.mean(ok4_all & d4_zero_all)),
        "all_n3_pct_diff4_zero_total": float(100.0 * np.mean(d4_zero_all)),
        "est_n3_n": int(est_mask.sum()),
        "est_n3_n_uninterrupted_exact": int(ok4_est.sum()),
        "est_n3_pct_uninterrupted_exact": float(100.0 * ok4_est.sum() / est_mask.sum()),
        "est_n3_pct_lag4_unavailable": float(100.0 * np.mean(~ok4_all[est_mask])),
        "est_n3_pct_lag4_true_zero": float(100.0 * np.mean(ok4_all[est_mask] & d4_zero_est)),
        "est_n3_pct_diff4_zero_total": float(100.0 * np.mean(d4_zero_est)),
        "est_uninterrupted_event_prevalence": float(y_shhs[ok4_est].mean()),
    }
    print(f"  [Reconcile] All N3: unavail={recon['all_n3_pct_lag4_unavailable']:.2f}%, true_zero={recon['all_n3_pct_lag4_true_zero']:.4f}%, total_zero={recon['all_n3_pct_diff4_zero_total']:.2f}%", flush=True)
    print(f"  [Reconcile] Est N3: exact_unint={recon['est_n3_n_uninterrupted_exact']:,} ({recon['est_n3_pct_uninterrupted_exact']:.2f}%), unavail={recon['est_n3_pct_lag4_unavailable']:.2f}%, true_zero={recon['est_n3_pct_lag4_true_zero']:.4f}%, total_zero={recon['est_n3_pct_diff4_zero_total']:.2f}%", flush=True)

    rep_cache = np.load((args.out / "representation_probe_preds_cache.npz" if (args.out / "representation_probe_preds_cache.npz").exists() else args.out / "representation_suite_rep_preds_cache.npz"))
    ded_npz = np.load((args.out / "dedicated_binary_forecaster_preds.npz" if (args.out / "dedicated_binary_forecaster_preds.npz").exists() else args.out / "dedicated_forecaster_dedicated_preds.npz"))
    oof_m0 = eval_cv_classifier(sub, m0, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_m1 = eval_cv_classifier(sub, m1, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_pse = eval_cv_classifier(sub, phys_single_epoch, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_m2h = eval_cv_classifier(sub, m2h, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_m4d = eval_cv_classifier(sub, m4_4hist_diffs, "exit_2min", outer_folds, "xgb", args.n_jobs)
    lag_ind_cols = ["ok_lag1", "ok_lag2", "ok_lag4"]
    oof_m2h_ind = eval_cv_classifier(sub, m2h + lag_ind_cols, "exit_2min", outer_folds, "xgb", args.n_jobs)
    oof_m4d_ind = eval_cv_classifier(sub, m4_4hist_diffs + lag_ind_cols, "exit_2min", outer_folds, "xgb", args.n_jobs)

    unint_preds = {
        "M0_xgb": oof_m0[ok4_est],
        "M1_xgb": oof_m1[ok4_est],
        "M4_4hist_diffs_xgb": oof_m4d[ok4_est],
        "Phys_single_epoch_xgb": oof_pse[ok4_est],
        "Z5_lags_4h_XGB": rep_cache["Z5_lags_4h_XGB"][ok4_est],
        "M2h_xgb": oof_m2h[ok4_est],
        "H128_ckpt_4h_XGB": rep_cache["H128_ckpt_4h_XGB"][ok4_est],
        "Ded_PSG_plus_4hist": ded_npz["shhs_Ded_PSG_plus_4hist"][ok4_est],
    }
    unint_pairs = {
        "M2h_vs_M4d": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "H128_4h_vs_Z5L_4h": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h": ("H128_ckpt_4h_XGB", "M2h_xgb"),
        "Ded4h_vs_M2h": ("Ded_PSG_plus_4hist", "M2h_xgb"),
    }
    unint_res = run_unified_bootstrap(y_shhs[ok4_est], rids_shhs[ok4_est], unint_preds, unint_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)

    ind_res = run_unified_bootstrap(
        y_shhs[est_mask], rids_shhs[est_mask],
        {
            "M2h_xgb": oof_m2h[est_mask],
            "M2h_plus_exact_lagind_xgb": oof_m2h_ind[est_mask],
            "M4_4hist_diffs_xgb": oof_m4d[est_mask],
            "M4_4hist_diffs_plus_exact_lagind_xgb": oof_m4d_ind[est_mask],
        },
        {
            "M2h_ind_vs_M2h": ("M2h_plus_exact_lagind_xgb", "M2h_xgb"),
            "M4d_ind_vs_M4d": ("M4_4hist_diffs_plus_exact_lagind_xgb", "M4_4hist_diffs_xgb"),
        },
        n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    print(f"  [Exact Unint Est N3] M4d={unint_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, Z5L+4h={unint_res['models']['Z5_lags_4h_XGB']['auroc']:.4f}, M2h={unint_res['models']['M2h_xgb']['auroc']:.4f}, H128+4h={unint_res['models']['H128_ckpt_4h_XGB']['auroc']:.4f}, Ded4h={unint_res['models']['Ded_PSG_plus_4hist']['auroc']:.4f}", flush=True)
    print(f"  [Exact LagInd Est N3] M2h={ind_res['models']['M2h_xgb']['auroc']:.4f}->{ind_res['models']['M2h_plus_exact_lagind_xgb']['auroc']:.4f} (p={ind_res['pairs']['M2h_ind_vs_M2h']['p_auroc']:.4f}) | M4d={ind_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f}->{ind_res['models']['M4_4hist_diffs_plus_exact_lagind_xgb']['auroc']:.4f} (p={ind_res['pairs']['M4d_ind_vs_M4d']['p_auroc']:.4f})", flush=True)
    out["fix_4b_exact_uninterrupted_lag"] = {
        "reconciliation": recon,
        "uninterrupted_established_n3": unint_res,
        "full_established_n3_with_exact_lag_indicators": ind_res,
    }

    # =========================================================================
    # 2. FIX 4C: Corrected DOD-H Zero-Offset Sensitivity (exact primary spectral_ratio_depth)
    # =========================================================================
    print("\n=== [2/5] Fix 4C: Corrected DOD-H Zero-Offset Sensitivity (Primary Spectral Ratio & Hyperparams) ===", flush=True)
    clf_m2h_ext = xgb.XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist",
    ).fit(sub[m2h_ext].to_numpy(dtype=np.float64), y_shhs)
    clf_m4d_ext = xgb.XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist",
    ).fit(sub[m4_4hist_diffs].to_numpy(dtype=np.float64), y_shhs)

    dh_feat = pd.read_csv(args.features / "dodh_features_64hz.csv.gz")
    dh_zc = pd.read_csv(args.stagers / "dodh_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
    dh_feat = dh_feat.merge(dh_zc, on=["rid", "epoch_idx"], how="left")
    dh_n3 = dh_feat[(dh_feat["stage"] == 3) & (dh_feat["exit_2min"].isin([0, 1]))].copy()
    dh_n3 = dh_n3[dh_n3["sp_err"].isna() | (dh_n3["sp_err"] <= 0.15)].copy()
    # IMPORTANT: add_causal_backward_diffs sets spectral_ratio_depth = log(delta/(alpha+sigma+beta))
    # Do NOT overwrite spectral_ratio_depth!
    dh_n3 = add_causal_backward_diffs(dh_n3, "rid", phys_diff_cols + tuple(deep_cols))
    dh_clean = dh_n3.dropna(subset=req_ext).copy().reset_index(drop=True)
    p_dh_m2h = clf_m2h_ext.predict_proba(dh_clean[m2h_ext].to_numpy(dtype=np.float64))[:, 1]
    p_dh_m4d = clf_m4d_ext.predict_proba(dh_clean[m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1]
    p_dh_ded = ded_npz["ext_dodh_all_n3_Ded_PSG_plus_4hist"].astype(np.float64)
    assert len(p_dh_ded) == len(dh_clean)

    m_off0 = ~dh_clean["rid"].isin(OFFSET_DODH_RIDS).to_numpy()
    m_off0_55 = m_off0 & (dh_clean["n_agree_n3"].to_numpy() == 5)
    dh_pairs = {
        "M2h_vs_M4d": ("M2h_ext_xgb", "M4_4hist_diffs_xgb"),
        "Ded4h_vs_M4d": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "Ded4h_vs_M2h": ("Ded_PSG_plus_4hist", "M2h_ext_xgb"),
    }
    b_dh_all_off0 = run_unified_bootstrap(
        dh_clean.loc[m_off0, "exit_2min"].to_numpy(dtype=np.int64),
        dh_clean.loc[m_off0, "rid"].to_numpy(),
        {"M4_4hist_diffs_xgb": p_dh_m4d[m_off0], "M2h_ext_xgb": p_dh_m2h[m_off0], "Ded_PSG_plus_4hist": p_dh_ded[m_off0]},
        dh_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    b_dh_55_off0 = run_unified_bootstrap(
        dh_clean.loc[m_off0_55, "exit_2min"].to_numpy(dtype=np.int64),
        dh_clean.loc[m_off0_55, "rid"].to_numpy(),
        {"M4_4hist_diffs_xgb": p_dh_m4d[m_off0_55], "M2h_ext_xgb": p_dh_m2h[m_off0_55], "Ded_PSG_plus_4hist": p_dh_ded[m_off0_55]},
        dh_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    print(f"  [DOD-H Off0 All n={m_off0.sum()}] M4d={b_dh_all_off0['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, M2h={b_dh_all_off0['models']['M2h_ext_xgb']['auroc']:.4f}, Ded4h={b_dh_all_off0['models']['Ded_PSG_plus_4hist']['auroc']:.4f} | p(M2h-M4d)={b_dh_all_off0['pairs']['M2h_vs_M4d']['p_auroc']:.4f}, p(Ded-M2h)={b_dh_all_off0['pairs']['Ded4h_vs_M2h']['p_auroc']:.4f}", flush=True)
    print(f"  [DOD-H Off0 5/5 n={m_off0_55.sum()}] M4d={b_dh_55_off0['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, M2h={b_dh_55_off0['models']['M2h_ext_xgb']['auroc']:.4f}, Ded4h={b_dh_55_off0['models']['Ded_PSG_plus_4hist']['auroc']:.4f} | p(M2h-M4d)={b_dh_55_off0['pairs']['M2h_vs_M4d']['p_auroc']:.4f}, p(Ded-M2h)={b_dh_55_off0['pairs']['Ded4h_vs_M2h']['p_auroc']:.4f}", flush=True)
    out["fix_4c_dodh_offset0_corrected"] = {
        "all_n3_offset0": {"n_rows": int(m_off0.sum()), "n_subjects": int(dh_clean.loc[m_off0, "rid"].nunique()), **b_dh_all_off0},
        "unanimous_5of5_offset0": {"n_rows": int(m_off0_55.sum()), "n_subjects": int(dh_clean.loc[m_off0_55, "rid"].nunique()), **b_dh_55_off0},
    }

    # =========================================================================
    # 3. SECTION 3A: Matched Lag-Availability Experiment + Reversal Magnitude CIs (Seeds 0, 1, 2)
    # =========================================================================
    print("\n=== [3/5] Section 3A: Matched Lag-Availability Probing & Reversal-Magnitude 95% CIs ===", flush=True)
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}
    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)
    LAGIND_all = sub[lag_ind_cols].to_numpy(dtype=np.float64)

    # First: Seed 0 matched lag-availability probing (standard vs +ok_lag1/2/4 on BOTH H128 & Z5+lags & Z5!)
    # AND cache seed 0 representations for Module 4 (external probing)!
    matched_models = [
        "Z5_0h_LR", "Z5_lags_0h_LR", "H128_0h_LR",
        "Z5_0h_XGB", "Z5_lags_0h_XGB", "H128_0h_XGB",
        "Z5_0h_ind_LR", "Z5_lags_0h_ind_LR", "H128_0h_ind_LR",
        "Z5_0h_ind_XGB", "Z5_lags_0h_ind_XGB", "H128_0h_ind_XGB",
        "Z5_4h_LR", "Z5_lags_4h_LR", "H128_4h_LR",
        "Z5_4h_XGB", "Z5_lags_4h_XGB", "H128_4h_XGB",
        "Z5_4h_ind_XGB", "Z5_lags_4h_ind_XGB", "H128_4h_ind_XGB",
    ]
    s0_preds = {nm: np.full(len(sub), np.nan, dtype=np.float64) for nm in matched_models}
    shhs_seed0_reps = {}

    for k in range(5):
        tk0 = time.time()
        ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
        meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
        rows_k, H_k, _, Z_k, P_k = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
        S4_k = build_s4_from_probs(P_k)
        sub_k = sub.iloc[rows_k].reset_index(drop=True)
        Z5_lags_k = build_array_lags(sub_k, Z_k, "z5")
        shhs_seed0_reps[k] = (rows_k, H_k, Z_k, P_k, S4_k, Z5_lags_k)

        hist_k = H4_all[rows_k]
        ind_k = LAGIND_all[rows_k]
        y_k = y_shhs[rows_k]
        in_k = inner_folds[rows_k]

        fmap = {
            "Z5_0h": Z_k,
            "Z5_lags_0h": Z5_lags_k,
            "H128_0h": H_k,
            "Z5_0h_ind": np.concatenate([Z_k, ind_k], axis=1),
            "Z5_lags_0h_ind": np.concatenate([Z5_lags_k, ind_k], axis=1),
            "H128_0h_ind": np.concatenate([H_k, ind_k], axis=1),
            "Z5_4h": np.concatenate([Z_k, hist_k], axis=1),
            "Z5_lags_4h": np.concatenate([Z5_lags_k, hist_k], axis=1),
            "H128_4h": np.concatenate([H_k, hist_k], axis=1),
            "Z5_4h_ind": np.concatenate([Z_k, hist_k, ind_k], axis=1),
            "Z5_lags_4h_ind": np.concatenate([Z5_lags_k, hist_k, ind_k], axis=1),
            "H128_4h_ind": np.concatenate([H_k, hist_k, ind_k], axis=1),
        }
        for m in range(5):
            tr, te = in_k != m, in_k == m
            te_rows = rows_k[te]
            for bnm, X_mat in fmap.items():
                if f"{bnm}_LR" in s0_preds:
                    sc = StandardScaler().fit(X_mat[tr])
                    clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_mat[tr]), y_k[tr])
                    s0_preds[f"{bnm}_LR"][te_rows] = clf_lr.predict_proba(sc.transform(X_mat[te]))[:, 1]
                cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
                clf_x = xgb.XGBClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                    n_jobs=args.n_jobs, random_state=4026 + k * 10 + m,
                    eval_metric="logloss", tree_method="hist",
                )
                clf_x.fit(X_mat[tr], y_k[tr])
                s0_preds[f"{bnm}_XGB"][te_rows] = clf_x.predict_proba(X_mat[te])[:, 1]
        print(f"  [Seed0 MatchedLag] Fold {k} done ({time.time()-tk0:.1f}s)", flush=True)

    s0_pairs = {
        "H128_0h_vs_Z5L_0h_XGB": ("H128_0h_XGB", "Z5_lags_0h_XGB"),
        "H128_0h_ind_vs_Z5L_0h_ind_XGB": ("H128_0h_ind_XGB", "Z5_lags_0h_ind_XGB"),
        "H128_0h_ind_vs_H128_0h_XGB": ("H128_0h_ind_XGB", "H128_0h_XGB"),
        "Z5L_0h_ind_vs_Z5L_0h_XGB": ("Z5_lags_0h_ind_XGB", "Z5_lags_0h_XGB"),
        "H128_4h_vs_Z5L_4h_XGB": ("H128_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_ind_vs_Z5L_4h_ind_XGB": ("H128_4h_ind_XGB", "Z5_lags_4h_ind_XGB"),
        "H128_0h_ind_vs_Z5L_0h_ind_LR": ("H128_0h_ind_LR", "Z5_lags_0h_ind_LR"),
    }
    s0_boot = run_unified_bootstrap(y_shhs, rids_shhs, s0_preds, s0_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
    s0_rev = run_reversal_bootstrap(
        y_shhs, rids_shhs, s0_preds,
        {
            "reversal_standard_XGB": ("H128_4h_XGB", "Z5_lags_4h_XGB", "H128_0h_XGB", "Z5_lags_0h_XGB"),
            "reversal_matched_lagind_XGB": ("H128_4h_ind_XGB", "Z5_lags_4h_ind_XGB", "H128_0h_ind_XGB", "Z5_lags_0h_ind_XGB"),
            "reversal_standard_LR": ("H128_4h_LR", "Z5_lags_4h_LR", "H128_0h_LR", "Z5_lags_0h_LR"),
        },
        n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    print(f"  [MatchedLag 0h XGB] Standard: H128={s0_boot['models']['H128_0h_XGB']['auroc']:.4f} vs Z5L={s0_boot['models']['Z5_lags_0h_XGB']['auroc']:.4f} (d={s0_boot['pairs']['H128_0h_vs_Z5L_0h_XGB']['delta_auroc']:+.4f})", flush=True)
    print(f"  [MatchedLag 0h XGB] +LagInd:  H128={s0_boot['models']['H128_0h_ind_XGB']['auroc']:.4f} vs Z5L={s0_boot['models']['Z5_lags_0h_ind_XGB']['auroc']:.4f} (d={s0_boot['pairs']['H128_0h_ind_vs_Z5L_0h_ind_XGB']['delta_auroc']:+.4f}, p={s0_boot['pairs']['H128_0h_ind_vs_Z5L_0h_ind_XGB']['p_auroc']:.4f})", flush=True)
    print(f"  [MatchedLag 4h XGB] +LagInd:  H128={s0_boot['models']['H128_4h_ind_XGB']['auroc']:.4f} vs Z5L={s0_boot['models']['Z5_lags_4h_ind_XGB']['auroc']:.4f} (d={s0_boot['pairs']['H128_4h_ind_vs_Z5L_4h_ind_XGB']['delta_auroc']:+.4f}, p={s0_boot['pairs']['H128_4h_ind_vs_Z5L_4h_ind_XGB']['p_auroc']:.4f})", flush=True)
    print(f"  [Reversal CI Seed0] Standard XGB: {s0_rev['reversal_standard_XGB']}", flush=True)
    print(f"  [Reversal CI Seed0] Matched+Ind XGB: {s0_rev['reversal_matched_lagind_XGB']}", flush=True)

    # Also compute reversal CIs for seeds 1 & 2 (only the 4 XGB models needed -> super fast!)
    rev_by_seed = {"seed0": s0_rev}
    for s_idx in (1, 2):
        ts0 = time.time()
        sp = {nm: np.full(len(sub), np.nan, dtype=np.float64) for nm in ("Z5_lags_0h_XGB", "H128_0h_XGB", "Z5_lags_4h_XGB", "H128_4h_XGB", "Z5_lags_0h_ind_XGB", "H128_0h_ind_XGB")}
        for k in range(5):
            ckpt = args.models / "causal" / f"causal_fold{k}_seed{s_idx}.pt"
            meta_j = args.models / "causal" / f"causal_fold{k}_seed{s_idx}.json"
            rows_k, H_k, _, Z_k, _ = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
            sub_k = sub.iloc[rows_k].reset_index(drop=True)
            Z5_lags_k = build_array_lags(sub_k, Z_k, "z5")
            hist_k = H4_all[rows_k]
            ind_k = LAGIND_all[rows_k]
            y_k = y_shhs[rows_k]
            in_k = inner_folds[rows_k]
            fmap = {
                "Z5_lags_0h_XGB": Z5_lags_k,
                "H128_0h_XGB": H_k,
                "Z5_lags_4h_XGB": np.concatenate([Z5_lags_k, hist_k], axis=1),
                "H128_4h_XGB": np.concatenate([H_k, hist_k], axis=1),
                "Z5_lags_0h_ind_XGB": np.concatenate([Z5_lags_k, ind_k], axis=1),
                "H128_0h_ind_XGB": np.concatenate([H_k, ind_k], axis=1),
            }
            for m in range(5):
                tr, te = in_k != m, in_k == m
                te_rows = rows_k[te]
                for nm, X_mat in fmap.items():
                    cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
                    clf_x = xgb.XGBClassifier(
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                        n_jobs=args.n_jobs, random_state=4026 + s_idx * 1000 + k * 10 + m,
                        eval_metric="logloss", tree_method="hist",
                    ).fit(X_mat[tr], y_k[tr])
                    sp[nm][te_rows] = clf_x.predict_proba(X_mat[te])[:, 1]
        r_s = run_reversal_bootstrap(
            y_shhs, rids_shhs, sp,
            {"reversal_standard_XGB": ("H128_4h_XGB", "Z5_lags_4h_XGB", "H128_0h_XGB", "Z5_lags_0h_XGB")},
            n_boot=args.n_boot, seed=args.seed, n_workers=16,
        )
        b_ind_s = run_unified_bootstrap(
            y_shhs, rids_shhs,
            {"H128_0h_ind_XGB": sp["H128_0h_ind_XGB"], "Z5_lags_0h_ind_XGB": sp["Z5_lags_0h_ind_XGB"]},
            {"H128_0h_ind_vs_Z5L_0h_ind_XGB": ("H128_0h_ind_XGB", "Z5_lags_0h_ind_XGB")},
            n_boot=args.n_boot, seed=args.seed, n_workers=16,
        )
        rev_by_seed[f"seed{s_idx}"] = {**r_s, "matched_0h_ind": b_ind_s}
        print(f"  [Seed {s_idx}] ({time.time()-ts0:.1f}s) RevCI={r_s['reversal_standard_XGB']} | 0h+Ind: H128={b_ind_s['models']['H128_0h_ind_XGB']['auroc']:.4f} vs Z5L={b_ind_s['models']['Z5_lags_0h_ind_XGB']['auroc']:.4f}", flush=True)

    out["sec_3a_matched_lag_and_reversal"] = {
        "seed0_matched_lag_probing": s0_boot,
        "reversal_magnitudes_by_seed": rev_by_seed,
    }

    # =========================================================================
    # 4 & 5. SECTION 3B (Holm-Adjusted External Probing AUROC & Brier) +
    #        SECTION 7 (Participant-Clustered Calibration Curve CIs for Fig S2)
    # =========================================================================
    print("\n=== [4/5] Section 3B & Fig S2: Holm-Adjusted External Probing + Clustered Calibration CIs ===", flush=True)
    dodo_inv = pd.read_csv(args.features / "dodo_inventory.csv")
    valid_dodo_rids = set(dodo_inv.loc[dodo_inv["n_scorers"] == 5, "rid"].unique())
    base_cohorts = [
        ("dodh", "dodh_features_64hz.csv.gz", "dodh", "npz_dodh", "rid", "rid", None),
        ("dodo", "dodo_features_64hz.csv.gz", "dodo", "npz_dodo", "rid", "rid", valid_dodo_rids),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "npz_sleep_edf_sc", "rid", "subject_id", None),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "npz_sleep_edf_st", "rid", "subject_id", None),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "npz_anphy", "subject_id", "subject_id", None),
    ]
    ext_dfs, ext_tab_preds, ext_packs_map = {}, {}, {}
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
        ded_lbl = f"{cname}_all_n3" if cname in ("dodh", "dodo") else cname
        p_ded4 = ded_npz[f"ext_{ded_lbl}_Ded_PSG_plus_4hist"].astype(np.float64)
        if keep_rids is not None:
            km = en3_full[night_col].isin(keep_rids).to_numpy()
            en3 = en3_full.loc[km].copy().reset_index(drop=True)
            p_ded4 = p_ded4[km]
        else:
            en3 = en3_full
        ext_dfs[cname] = (en3, night_col, subj_col)
        ext_tab_preds[cname] = {
            "M2h_ext_xgb": clf_m2h_ext.predict_proba(en3[m2h_ext].to_numpy(dtype=np.float64))[:, 1],
            "M4_4hist_diffs_xgb": clf_m4d_ext.predict_proba(en3[m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1],
            "Ded_PSG_plus_4hist": p_ded4,
        }
        X_e, spans_e = load_external_npz_mem(args.features / npz_sub)
        pks_e = build_night_index_pack(X_e, spans_e, en3, night_col, hist4_cols)
        ext_packs_map[cname] = (X_e, pks_e, en3[hist4_cols].to_numpy(dtype=np.float64))

    # Fit fold-k frozen seed-0 probes and score all 5 external cohorts
    ep_names = ["S4_0h_XGB", "Z5_lags_0h_XGB", "H128_0h_XGB", "S4_4h_XGB", "Z5_4h_XGB", "Z5_lags_4h_XGB", "H128_4h_XGB"]
    ext_pr_sums = {c: {pn: np.zeros(len(ext_dfs[c][0]), dtype=np.float64) for pn in ep_names} for c in ext_dfs}
    for k in range(5):
        ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
        meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
        rows_k, H_k, Z_k, P_k, S4_k, Z5_lags_k = shhs_seed0_reps[k]
        hist_k = H4_all[rows_k]
        y_k = y_shhs[rows_k]
        tr_feats = {
            "S4_0h_XGB": S4_k,
            "Z5_lags_0h_XGB": Z5_lags_k,
            "H128_0h_XGB": H_k,
            "S4_4h_XGB": np.concatenate([S4_k, hist_k], axis=1),
            "Z5_4h_XGB": np.concatenate([Z_k, hist_k], axis=1),
            "Z5_lags_4h_XGB": np.concatenate([Z5_lags_k, hist_k], axis=1),
            "H128_4h_XGB": np.concatenate([H_k, hist_k], axis=1),
        }
        clfs_k = {}
        for pn, X_mat in tr_feats.items():
            cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
            clfs_k[pn] = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                n_jobs=args.n_jobs, random_state=7026 + k,
                eval_metric="logloss", tree_method="hist",
            ).fit(X_mat, y_k)
        for cname, (X_e, pks_e, hist_e) in ext_packs_map.items():
            en3, night_col, _ = ext_dfs[cname]
            r_e, H_e, _, Z_e, P_e = extract_same_ckpt_representations(ckpt, meta_j, X_e, pks_e, device)
            ord_e = np.argsort(r_e)
            H_e, Z_e, P_e = H_e[ord_e], Z_e[ord_e], P_e[ord_e]
            S4_e = build_s4_from_probs(P_e)
            tmp_e = pd.DataFrame({"rid": en3[night_col].to_numpy(), "epoch_idx": en3["epoch_idx"].to_numpy()})
            Z5_lags_e = build_array_lags(tmp_e, Z_e, "z5")
            e_feats = {
                "S4_0h_XGB": S4_e,
                "Z5_lags_0h_XGB": Z5_lags_e,
                "H128_0h_XGB": H_e,
                "S4_4h_XGB": np.concatenate([S4_e, hist_e], axis=1),
                "Z5_4h_XGB": np.concatenate([Z_e, hist_e], axis=1),
                "Z5_lags_4h_XGB": np.concatenate([Z5_lags_e, hist_e], axis=1),
                "H128_4h_XGB": np.concatenate([H_e, hist_e], axis=1),
            }
            for pn, clf in clfs_k.items():
                ext_pr_sums[cname][pn] += clf.predict_proba(e_feats[pn])[:, 1] / 5.0

    ext_probe_pairs = {
        "H128_4h_vs_Z5L_4h": ("H128_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_0h_vs_Z5L_0h": ("H128_0h_XGB", "Z5_lags_0h_XGB"),
        "H128_4h_vs_S4_4h": ("H128_4h_XGB", "S4_4h_XGB"),
        "M2h_ext_vs_H128_4h": ("M2h_ext_xgb", "H128_4h_XGB"),
        "M2h_ext_vs_Z5L_4h": ("M2h_ext_xgb", "Z5_lags_4h_XGB"),
        "Ded4h_vs_H128_4h": ("Ded_PSG_plus_4hist", "H128_4h_XGB"),
    }
    eval_specs = [
        ("dodh_all_n3", "dodh", False),
        ("dodh_unanimous_5of5_n3", "dodh", True),
        ("dodo_all_n3", "dodo", False),
        ("dodo_unanimous_5of5_n3", "dodo", True),
        ("sleep_edf_sc", "sleep_edf_sc", False),
        ("sleep_edf_st", "sleep_edf_st", False),
        ("anphy", "anphy", False),
    ]
    ext_pr_out = {}
    cal_clust = {
        "shhs1_oof": {
            "M2h_xgb": reliability_curve_10bin_clustered(y_shhs, oof_m2h, rids_shhs, n_boot=args.n_boot, seed=args.seed),
            "M4_4hist_diffs_xgb": reliability_curve_10bin_clustered(y_shhs, oof_m4d, rids_shhs, n_boot=args.n_boot, seed=args.seed),
            "Ded_PSG_plus_4hist": reliability_curve_10bin_clustered(y_shhs, ded_npz["shhs_Ded_PSG_plus_4hist"], rids_shhs, n_boot=args.n_boot, seed=args.seed),
        }
    }
    for label, cname, only_unan in eval_specs:
        en3, night_col, subj_col = ext_dfs[cname]
        p_all = {**ext_pr_sums[cname], **ext_tab_preds[cname]}
        if only_unan:
            m_u = (en3["n_agree_n3"] == 5).to_numpy()
            en3_ev = en3.loc[m_u].reset_index(drop=True)
            p_ev = {k: v[m_u] for k, v in p_all.items()}
        else:
            en3_ev, p_ev = en3, p_all
        ye = en3_ev["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3_ev[subj_col].to_numpy()
        b_res = run_unified_bootstrap(ye, ge, p_ev, ext_probe_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        ext_pr_out[label] = {"n_rows": int(len(en3_ev)), "n_subjects": int(en3_ev[subj_col].nunique()), **b_res}
        if not only_unan:
            cal_clust[label] = {
                "M2h_ext_xgb": reliability_curve_10bin_clustered(ye, p_ev["M2h_ext_xgb"], ge, n_boot=args.n_boot, seed=args.seed),
                "M4_4hist_diffs_xgb": reliability_curve_10bin_clustered(ye, p_ev["M4_4hist_diffs_xgb"], ge, n_boot=args.n_boot, seed=args.seed),
                "Ded_PSG_plus_4hist": reliability_curve_10bin_clustered(ye, p_ev["Ded_PSG_plus_4hist"], ge, n_boot=args.n_boot, seed=args.seed),
            }

    # Holm-Bonferroni adjustment across primary (m=5) and secondary (m=2) for BOTH AUROC and Brier!
    prim = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    for pk in ext_probe_pairs:
        ha_p = holm_adjust([ext_pr_out[c]["pairs"][pk]["p_auroc"] for c in prim])
        hb_p = holm_adjust([ext_pr_out[c]["pairs"][pk]["p_brier"] for c in prim])
        for i, c in enumerate(prim):
            ext_pr_out[c]["pairs"][pk]["p_auroc_holm_primary5"] = ha_p[i]
            ext_pr_out[c]["pairs"][pk]["p_brier_holm_primary5"] = hb_p[i]
        ha_s = holm_adjust([ext_pr_out[c]["pairs"][pk]["p_auroc"] for c in sec])
        hb_s = holm_adjust([ext_pr_out[c]["pairs"][pk]["p_brier"] for c in sec])
        for i, c in enumerate(sec):
            ext_pr_out[c]["pairs"][pk]["p_auroc_holm_secondary2"] = ha_s[i]
            ext_pr_out[c]["pairs"][pk]["p_brier_holm_secondary2"] = hb_s[i]

    for c in prim:
        pr = ext_pr_out[c]["pairs"]
        print(
            f"  [ExtHolm {c:13s}] H128-Z5L_4h: dAUC={pr['H128_4h_vs_Z5L_4h']['delta_auroc']:+.4f} "
            f"[{pr['H128_4h_vs_Z5L_4h']['delta_auroc_ci95'][0]:+.4f},{pr['H128_4h_vs_Z5L_4h']['delta_auroc_ci95'][1]:+.4f}] "
            f"p_holm={pr['H128_4h_vs_Z5L_4h']['p_auroc_holm_primary5']:.4f} | "
            f"M2h-H128 Brier={pr['M2h_ext_vs_H128_4h']['delta_brier']:+.4f} (p_holm={pr['M2h_ext_vs_H128_4h']['p_brier_holm_primary5']:.4f}) | "
            f"M2h-Z5L Brier={pr['M2h_ext_vs_Z5L_4h']['delta_brier']:+.4f} (p_holm={pr['M2h_ext_vs_Z5L_4h']['p_brier_holm_primary5']:.4f})",
            flush=True,
        )

    out["sec_3b_external_probing_holm"] = ext_pr_out
    out["figS2_reliability_curves_clustered"] = cal_clust

    out_p = args.out / "precision_revision_suite.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[Exp14] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
