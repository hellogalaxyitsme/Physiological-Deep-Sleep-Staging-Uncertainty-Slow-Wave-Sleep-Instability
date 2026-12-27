#!/usr/bin/env python3
"""Standalone lag-availability baseline on canonical SHHS-1 N3 epochs.

Evaluates 5-fold subject-grouped logistic regression, 250-tree XGBoost, and
within-outer-fold 200-tree XGBoost using only the three binary consecutive-lag
availability indicators (ok_lag1, ok_lag2, ok_lag4).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import (
    add_causal_backward_diffs,
    eval_cv_classifier,
)
from run_precision_revision_suite import compute_exact_lag_availability
from run_representation_and_verification import run_unified_bootstrap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate standalone lag-availability indicators on canonical SHHS-1 N3 epochs."
    )
    parser.add_argument("--features", type=Path, required=True, help="Feature directory")
    parser.add_argument("--stagers", type=Path, required=True, help="Stager predictions directory")
    parser.add_argument("--out", type=Path, required=True, help="Output results directory")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap draws")
    parser.add_argument("--seed", type=int, default=20261216, help="Random seed")
    parser.add_argument("--n-jobs", type=int, default=16, help="Parallel workers")
    args = parser.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = compute_exact_lag_availability(n3, "rid")

    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_jsd", "causal_n3_n2_logodds"]
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))

    req_cols = [
        "delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean",
        "tso_min", "elapsed_bout_min", "cum_n3_min_sofar", "log_cum_swa",
        "ae", "ao", "so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel",
        "sef95", "spectral_ratio", "lzc", "pe", "se", "hjorth_mob", "hjorth_comp",
    ] + deep_cols
    req_cols = [c for c in req_cols if c in n3.columns]
    sub = n3.dropna(subset=req_cols).copy().reset_index(drop=True)

    ind_cols = ["ok_lag1", "ok_lag2", "ok_lag4"]
    folds = sub["fold"].to_numpy(dtype=np.int64)
    y = sub["exit_2min"].to_numpy(dtype=np.int64)
    groups = sub["rid"].to_numpy()

    p_lr = eval_cv_classifier(sub, ind_cols, "exit_2min", folds, kind="logreg", n_jobs=args.n_jobs)
    p_xgb = eval_cv_classifier(sub, ind_cols, "exit_2min", folds, kind="xgb", n_jobs=args.n_jobs)

    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rmap = {r: idx % 5 for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rmap).to_numpy(dtype=np.int64)

    X_ind = sub[ind_cols].to_numpy(dtype=np.float64)
    p_xgb_nested = np.zeros(len(sub), dtype=np.float64)
    for k in range(5):
        idx_k = np.where(folds == k)[0]
        Xk, yk, ik = X_ind[idx_k], y[idx_k], inner_folds[idx_k]
        for j in range(5):
            tr = ik != j
            va = ik == j
            clf = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=args.n_jobs,
                random_state=42 + k * 10 + j,
            )
            clf.fit(Xk[tr], yk[tr])
            p_xgb_nested[idx_k[va]] = clf.predict_proba(Xk[va])[:, 1]

    preds = {
        "LagInd_only_lr": p_lr,
        "LagInd_only_xgb": p_xgb,
        "LagInd_only_xgb_nested200": p_xgb_nested,
    }
    pairs = {"xgb_vs_lr": ("LagInd_only_xgb", "LagInd_only_lr")}
    boot = run_unified_bootstrap(
        y, groups, preds, pairs, n_boot=args.n_boot, seed=args.seed, n_workers=args.n_jobs
    )

    pat = sub[ind_cols].value_counts().sort_index()
    pattern_summary = {}
    for k, v in pat.items():
        mask = (sub["ok_lag1"] == k[0]) & (sub["ok_lag2"] == k[1]) & (sub["ok_lag4"] == k[2])
        pattern_summary[str(tuple(int(x) for x in k))] = {
            "n_epochs": int(v),
            "pct": float(100.0 * v / len(sub)),
            "exit_2min_rate": float(sub.loc[mask, "exit_2min"].mean()),
        }

    out_obj = {
        "experiment": "lag_availability_only_baseline",
        "cohort": "SHHS-1 canonical complete-case N3",
        "n_epochs": int(len(sub)),
        "n_nights": int(sub["rid"].nunique()),
        "predictors": ind_cols,
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "pattern_summary": pattern_summary,
        "models": boot["models"],
        "pairs": boot["pairs"],
    }
    out_path = args.out / "lag_availability_only_baseline.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} ({len(sub)} epochs, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
