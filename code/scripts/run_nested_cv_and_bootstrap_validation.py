#!/usr/bin/env python3
"""Strictly Nested Cross-Fitting, Matched-History Ablation, and Participant-Clustered Bootstrap Validation.

Evaluates three complementary validation analyses:
  9A. Strictly Nested Within-Outer-Fold Cross-Fitting Sensitivity Check on SHHS-1:
      Evaluates all Stage-2 hazard models (LogReg + XGBoost) and neural-output
      regressors (R^2) strictly inside each outer fold k using 5 inner subject-level
      folds. Because Stage-1 stager f_{-k} was trained strictly on folds != k and
      never accessed any subject in fold k, this yields 100% cross-fold-independent
      Stage-2 predictions across all 517,543 N3 epochs without Stage-1 leakage.
  9B. SHHS-1 Component & Matched-History Ablation + 2,000-Draw Subject-Clustered
      Bootstraps:
      Compares history-only (2 vs 4 covariates), neural-only (0 history),
      physiology-only (0 history), matched 2-history, matched 4-history, and
      matched 4-history + 2-min backward-lag neural models, plus paired 2,000-draw
      subject-clustered bootstrap CIs and two-sided add-one p-values for all
      headline SHHS-1 contrasts (including M2h vs M4 and signed vs unsigned index).
  9C. External Frozen Transfer Uncertainty, Event Prevalence, Paired Delta-AUROC
      Tests, and External M2h (Logistic & XGBoost) across all 7 external subsets:
      Computes exact positive exit counts/prevalence, unique participant counts,
      2,000-draw participant-clustered bootstrap 95% CIs, and paired delta-AUROC
      tests across DOD-H (All & 5/5), DOD-O (All & 5/5), Sleep-EDF SC, Sleep-EDF ST,
      and ANPHY-Sleep.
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
import xgboost as xgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged

# Shared globals for fork-based multiprocessing worker pool (Linux)
_G_Y: np.ndarray | None = None
_G_INV: np.ndarray | None = None
_G_N_CLUST: int = 0
_G_PREDS: dict[str, np.ndarray] = {}
# Pre-sorted per-model structures for exact O(N) weighted AUROC/AUPRC/Brier
_G_SORTED: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _exact_weighted_metrics_presorted(
    w: np.ndarray,
    order: np.ndarray,
    y_ord: np.ndarray,
    thresh_idx: np.ndarray,
    sq_err: np.ndarray,
) -> tuple[float, float, float]:
    """Exact weighted AUROC, AUPRC, and Brier identical to sklearn without re-sorting."""
    w_ord = w[order]
    tps = np.cumsum(w_ord * y_ord)[thresh_idx]
    fps = np.cumsum(w_ord * (1.0 - y_ord))[thresh_idx]
    tot_pos = tps[-1]
    tot_neg = fps[-1]
    tpr = tps / tot_pos
    fpr = fps / tot_neg
    # Exact trapezoidal ROC AUC including (0, 0)
    fpr_full = np.empty(len(fpr) + 1, dtype=np.float64)
    tpr_full = np.empty(len(tpr) + 1, dtype=np.float64)
    fpr_full[0] = 0.0
    tpr_full[0] = 0.0
    fpr_full[1:] = fpr
    tpr_full[1:] = tpr
    auroc = float((np.trapezoid(tpr_full, fpr_full) if hasattr(np, 'trapezoid') else np.trapz(tpr_full, fpr_full)))
    # Exact sklearn average_precision_score (stepwise precision * delta_recall)
    d_tpr = np.diff(tpr_full)
    denom = tps + fps
    prec = np.where(denom > 0.0, tps / np.where(denom > 0.0, denom, 1.0), 0.0)
    auprc = float(np.sum(d_tpr * prec))
    brier = float(np.dot(w, sq_err) / np.sum(w))
    return auroc, auprc, brier


def _boot_worker(args: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Compute exact AUROC, AUPRC, Brier across all models for a batch of bootstrap draws."""
    start_idx, n_draws, seed = args
    rng = np.random.default_rng(seed + start_idx)
    y = _G_Y
    inv = _G_INV
    n_c = _G_N_CLUST
    names = list(_G_SORTED.keys())
    probs_p = np.full(n_c, 1.0 / n_c, dtype=np.float64)

    out_auc = {m: np.empty(n_draws, dtype=np.float64) for m in names}
    out_ap = {m: np.empty(n_draws, dtype=np.float64) for m in names}
    out_br = {m: np.empty(n_draws, dtype=np.float64) for m in names}

    for b in range(n_draws):
        for _ in range(20):
            w_c = rng.multinomial(n_c, probs_p)
            w = w_c[inv].astype(np.float64)
            pos_w = float(w[y == 1].sum())
            neg_w = float(w[y == 0].sum())
            if pos_w > 0 and neg_w > 0:
                break
        for m in names:
            order, y_ord, thresh_idx, sq_err = _G_SORTED[m]
            a, ap, br = _exact_weighted_metrics_presorted(w, order, y_ord, thresh_idx, sq_err)
            out_auc[m][b] = a
            out_ap[m][b] = ap
            out_br[m][b] = br

    return {"auroc": out_auc, "auprc": out_ap, "brier": out_br}


def run_parallel_cluster_bootstrap(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    clusters: np.ndarray,
    pairs: list[tuple[str, str]],
    n_boot: int = 2000,
    seed: int = 20261209,
    n_workers: int = 24,
) -> dict:
    """Exact participant-clustered bootstrap for single-model CIs and paired deltas."""
    global _G_Y, _G_INV, _G_N_CLUST, _G_PREDS, _G_SORTED
    uniq, inv = np.unique(clusters, return_inverse=True)
    _G_Y = y.astype(np.int64, copy=False)
    _G_INV = inv.astype(np.int64, copy=False)
    _G_N_CLUST = int(len(uniq))
    _G_PREDS = {k: np.asarray(v, dtype=np.float64) for k, v in preds.items()}
    _G_SORTED = {}
    y_f = _G_Y.astype(np.float64)
    for k, p in _G_PREDS.items():
        order = np.argsort(-p, kind="mergesort")
        p_ord = p[order]
        y_ord = y_f[order]
        distinct = np.flatnonzero(np.diff(p_ord))
        thresh_idx = np.r_[distinct, len(p_ord) - 1]
        sq_err = (y_f - p) ** 2
        _G_SORTED[k] = (order, y_ord, thresh_idx, sq_err)

    # Exact verification check against sklearn on unit weights
    k0 = next(iter(_G_PREDS))
    a0, ap0, br0 = _exact_weighted_metrics_presorted(np.ones(len(y), dtype=np.float64), *_G_SORTED[k0])
    assert abs(a0 - roc_auc_score(_G_Y, _G_PREDS[k0])) < 1e-10, f"AUROC mismatch: {a0}"
    assert abs(ap0 - average_precision_score(_G_Y, _G_PREDS[k0])) < 1e-10, f"AUPRC mismatch: {ap0}"
    assert abs(br0 - brier_score_loss(_G_Y, _G_PREDS[k0])) < 1e-10, f"Brier mismatch: {br0}"

    n_workers = max(1, min(n_workers, n_boot))
    base_chunk = n_boot // n_workers
    rem = n_boot % n_workers
    tasks = []
    cur = 0
    for i in range(n_workers):
        sz = base_chunk + (1 if i < rem else 0)
        if sz > 0:
            tasks.append((cur, sz, seed + i * 9973))
            cur += sz

    if n_workers == 1 or len(y) < 5000:
        # Fast path for small external cohorts: 4 workers is plenty
        use_w = min(8, n_workers) if len(y) >= 1500 else 1
        if use_w == 1:
            parts = [_boot_worker((0, n_boot, seed))]
        else:
            tasks_s = []
            bc = n_boot // use_w
            rm = n_boot % use_w
            c0 = 0
            for i in range(use_w):
                sz = bc + (1 if i < rm else 0)
                if sz > 0:
                    tasks_s.append((c0, sz, seed + i * 9973))
                    c0 += sz
            with ProcessPoolExecutor(max_workers=use_w) as ex:
                parts = list(ex.map(_boot_worker, tasks_s))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_boot_worker, tasks))

    names = list(preds.keys())
    boot_auc = {m: np.concatenate([pt["auroc"][m] for pt in parts]) for m in names}
    boot_ap = {m: np.concatenate([pt["auprc"][m] for pt in parts]) for m in names}
    boot_br = {m: np.concatenate([pt["brier"][m] for pt in parts]) for m in names}

    models_out = {}
    for m in names:
        p = _G_PREDS[m]
        models_out[m] = {
            "auroc": float(roc_auc_score(y, p)),
            "auroc_ci95": [float(np.percentile(boot_auc[m], 2.5)), float(np.percentile(boot_auc[m], 97.5))],
            "auprc": float(average_precision_score(y, p)),
            "auprc_ci95": [float(np.percentile(boot_ap[m], 2.5)), float(np.percentile(boot_ap[m], 97.5))],
            "brier": float(brier_score_loss(y, p)),
            "brier_ci95": [float(np.percentile(boot_br[m], 2.5)), float(np.percentile(boot_br[m], 97.5))],
        }

    pairs_out = {}
    for new_m, base_m in pairs:
        if new_m not in boot_auc or base_m not in boot_auc:
            continue
        d_auc = boot_auc[new_m] - boot_auc[base_m]
        d_ap = boot_ap[new_m] - boot_ap[base_m]
        d_br = boot_br[new_m] - boot_br[base_m]
        p_auc = max(float(2.0 * min(np.mean(d_auc <= 0), np.mean(d_auc >= 0))), 1.0 / (n_boot + 1))
        p_ap = max(float(2.0 * min(np.mean(d_ap <= 0), np.mean(d_ap >= 0))), 1.0 / (n_boot + 1))
        p_br = max(float(2.0 * min(np.mean(d_br <= 0), np.mean(d_br >= 0))), 1.0 / (n_boot + 1))
        pairs_out[f"{new_m}_vs_{base_m}"] = {
            "delta_auroc": float(models_out[new_m]["auroc"] - models_out[base_m]["auroc"]),
            "delta_auroc_ci95": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
            "p_auroc": p_auc,
            "delta_auprc": float(models_out[new_m]["auprc"] - models_out[base_m]["auprc"]),
            "delta_auprc_ci95": [float(np.percentile(d_ap, 2.5)), float(np.percentile(d_ap, 97.5))],
            "p_auprc": p_ap,
            "delta_brier": float(models_out[new_m]["brier"] - models_out[base_m]["brier"]),
            "delta_brier_ci95": [float(np.percentile(d_br, 2.5)), float(np.percentile(d_br, 97.5))],
            "p_brier": p_br,
        }

    return {"n_boot": int(n_boot), "n_clusters": int(len(uniq)), "models": models_out, "paired": pairs_out}


def add_causal_backward_diffs(df: pd.DataFrame, night_col: str, cols: tuple[str, ...]) -> pd.DataFrame:
    """Strictly causal within-night backward finite differences (lags 1, 2, 4 epochs)."""
    df = df.sort_values([night_col, "epoch_idx"]).copy()
    ep_grp = df.groupby(night_col, sort=False)["epoch_idx"]
    ok1 = (df["epoch_idx"] - ep_grp.shift(1)) == 1
    ok2 = (df["epoch_idx"] - ep_grp.shift(2)) == 2
    ok4 = (df["epoch_idx"] - ep_grp.shift(4)) == 4
    for col in cols:
        if col not in df.columns:
            continue
        grp = df.groupby(night_col, sort=False)[col]
        p1, p2, p4 = grp.shift(1), grp.shift(2), grp.shift(4)
        df[f"{col}_diff_1ep"] = np.where(ok1 & p1.notna() & df[col].notna(), df[col] - p1, 0.0)
        df[f"{col}_diff_2ep"] = np.where(ok2 & p2.notna() & df[col].notna(), df[col] - p2, 0.0)
        df[f"{col}_diff_4ep"] = np.where(ok4 & p4.notna() & df[col].notna(), df[col] - p4, 0.0)
    if all(c in df.columns for c in ("delta_rel", "alpha_rel", "sigma_rel", "beta_rel")):
        fast = np.maximum(df["alpha_rel"] + df["sigma_rel"] + df["beta_rel"], 1e-6)
        df["spectral_ratio_depth"] = np.log(np.maximum(df["delta_rel"], 1e-6) / fast)
    return df


def eval_cv_classifier(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    folds: np.ndarray,
    kind: str = "logreg",
    n_jobs: int = 24,
) -> np.ndarray:
    X = df[cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.int64)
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
                n_jobs=n_jobs,
                random_state=2026 + int(k),
                eval_metric="logloss",
                tree_method="hist",
            )
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def eval_strictly_nested_classifier(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    outer_folds: np.ndarray,
    inner_folds: np.ndarray,
    kind: str = "logreg",
    n_jobs: int = 24,
) -> np.ndarray:
    """Strictly nested within-outer-fold CV:
    For each outer fold k (unseen by Stage-1 stager f_{-k}), Stage-2 models are trained
    and evaluated strictly via 5-fold subject CV inside fold k alone.
    """
    X = df[cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.int64)
    oof = np.full(len(df), np.nan, dtype=np.float64)
    for k in sorted(np.unique(outer_folds)):
        m_out = outer_folds == k
        idx_out = np.flatnonzero(m_out)
        Xk = X[idx_out]
        yk = y[idx_out]
        ik = inner_folds[idx_out]
        for m in sorted(np.unique(ik)):
            tr, te = ik != m, ik == m
            if kind == "logreg":
                sc = StandardScaler()
                clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.fit_transform(Xk[tr]), yk[tr])
                oof[idx_out[te]] = clf.predict_proba(sc.transform(Xk[te]))[:, 1]
            elif kind == "xgb":
                clf = xgb.XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    n_jobs=n_jobs,
                    random_state=2026 + int(k) * 10 + int(m),
                    eval_metric="logloss",
                    tree_method="hist",
                )
                clf.fit(Xk[tr], yk[tr])
                oof[idx_out[te]] = clf.predict_proba(Xk[te])[:, 1]
    return oof


def eval_strictly_nested_regressor(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    outer_folds: np.ndarray,
    inner_folds: np.ndarray,
    n_jobs: int = 24,
) -> dict:
    X = df[cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.float64)
    oof = np.full(len(df), np.nan, dtype=np.float64)
    for k in sorted(np.unique(outer_folds)):
        idx_out = np.flatnonzero(outer_folds == k)
        Xk = X[idx_out]
        yk = y[idx_out]
        ik = inner_folds[idx_out]
        for m in sorted(np.unique(ik)):
            tr, te = ik != m, ik == m
            reg = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=n_jobs,
                random_state=42 + int(k) * 10 + int(m),
                tree_method="hist",
            )
            reg.fit(Xk[tr], yk[tr])
            oof[idx_out[te]] = reg.predict(Xk[te])
    per_fold_r2 = [
        float(r2_score(y[outer_folds == k], oof[outer_folds == k]))
        for k in sorted(np.unique(outer_folds))
    ]
    return {
        "nested_oof_r2": float(r2_score(y, oof)),
        "nested_oof_r": float(np.corrcoef(y, oof)[0, 1]),
        "per_outer_fold_r2": per_fold_r2,
    }


def run_signed_vs_unsigned_boot2000(df_shhs: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Recompute OOF signed directional vs unsigned L2 norm test with B=2000."""
    n3 = df_shhs[(df_shhs["stage"] == 3) & (df_shhs["exit_2min"].isin([0, 1]))].dropna(
        subset=["delta_rel", "sw_occupancy", "sw_density", "ae", "lzc", "pe", "se", "tso_min", "elapsed_bout_min"]
    ).copy()
    covs = n3[["delta_rel", "sw_occupancy", "sw_density", "tso_min", "elapsed_bout_min"]].to_numpy(dtype=np.float64)
    folds = n3["fold"].to_numpy(dtype=np.int64)
    Y_raw = n3[["lzc", "pe", "se", "ae"]].to_numpy(dtype=np.float64)
    oof_l2 = np.full(len(n3), np.nan, dtype=np.float64)
    oof_signed = np.full(len(n3), np.nan, dtype=np.float64)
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

    # Note: raw scores (not probabilities) -> pass via roc_auc_score only with parallel bootstrap
    y_ss = n3["exit_2min"].to_numpy(dtype=np.int64)
    r_ss = n3["rid"].to_numpy()
    # Map scores linearly to [0, 1] strictly monotonically only so brier_score_loss in shared helper doesn't fail
    # (AUROC is strictly rank-invariant!)
    def to_01(x: np.ndarray) -> np.ndarray:
        lo, hi = float(np.min(x)), float(np.max(x))
        return (x - lo) / max(hi - lo, 1e-12)

    res = run_parallel_cluster_bootstrap(
        y=y_ss,
        preds={"unsigned_l2": to_01(oof_l2), "signed_idx": to_01(oof_signed)},
        clusters=r_ss,
        pairs=[("signed_idx", "unsigned_l2")],
        n_boot=n_boot,
        seed=20261209,
    )
    return {
        "n_epochs": int(len(n3)),
        "n_nights": int(n3["rid"].nunique()),
        "auroc_unsigned_l2": res["models"]["unsigned_l2"]["auroc"],
        "auroc_unsigned_l2_ci95": res["models"]["unsigned_l2"]["auroc_ci95"],
        "auroc_signed_idx": res["models"]["signed_idx"]["auroc"],
        "auroc_signed_idx_ci95": res["models"]["signed_idx"]["auroc_ci95"],
        "delta_auroc": res["paired"]["signed_idx_vs_unsigned_l2"]["delta_auroc"],
        "delta_auroc_ci95": res["paired"]["signed_idx_vs_unsigned_l2"]["delta_auroc_ci95"],
        "p_boot_2000": res["paired"]["signed_idx_vs_unsigned_l2"]["p_auroc"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[Validation] Loading SHHS-1 features + OOF stager outputs...", flush=True)
    df = load_shhs1_merged(args.features, args.stagers)
    n3 = df[(df["stage"] == 3) & (df["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()

    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))

    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist2_cols = ["tso_min", "elapsed_bout_min"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    ae_cols = ["ae", "ao"]
    lin_ext_cols = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth"]
    lin_full_cols = lin_ext_cols + ["sef95"]
    cplx_ext_cols = ["lzc", "pe", "se"]
    cplx_full_cols = cplx_ext_cols + ["hjorth_mob", "hjorth_comp"]
    phys_hist_diffs = [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    deep_hist_diffs = [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]

    m0 = sw_cols + hist4_cols
    m1 = m0 + ae_cols
    m1b = m1 + lin_full_cols
    m2 = m1b + cplx_full_cols
    m2h = m2 + phys_hist_diffs
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    phys_only_no_hist = sw_cols + ae_cols + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m2h_2hist = sw_cols + hist2_cols + ae_cols + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m0_2hist = sw_cols + hist2_cols
    m4_2hist = hist2_cols + deep_cols
    m4_4hist = hist4_cols + deep_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m5 = m1b + deep_cols
    m6 = m2h + deep_cols
    m6_ext = m2h_ext + deep_cols

    req = sorted(set(m6 + deep_hist_diffs))
    sub = n3.dropna(subset=req).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    # Deterministic 5-fold inner subject split inside each outer fold
    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in sorted(np.unique(outer_folds)):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)
    assert (inner_folds >= 0).all()

    print(
        f"[Validation] SHHS-1 clean N3: {len(sub):,} epochs, {sub['rid'].nunique():,} nights, "
        f"pos={int(y_shhs.sum()):,} ({y_shhs.mean():.4f})",
        flush=True,
    )

    out: dict = {
        "shhs1_meta": {
            "n_epochs": int(len(sub)),
            "n_nights": int(sub["rid"].nunique()),
            "n_pos_exits": int(y_shhs.sum()),
            "exit_prevalence": float(y_shhs.mean()),
            "n_boot": int(args.n_boot),
        }
    }

    # =========================================================================
    # 9B. SHHS-1 Component & Matched-History Ablation + 2,000-Draw Bootstraps
    # =========================================================================
    print("\n=== [9B] SHHS-1 Component & Matched-History Ablation (5-Fold OOF) ===", flush=True)
    specs_9b = {
        "H_2hist": hist2_cols,
        "H_4hist": hist4_cols,
        "N_only": deep_cols,
        "Phys_only_no_hist": phys_only_no_hist,
        "M0_2hist": m0_2hist,
        "M0_full": m0,
        "M1_full": m1,
        "M1b_full": m1b,
        "M2_full": m2,
        "M2h_2hist": m2h_2hist,
        "M2h_ext": m2h_ext,
        "M2h_full": m2h,
        "M4_2hist": m4_2hist,
        "M4_4hist": m4_4hist,
        "M4_4hist_diffs": m4_4hist_diffs,
        "M5_full": m5,
        "M6_full": m6,
    }
    oof_lr, oof_xgb = {}, {}
    for name, cols in specs_9b.items():
        oof_lr[name] = eval_cv_classifier(sub, cols, "exit_2min", outer_folds, "logreg", args.n_jobs)
        oof_xgb[name] = eval_cv_classifier(sub, cols, "exit_2min", outer_folds, "xgb", args.n_jobs)
        print(
            f"  [9B OOF] {name:20s}: LR={roc_auc_score(y_shhs, oof_lr[name]):.4f} | "
            f"XGB={roc_auc_score(y_shhs, oof_xgb[name]):.4f} "
            f"(AUPRC={average_precision_score(y_shhs, oof_xgb[name]):.4f}, "
            f"Brier={brier_score_loss(y_shhs, oof_xgb[name]):.4f})",
            flush=True,
        )

    shhs_pairs = [
        ("M2h_full", "M4_2hist"),
        ("M2h_full", "M4_4hist"),
        ("M2h_full", "M4_4hist_diffs"),
        ("M2h_2hist", "M4_2hist"),
        ("Phys_only_no_hist", "N_only"),
        ("M6_full", "M2h_full"),
        ("M6_full", "M4_2hist"),
        ("M6_full", "M4_4hist"),
        ("M1_full", "M0_full"),
        ("M1b_full", "M1_full"),
        ("M2_full", "M1b_full"),
        ("M2h_full", "M2_full"),
        ("M5_full", "M4_2hist"),
        ("M4_4hist", "M4_2hist"),
        ("M4_4hist_diffs", "M4_4hist"),
        ("M0_full", "H_4hist"),
        ("M4_2hist", "H_2hist"),
        ("M4_4hist", "H_4hist"),
    ]
    print(f"[9B] Running {args.n_boot}-draw subject-clustered bootstrap on SHHS-1 (XGB & LR)...", flush=True)
    t_b = time.time()
    boot_9b_xgb = run_parallel_cluster_bootstrap(y_shhs, oof_xgb, rids_shhs, shhs_pairs, args.n_boot, 20261209, args.n_jobs)
    boot_9b_lr = run_parallel_cluster_bootstrap(y_shhs, oof_lr, rids_shhs, shhs_pairs, args.n_boot, 20261210, args.n_jobs)
    print(f"[9B] SHHS-1 bootstraps finished in {time.time() - t_b:.1f}s", flush=True)

    for key in ("M2h_full_vs_M4_2hist", "M2h_full_vs_M4_4hist", "M2h_full_vs_M4_4hist_diffs", "M2h_2hist_vs_M4_2hist", "Phys_only_no_hist_vs_N_only", "M6_full_vs_M2h_full"):
        px = boot_9b_xgb["paired"][key]
        pl = boot_9b_lr["paired"][key]
        print(
            f"  [9B Boot] {key:28s} | XGB dAUC={px['delta_auroc']:+.4f} {px['delta_auroc_ci95']} p={px['p_auroc']:.4g} | "
            f"LR dAUC={pl['delta_auroc']:+.4f} {pl['delta_auroc_ci95']} p={pl['p_auroc']:.4g}",
            flush=True,
        )

    out["exp9b_shhs1_ablation_boot2000"] = {"xgb": boot_9b_xgb, "logreg": boot_9b_lr}

    # Also recompute signed vs unsigned L2 norm at B=2000
    print(f"[9B] Running {args.n_boot}-draw bootstrap for Signed vs Unsigned L2 norm...", flush=True)
    out["exp9b_signed_vs_unsigned_boot2000"] = run_signed_vs_unsigned_boot2000(df, n_boot=args.n_boot)
    su = out["exp9b_signed_vs_unsigned_boot2000"]
    print(f"  [9B Signed vs L2] dAUC={su['delta_auroc']:+.4f} {su['delta_auroc_ci95']} p={su['p_boot_2000']:.4g}", flush=True)

    # =========================================================================
    # 9A. Strictly Nested Within-Outer-Fold Cross-Fitting Sensitivity Check
    # =========================================================================
    print("\n=== [9A] Strictly Nested Within-Outer-Fold Cross-Fitting Sensitivity Check ===", flush=True)
    nested_specs = {
        "M0_full": m0,
        "M1_full": m1,
        "M1b_full": m1b,
        "M2_full": m2,
        "M2h_full": m2h,
        "M4_2hist": m4_2hist,
        "M4_4hist": m4_4hist,
        "M5_full": m5,
        "M6_full": m6,
    }
    nest_lr, nest_xgb = {}, {}
    for name, cols in nested_specs.items():
        nest_lr[name] = eval_strictly_nested_classifier(sub, cols, "exit_2min", outer_folds, inner_folds, "logreg", args.n_jobs)
        nest_xgb[name] = eval_strictly_nested_classifier(sub, cols, "exit_2min", outer_folds, inner_folds, "xgb", args.n_jobs)
        print(
            f"  [9A Nested] {name:12s}: LR={roc_auc_score(y_shhs, nest_lr[name]):.4f} (vs pooled {roc_auc_score(y_shhs, oof_lr[name]):.4f}) | "
            f"XGB={roc_auc_score(y_shhs, nest_xgb[name]):.4f} (vs pooled {roc_auc_score(y_shhs, oof_xgb[name]):.4f})",
            flush=True,
        )

    nested_pairs = [
        ("M2h_full", "M4_2hist"),
        ("M2h_full", "M4_4hist"),
        ("M6_full", "M2h_full"),
        ("M5_full", "M4_2hist"),
        ("M1_full", "M0_full"),
    ]
    boot_9a_xgb = run_parallel_cluster_bootstrap(y_shhs, nest_xgb, rids_shhs, nested_pairs, args.n_boot, 20261211, args.n_jobs)
    boot_9a_lr = run_parallel_cluster_bootstrap(y_shhs, nest_lr, rids_shhs, nested_pairs, args.n_boot, 20261212, args.n_jobs)

    # Strictly nested output regression R^2
    print("[9A] Strictly nested output regression R^2 across 5 neural targets...", flush=True)
    reg_blocks = [
        ("SlowWave_Depth_Only", m0),
        ("Plus_AE_AO", m1),
        ("Plus_Full_LinearSpectrum", m1b),
        ("Plus_RawComplexity", m2),
        ("Plus_CausalSlopes_2p5min", m2h),
    ]
    nested_reg = {}
    for tgt in ("causal_n3_n2_logodds", "causal_p_n3", "causal_entropy", "bidir_p_n3", "bidir_entropy"):
        if tgt not in sub.columns or sub[tgt].notna().mean() < 0.8:
            continue
        nested_reg[tgt] = {}
        for bname, bcols in reg_blocks:
            r_res = eval_strictly_nested_regressor(sub, bcols, tgt, outer_folds, inner_folds, args.n_jobs)
            nested_reg[tgt][bname] = r_res
        print(
            f"  [9A Nested R2 {tgt:20s}] SW={nested_reg[tgt]['SlowWave_Depth_Only']['nested_oof_r2']:.4f} -> "
            f"+AE={nested_reg[tgt]['Plus_AE_AO']['nested_oof_r2']:.4f} -> "
            f"+Lin={nested_reg[tgt]['Plus_Full_LinearSpectrum']['nested_oof_r2']:.4f} -> "
            f"+Slopes={nested_reg[tgt]['Plus_CausalSlopes_2p5min']['nested_oof_r2']:.4f}",
            flush=True,
        )

    out["exp9a_strictly_nested_cv"] = {
        "classification_xgb_boot2000": boot_9a_xgb,
        "classification_lr_boot2000": boot_9a_lr,
        "output_regression_r2": nested_reg,
    }

    # =========================================================================
    # 9C. External Frozen Transfer Across All 7 Subsets + Participant-Clustered CIs
    # =========================================================================
    print("\n=== [9C] Frozen External Transfer (7 Subsets, Participant-Clustered B=2000) ===", flush=True)
    # Note: match frozen M1b definition (without spectral_ratio_depth) AND add M2h_ext / M2h_full / M4_4hist / M6_ext!
    m1b_frozen = m1 + ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel"]
    m5c_frozen = m1 + deep_cols

    frozen_lr_specs = {
        "M0": m0,
        "M1": m1,
        "M1b": m1b_frozen,
        "M2h_ext": m2h_ext,
        "M2h_full": m2h,
        "M4": m4_2hist,
        "M4_4hist": m4_4hist,
        "M5c": m5c_frozen,
        "M6_ext": m6_ext,
    }
    frozen_xgb_specs = {
        "M0_xgb": m0,
        "M1_xgb": m1,
        "M1b_xgb": m1b_frozen,
        "M2h_ext_xgb": m2h_ext,
        "M2h_full_xgb": m2h,
        "M4_xgb": m4_2hist,
        "M4_4hist_xgb": m4_4hist,
        "M6_ext_xgb": m6_ext,
    }

    fitted_lr = {}
    for name, cols in frozen_lr_specs.items():
        tr = sub.dropna(subset=cols)
        Xtr = tr[cols].to_numpy(dtype=np.float64)
        ytr = tr["exit_2min"].to_numpy(dtype=np.int64)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Xtr), ytr)
        fitted_lr[name] = (cols, sc, clf)

    fitted_xgb = {}
    for name, cols in frozen_xgb_specs.items():
        tr = sub.dropna(subset=cols)
        Xtr = tr[cols].to_numpy(dtype=np.float64)
        ytr = tr["exit_2min"].to_numpy(dtype=np.int64)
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
        ).fit(Xtr, ytr)
        fitted_xgb[name] = (cols, clf)

    ext_subsets = [
        ("dodh_all_n3", args.features / "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", False),
        ("dodh_unanimous_5of5_n3", args.features / "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", True),
        ("dodo_all_n3", args.features / "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", False),
        ("dodo_unanimous_5of5_n3", args.features / "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", True),
        ("sleep_edf_sc", args.features / "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "rid", "subject_id", False),
        ("sleep_edf_st", args.features / "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "rid", "subject_id", False),
        ("anphy", args.features / "anphy_epoch_features_64hz.csv.gz", "anphy", "subject_id", "subject_id", False),
    ]

    ext_pairs = [
        ("M1", "M0"),
        ("M1b", "M0"),
        ("M2h_ext", "M0"),
        ("M1", "M4"),
        ("M1b", "M4"),
        ("M2h_ext", "M4"),
        ("M2h_ext", "M4_4hist"),
        ("M2h_full", "M4"),
        ("M5c", "M4"),
        ("M6_ext", "M2h_ext"),
        ("M1_xgb", "M0_xgb"),
        ("M1b_xgb", "M0_xgb"),
        ("M2h_ext_xgb", "M0_xgb"),
        ("M2h_ext_xgb", "M4_xgb"),
        ("M2h_ext_xgb", "M4_4hist_xgb"),
        ("M2h_full_xgb", "M4_xgb"),
        ("M6_ext_xgb", "M2h_ext_xgb"),
    ]

    ext_out = {}
    for label, fp, z_pref, night_col, subj_col, only_unan in ext_subsets:
        edf = pd.read_csv(fp)
        zp = args.stagers / f"{z_pref}_zeroshot_causal.csv.gz"
        if zp.exists():
            z = pd.read_csv(zp).drop(columns=["stage_true"], errors="ignore")
            if night_col != "rid" and "rid" in z.columns:
                z = z.rename(columns={"rid": night_col})
            edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy()
        en3 = add_causal_backward_diffs(en3, night_col, phys_diff_cols)

        # Evaluate on common complete-case rows across all models applicable to this cohort
        base_req = sorted(set(m6_ext))
        en3_clean = en3.dropna(subset=[c for c in base_req if c in en3.columns]).copy().reset_index(drop=True)
        y_e = en3_clean["exit_2min"].to_numpy(dtype=np.int64)
        cl_e = en3_clean[subj_col].to_numpy()

        preds_e = {}
        for name, (cols, sc, clf) in fitted_lr.items():
            if all(c in en3_clean.columns for c in cols) and en3_clean[cols].notna().all().all():
                preds_e[name] = clf.predict_proba(sc.transform(en3_clean[cols].to_numpy(dtype=np.float64)))[:, 1]
        for name, (cols, clf) in fitted_xgb.items():
            if all(c in en3_clean.columns for c in cols) and en3_clean[cols].notna().all().all():
                preds_e[name] = clf.predict_proba(en3_clean[cols].to_numpy(dtype=np.float64))[:, 1]

        boot_e = run_parallel_cluster_bootstrap(y_e, preds_e, cl_e, ext_pairs, args.n_boot, 20261215, args.n_jobs)
        ext_out[label] = {
            "n_participants": int(en3_clean[subj_col].nunique()),
            "n_nights": int(en3_clean[night_col].nunique()),
            "n_epochs": int(len(en3_clean)),
            "n_pos_exits": int(y_e.sum()),
            "exit_prevalence": float(y_e.mean()),
            "boot2000": boot_e,
        }
        m1_m0 = boot_e["paired"]["M1_vs_M0"]
        m1_m4 = boot_e["paired"]["M1_vs_M4"]
        m2h_m4 = boot_e["paired"]["M2h_ext_vs_M4"]
        m2hx = boot_e["models"]["M2h_ext_xgb"]
        print(
            f"  [9C {label:22s}] subj={ext_out[label]['n_participants']:2d}, nights={ext_out[label]['n_nights']:3d}, "
            f"n={len(en3_clean):5d}, pos={int(y_e.sum()):4d} ({y_e.mean():.3f}) | "
            f"M1-M0={m1_m0['delta_auroc']:+.4f} (p={m1_m0['p_auroc']:.4g}) | "
            f"M1-M4={m1_m4['delta_auroc']:+.4f} (p={m1_m4['p_auroc']:.4g}) | "
            f"M2h_LR={boot_e['models']['M2h_ext']['auroc']:.4f} | "
            f"M2h_XGB={m2hx['auroc']:.4f} (M2h_LR-M4={m2h_m4['delta_auroc']:+.4f}, p={m2h_m4['p_auroc']:.4g})",
            flush=True,
        )

    out["exp9c_external_transfer_boot2000"] = ext_out

    out_p = args.out / "nested_cv_and_bootstrap_validation.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[Validation] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
