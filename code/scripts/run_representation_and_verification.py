#!/usr/bin/env python3
"""Unified Same-Checkpoint Representation-Bottleneck and Sensitivity Verification Suite.

Computes in one unified, single-seed (seed=20261216, B=2,000) run:
1. Same-checkpoint representation-bottleneck comparison on SHHS-1 (517,543 clean N3 epochs):
   Using the exact same frozen Stage-1 checkpoint causal_fold{k}_seed0.pt on unseen outer
   fold k and strictly identical within-outer-fold 5-fold subject CV splits, compares:
     - 4 scalar summary outputs (p_n3, entropy, n3_n2_logodds, max_prob)
     - 3-seed ensemble 4 scalar outputs (and + 2-min lags)
     - Full 5-class temperature-scaled softmax probability vector p_t
     - Full 5-class pre-softmax logit vector z_t
     - Full 5-class pre-softmax logits + 2-min backward lags (20 features)
     - Full 5-class softmax probabilities + 2-min backward lags (20 features)
     - Frozen 128-d current-epoch CNN encoder embedding e_t
     - Frozen 128-d final GRU hidden state h_t
   All evaluated with identical L2-LogisticRegression and XGBoost probes, BOTH without
   history (0h) and with 4 matched sleep-history covariates (+4h).
2. Stage-boundary-independent physiological comparator:
   - Phys_single_epoch (19 strictly current-epoch features, ZERO history & ZERO stage-reset lags)
   - Phys_no_exp_hist (34 features: physiology + stage-reset backward lags, no explicit history)
3. Established N3 (>= 5 min elapsed bout duration) full evaluation on SHHS-1:
   M0, M1, M2h, M4_4hist_diffs, M6 (XGBoost), plus same-checkpoint 5-class logits + 4h
   and 128-d GRU hidden-state probe + 4h.
4. Illustrative retrospective operating-point analysis on SHHS-1 (strictly OOF thresholds
   fit on training folds only): sensitivity, specificity, PPV, NPV, alert rate, and
   consolidated false alerts per hour of reference-scored N3 (2-min refractory rule).
5. SHHS-1 21.2% QC exclusion breakdown (657,569 -> 517,543) & retained vs. excluded comparison.
6. IAAFT convergence check (20 vs. 100 iterations on 500 stratified SHHS-1 N3 epochs):
   spectral amplitude error, marginal quantile RMSE/max, metric stability, coupling ratio.
7. Sleep-EDF SC/ST & ANPHY demographics + Sleep-EDF age/sex covariate sensitivity.
8. Unified single-seed (seed=20261216, B=2,000) SHHS-1 + 7 external subset metrics
   (including re-aligned DOD-H 5/5 unanimous), Cox calibration intercept & slope,
   prevalence-only Brier reference, Holm-Bonferroni p-values, and 10-bin reliability curves.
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
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_features_64hz as ef
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import (
    add_causal_backward_diffs,
    eval_cv_classifier,
)
from run_block_order_and_external_calibration import calibration_intercept_slope, compute_cohort_flow, eval_oof_xgb_regressor, holm_adjust
from run_dedicated_neural_forecaster_and_probes import build_night_index_pack, collate_night_batch
from train_stagers_shhs1 import CH, SPE, SleepStagerNet


# =============================================================================
# Unified single-seed subject-clustered bootstrap (textbook add-one p-value)
# =============================================================================
_BOOT_CTX: dict = {}


def _exact_weighted_metrics_presorted(
    w: np.ndarray,
    order: np.ndarray,
    y_ord: np.ndarray,
    thresh_idx: np.ndarray,
    sq_err: np.ndarray,
) -> tuple[float, float, float]:
    w_ord = w[order]
    tps = np.cumsum(w_ord * y_ord)[thresh_idx]
    fps = np.cumsum(w_ord * (1.0 - y_ord))[thresh_idx]
    tot_pos = tps[-1]
    tot_neg = fps[-1]
    tpr = tps / tot_pos
    fpr = fps / tot_neg
    fpr_full = np.empty(len(fpr) + 1, dtype=np.float64)
    tpr_full = np.empty(len(tpr) + 1, dtype=np.float64)
    fpr_full[0] = 0.0
    tpr_full[0] = 0.0
    fpr_full[1:] = fpr
    tpr_full[1:] = tpr
    auroc = float(np.trapz(tpr_full, fpr_full))
    prec = tps / np.maximum(tps + fps, 1e-12)
    rec_prev = np.empty(len(tpr), dtype=np.float64)
    rec_prev[0] = 0.0
    rec_prev[1:] = tpr[:-1]
    auprc = float(np.sum((tpr - rec_prev) * prec))
    brier = float(np.dot(w, sq_err) / np.sum(w))
    return auroc, auprc, brier


def _boot_worker(args):
    n_draws, seed = args
    y = _BOOT_CTX["y"]
    inv = _BOOT_CTX["inv"]
    n_s = _BOOT_CTX["n_s"]
    presorted = _BOOT_CTX["presorted"]
    pairs = _BOOT_CTX["pairs"]
    names = list(presorted.keys())

    rng = np.random.default_rng(seed)
    aucs = {nm: np.empty(n_draws, dtype=np.float64) for nm in names}
    auprcs = {nm: np.empty(n_draws, dtype=np.float64) for nm in names}
    briers = {nm: np.empty(n_draws, dtype=np.float64) for nm in names}
    d_auc = {pk: np.empty(n_draws, dtype=np.float64) for pk in pairs}
    d_brier = {pk: np.empty(n_draws, dtype=np.float64) for pk in pairs}

    done = 0
    while done < n_draws:
        w_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s))
        w = w_s[inv].astype(np.float64)
        pos_w = float(w[y == 1].sum())
        neg_w = float(w[y == 0].sum())
        if pos_w <= 0.0 or neg_w <= 0.0:
            continue
        cur_auc, cur_br = {}, {}
        for nm in names:
            order, y_ord, thresh_idx, sq_err = presorted[nm]
            a, ap, br = _exact_weighted_metrics_presorted(w, order, y_ord, thresh_idx, sq_err)
            aucs[nm][done] = a
            auprcs[nm][done] = ap
            briers[nm][done] = br
            cur_auc[nm] = a
            cur_br[nm] = br
        for pk, (m_a, m_b) in pairs.items():
            d_auc[pk][done] = cur_auc[m_a] - cur_auc[m_b]
            d_brier[pk][done] = cur_br[m_a] - cur_br[m_b]
        done += 1
    return aucs, auprcs, briers, d_auc, d_brier


def run_unified_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: dict[str, tuple[str, str]],
    n_boot: int = 2000,
    seed: int = 20261216,
    n_workers: int = 16,
) -> dict:
    """Participant-clustered bootstrap with textbook add-one two-sided p-value:
    p = min(1.0, (2 * min(count(d <= 0), count(d >= 0)) + 1) / (B + 1)).
    """
    uniq, inv = np.unique(groups, return_inverse=True)
    n_s = len(uniq)
    presorted = {}
    for nm, p in preds.items():
        p = np.asarray(p, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"Non-finite predictions in model {nm}")
        order = np.argsort(-p, kind="mergesort")
        p_ord = p[order]
        y_ord = y[order].astype(np.float64)
        distinct = np.nonzero(np.diff(p_ord))[0]
        thresh_idx = np.r_[distinct, len(p_ord) - 1]
        sq_err = (y - p) ** 2
        presorted[nm] = (order, y_ord, thresh_idx, sq_err)
    _BOOT_CTX.clear()
    _BOOT_CTX.update({"y": y, "inv": inv, "n_s": n_s, "presorted": presorted, "pairs": pairs})

    n_w = min(n_workers, max(1, n_boot // 100))
    base = n_boot // n_w
    rem = n_boot % n_w
    chunks = [(base + (1 if i < rem else 0), seed + i * 10007) for i in range(n_w)]

    if n_w == 1:
        outs = [_boot_worker(chunks[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            outs = list(ex.map(_boot_worker, chunks))

    names = list(preds.keys())
    aucs = {nm: np.concatenate([o[0][nm] for o in outs]) for nm in names}
    auprcs = {nm: np.concatenate([o[1][nm] for o in outs]) for nm in names}
    briers = {nm: np.concatenate([o[2][nm] for o in outs]) for nm in names}
    d_auc = {pk: np.concatenate([o[3][pk] for o in outs]) for pk in pairs}
    d_brier = {pk: np.concatenate([o[4][pk] for o in outs]) for pk in pairs}

    res = {"n_boot": int(n_boot), "seed": int(seed), "n_clusters": int(n_s), "models": {}, "pairs": {}}
    for nm in names:
        p = preds[nm]
        cal = calibration_intercept_slope(y, p)
        res["models"][nm] = {
            "auroc": float(roc_auc_score(y, p)),
            "auroc_ci95": [float(np.percentile(aucs[nm], 2.5)), float(np.percentile(aucs[nm], 97.5))],
            "auprc": float(average_precision_score(y, p)),
            "auprc_ci95": [float(np.percentile(auprcs[nm], 2.5)), float(np.percentile(auprcs[nm], 97.5))],
            "brier": float(brier_score_loss(y, p)),
            "brier_ci95": [float(np.percentile(briers[nm], 2.5)), float(np.percentile(briers[nm], 97.5))],
            **cal,
        }
    for pk, (m_a, m_b) in pairs.items():
        da = d_auc[pk]
        db = d_brier[pk]
        k_lo_a = int(np.sum(da <= 0.0))
        k_hi_a = int(np.sum(da >= 0.0))
        p_a = float(min(1.0, (2 * min(k_lo_a, k_hi_a) + 1) / (n_boot + 1)))
        k_lo_b = int(np.sum(db <= 0.0))
        k_hi_b = int(np.sum(db >= 0.0))
        p_b = float(min(1.0, (2 * min(k_lo_b, k_hi_b) + 1) / (n_boot + 1)))
        res["pairs"][pk] = {
            "a": m_a,
            "b": m_b,
            "delta_auroc": float(res["models"][m_a]["auroc"] - res["models"][m_b]["auroc"]),
            "delta_auroc_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
            "p_auroc": p_a,
            "delta_brier": float(res["models"][m_a]["brier"] - res["models"][m_b]["brier"]),
            "delta_brier_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
            "p_brier": p_b,
        }
    return res


def reliability_curve_10bin(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-width [0, 1] 10-bin reliability diagram data."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        bins.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "n": cnt,
            "mean_pred": float(p[m].mean()) if cnt > 0 else None,
            "obs_rate": float(y[m].mean()) if cnt > 0 else None,
        })
    return bins


def extract_same_ckpt_representations(
    ckpt_path: Path,
    temp_path: Path,
    X_mem: np.ndarray,
    packs_fold: list[dict],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract simultaneously from the EXACT same frozen checkpoint causal_fold{k}_seed0.pt:
      - rows_k: global row indices in sub
      - H_k: (N, 128) final GRU hidden state
      - E_k: (N, 128) current-epoch CNN encoder embedding
      - Z_k: (N, 5) raw pre-softmax logits
      - P_k: (N, 5) temperature-scaled softmax probabilities
    """
    temp = 1.0
    if temp_path.exists():
        meta = json.loads(temp_path.read_text())
        temp = float(meta.get("temp", meta.get("temperature", 1.0)))

    model = SleepStagerNet(n_ch=len(CH), d=128, bidirectional=False).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    row_list, h_list, e_list, z_list, p_list = [], [], [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(packs_fold), 16):
            bp = packs_fold[i : i + 16]
            x_u, li, _, _ = collate_night_batch(X_mem, bp, None, device, jitter=False)
            e_real = model.enc(x_u[1:]).squeeze(-1)
            e_pad = torch.zeros((1, e_real.shape[1]), device=device, dtype=e_real.dtype)
            e_all = torch.cat([e_pad, e_real], dim=0)
            seq = e_all[li]
            h_seq, _ = model.gru(seq)
            h_t = h_seq[:, -1, :]
            z_t = model.head(h_t).float()
            p_t = torch.softmax(z_t / temp, dim=-1)

            h_np = h_t.float().cpu().numpy()
            e_np = seq[:, -1, :].float().cpu().numpy()
            z_np = z_t.cpu().numpy()
            p_np = p_t.cpu().numpy()
            pos = 0
            for pk in bp:
                n_t = len(pk["row_idx"])
                row_list.append(pk["row_idx"])
                h_list.append(h_np[pos : pos + n_t])
                e_list.append(e_np[pos : pos + n_t])
                z_list.append(z_np[pos : pos + n_t])
                p_list.append(p_np[pos : pos + n_t])
                pos += n_t
    return (
        np.concatenate(row_list),
        np.concatenate(h_list, axis=0),
        np.concatenate(e_list, axis=0),
        np.concatenate(z_list, axis=0),
        np.concatenate(p_list, axis=0),
    )


def build_array_lags(df_sub: pd.DataFrame, arr: np.ndarray, prefix: str) -> np.ndarray:
    """Compute strictly causal 1, 2, 4-epoch backward differences within consecutive N3 epochs."""
    tmp = pd.DataFrame({"rid": df_sub["rid"].to_numpy(), "epoch_idx": df_sub["epoch_idx"].to_numpy()})
    cols = []
    for j in range(arr.shape[1]):
        cn = f"{prefix}_{j}"
        tmp[cn] = arr[:, j]
        cols.append(cn)
    tmp = add_causal_backward_diffs(tmp, "rid", tuple(cols))
    out_cols = cols + [f"{c}_diff_{k}ep" for c in cols for k in (1, 2, 4)]
    return tmp[out_cols].to_numpy(dtype=np.float64)


def operating_point_oof(
    y: np.ndarray,
    p: np.ndarray,
    folds: np.ndarray,
    rids: np.ndarray,
    epoch_idx: np.ndarray,
    targets: tuple[float, ...] = (0.50, 0.70, 0.80),
) -> dict:
    """Strictly OOF operating-point evaluation (thresholds chosen ONLY on training folds).
    Includes 2-min (4-epoch) refractory alert consolidation and false alerts per hour of N3.
    """
    n_n3_hours = float(len(y) * 30.0 / 3600.0)
    results = {}
    modes = [f"sens_{int(t*100)}" for t in targets] + ["youden"]
    for mode in modes:
        alert = np.zeros(len(y), dtype=np.int8)
        thrs = []
        for k in sorted(np.unique(folds)):
            tr, te = folds != k, folds == k
            y_tr, p_tr = y[tr], p[tr]
            if mode == "youden":
                qs = np.linspace(0.05, 0.95, 181)
                best_j, best_t = -1.0, 0.5
                for thr in qs:
                    pr = p_tr >= thr
                    tp = np.sum(pr & (y_tr == 1))
                    tn = np.sum((~pr) & (y_tr == 0))
                    sens = tp / max(1, np.sum(y_tr == 1))
                    spec = tn / max(1, np.sum(y_tr == 0))
                    j = sens + spec - 1.0
                    if j > best_j:
                        best_j, best_t = j, float(thr)
                thr = best_t
            else:
                tgt = float(mode.split("_")[1]) / 100.0
                # Threshold achieving target sensitivity on positive training examples
                pos_p = p_tr[y_tr == 1]
                thr = float(np.quantile(pos_p, 1.0 - tgt))
            thrs.append(thr)
            alert[te] = (p[te] >= thr).astype(np.int8)

        tp = int(np.sum((alert == 1) & (y == 1)))
        fp = int(np.sum((alert == 1) & (y == 0)))
        tn = int(np.sum((alert == 0) & (y == 0)))
        fn = int(np.sum((alert == 0) & (y == 1)))
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        ppv = tp / max(1, tp + fp)
        npv = tn / max(1, tn + fn)

        # Consolidated alert episodes (2-min = 4-epoch refractory rule within each night)
        df_a = pd.DataFrame({"rid": rids, "ep": epoch_idx, "alert": alert, "y": y})
        df_a = df_a.sort_values(["rid", "ep"])
        n_ep_alerts = 0
        n_ep_tp = 0
        n_ep_fp = 0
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
            "mean_oof_threshold": float(np.mean(thrs)),
            "sd_oof_threshold": float(np.std(thrs)),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "ppv": float(ppv),
            "npv": float(npv),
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


def run_qc_exclusion_audit(features_dir: Path, stagers_dir: Path, req_shhs: list[str]) -> dict:
    """Exact breakdown of SHHS-1 N3 exclusions (657,569 -> 517,543) & retained vs excluded comparison."""
    shhs = load_shhs1_merged(features_dir, stagers_dir)
    n3 = shhs[shhs["stage"] == 3].copy()
    n_total = len(n3)

    # Reason flags on raw N3 rows
    amp_fail = (n3["qc_c4"] < 0.5) & (n3["qc_c3"] < 0.5)
    sp_nan = n3["sp_err"].isna()
    sp_high = (~sp_nan) & (n3["sp_err"] > 0.15)
    hor_censor = ~n3["exit_2min"].isin([0, 1])

    # Sequential attrition breakdown
    m_amp = ~amp_fail
    m_sp = m_amp & (~sp_high)
    m_sp_nonnull = m_sp & (~sp_nan)
    m_hor = m_sp & (~hor_censor)

    n3_hor = n3[m_hor].copy()
    n3_hor = add_causal_backward_diffs(
        n3_hor, "rid",
        ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc",
         "causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"),
    )
    cc_mask_hor = n3_hor[[c for c in req_shhs if c in n3_hor.columns]].notna().all(axis=1)
    retained_idx = set(n3_hor.index[cc_mask_hor])
    n3["is_retained"] = n3.index.isin(retained_idx)

    # Compare retained vs excluded on valid-horizon epochs
    comp = {}
    for col in ("exit_2min", "delta_rel", "sw_occupancy", "tso_min", "elapsed_bout_min", "ae", "sp_err"):
        r_vals = n3.loc[n3["is_retained"], col]
        e_vals = n3.loc[~n3["is_retained"], col]
        if col == "exit_2min":
            r_vals = r_vals[r_vals.isin([0, 1])]
            e_vals = e_vals[e_vals.isin([0, 1])]
        r_vals = r_vals.dropna()
        e_vals = e_vals.dropna()
        comp[col] = {
            "retained_n": int(len(r_vals)),
            "retained_mean": float(r_vals.mean()) if len(r_vals) else None,
            "retained_sd": float(r_vals.std()) if len(r_vals) else None,
            "excluded_n": int(len(e_vals)),
            "excluded_mean": float(e_vals.mean()) if len(e_vals) else None,
            "excluded_sd": float(e_vals.std()) if len(e_vals) else None,
        }

    return {
        "n_n3_total": int(n_total),
        "n_amp_qc_both_channels_fail": int(amp_fail.sum()),
        "pct_amp_qc_fail": float(100.0 * amp_fail.mean()),
        "n_specparam_mae_gt_015": int(sp_high.sum()),
        "pct_specparam_mae_gt_015": float(100.0 * sp_high.mean()),
        "n_specparam_nan": int(sp_nan.sum()),
        "pct_specparam_nan": float(100.0 * sp_nan.mean()),
        "n_specparam_nan_despite_amp_pass": int((sp_nan & (~amp_fail)).sum()),
        "n_right_censored_exit2min": int(hor_censor.sum()),
        "pct_right_censored": float(100.0 * hor_censor.mean()),
        "sequential_counts": {
            "total_n3": int(n_total),
            "after_amp_qc": int(m_amp.sum()),
            "after_specparam_mae_le_015": int(m_sp.sum()),
            "after_specparam_nonnull": int(m_sp_nonnull.sum()),
            "after_valid_2min_horizon": int(m_hor.sum()),
            "after_complete_case": int(cc_mask_hor.sum()),
        },
        "retained_vs_excluded": comp,
    }


def run_iaaft_convergence_check(cache_dir: Path, sub_shhs: pd.DataFrame) -> dict:
    """Compare IAAFT n_iter=20 vs n_iter=100 on 500 stratified clean SHHS-1 N3 epochs."""
    meta = json.loads((cache_dir / "shhs1_meta.json").read_text())
    X_mem = np.memmap(cache_dir / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}

    rng = np.random.default_rng(20261216)
    sampled = []
    for k in range(5):
        fk = sub_shhs[sub_shhs["fold"] == k]
        take = fk.sample(n=min(100, len(fk)), random_state=2026 + k)
        sampled.append(take)
    df_s = pd.concat(sampled, ignore_index=True)

    res_iter = {}
    for n_it in (20, 100):
        spec_errs, q_rmses, q_maxs = [], [], []
        obs_rows, sur_rows = [], []
        for _, row in df_s.iterrows():
            rid = row["rid"]
            if rid not in rid_to_span:
                continue
            off, ln, s0 = rid_to_span[rid]
            ep_rel = int(row["epoch_idx"]) - s0
            if ep_rel < 0 or ep_rel >= ln:
                continue
            x_raw = np.asarray(X_mem[off + ep_rel, 0, :], dtype=np.float64)
            x_bp = ef.bandpass_64hz(x_raw)
            sd = float(np.std(x_bp))
            if sd < 1e-6:
                continue
            x_sorted = np.sort(x_bp)
            amp_orig = np.abs(np.fft.rfft(x_bp))
            amp_norm = float(np.linalg.norm(amp_orig))

            # Observed features
            obs_f = ef.extract_epoch_features(x_bp, run_specparam=False, n_iaaft=0)
            obs_rows.append([obs_f["lzc"], obs_f["pe"], obs_f["se"], obs_f["ae_loglog"]])

            s_feats = []
            for _ in range(5):
                sur = ef.iaaft_surrogate(x_bp, rng, n_iter=n_it)
                amp_s = np.abs(np.fft.rfft(sur))
                spec_errs.append(float(np.linalg.norm(amp_s - amp_orig) / max(amp_norm, 1e-12)))
                q_diff = np.abs(np.sort(sur) - x_sorted) / sd
                q_rmses.append(float(np.sqrt(np.mean(q_diff ** 2))))
                q_maxs.append(float(np.max(q_diff)))
                sf = ef.extract_epoch_features(sur, run_specparam=False, n_iaaft=0)
                s_feats.append([sf["lzc"], sf["pe"], sf["se"], sf["ae_loglog"]])
            sur_rows.append(np.mean(s_feats, axis=0))

        obs_m = np.asarray(obs_rows, dtype=np.float64)
        sur_m = np.asarray(sur_rows, dtype=np.float64)
        c_obs = np.corrcoef(obs_m, rowvar=False)
        c_sur = np.corrcoef(sur_m, rowvar=False)
        iu = np.triu_indices(4, k=1)
        mean_r_obs = float(np.mean(np.abs(c_obs[iu])))
        mean_r_sur = float(np.mean(np.abs(c_sur[iu])))
        res_iter[f"n_iter_{n_it}"] = {
            "n_epochs": int(len(obs_rows)),
            "rel_spectral_l2_err_mean": float(np.mean(spec_errs)),
            "rel_spectral_l2_err_max": float(np.max(spec_errs)),
            "marginal_quantile_rmse_sd_mean": float(np.mean(q_rmses)),
            "marginal_quantile_max_sd_mean": float(np.mean(q_maxs)),
            "obs_means_lzc_pe_se_aeloglog": [float(x) for x in obs_m.mean(axis=0)],
            "sur_means_lzc_pe_se_aeloglog": [float(x) for x in sur_m.mean(axis=0)],
            "obs_mean_abs_r": mean_r_obs,
            "sur_mean_abs_r": mean_r_sur,
            "sur_to_obs_ratio_pct": float(100.0 * mean_r_sur / max(mean_r_obs, 1e-12)),
        }
    return res_iter


def run_demographics_and_sleep_edf_cov_sensitivity(
    features_dir: Path, stagers_dir: Path, m0, m2h_ext, m4_4hist_diffs, req_ext, anphy_meta_csv: Path | None = None
) -> dict:
    """Extract Sleep-EDF SC/ST & ANPHY demographics and run age/sex sensitivity in Sleep-EDF."""
    out = {}
    anp_csv = anphy_meta_csv if anphy_meta_csv is not None else (features_dir.parent / "raw" / "anphy" / "Details information for healthy subjects.csv")
    if anp_csv.exists():
        anp = pd.read_csv(anp_csv)
        # Filter to the 28 analyzed subjects
        anp_feat = pd.read_csv(features_dir / "anphy_epoch_features_64hz.csv.gz", usecols=["subject_id"]).drop_duplicates()
        anp_m = anp[anp["Subjects ID"].isin(anp_feat["subject_id"])]
        out["anphy_demographics"] = {
            "n_total_csv": int(len(anp)),
            "n_analyzed": int(len(anp_m)),
            "age_mean": float(anp_m["Age"].mean()),
            "age_sd": float(anp_m["Age"].std(ddof=1)),
            "age_min": float(anp_m["Age"].min()),
            "age_max": float(anp_m["Age"].max()),
            "sex_counts": {str(k): int(v) for k, v in anp_m["Sex"].value_counts().items()},
        }

    for name in ("sleep_edf_sc", "sleep_edf_st"):
        df = pd.read_csv(features_dir / f"{name}_features_64hz.csv.gz")
        z = pd.read_csv(stagers_dir / f"{name}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        df = df.merge(z, on=["rid", "epoch_idx"], how="left")
        en3 = df[(df["stage"] == 3) & (df["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        en3 = add_causal_backward_diffs(
            en3, "rid",
            ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc",
             "causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"),
        )
        en3 = en3.dropna(subset=req_ext + ["age", "sex"]).copy().reset_index(drop=True)
        subj_df = en3[["subject_id", "age", "sex"]].drop_duplicates("subject_id")
        all_subj = df[["subject_id", "age", "sex"]].drop_duplicates("subject_id")

        # 5-fold subject CV with and without age+sex
        gkf = GroupKFold(n_splits=5)
        y = en3["exit_2min"].to_numpy(dtype=np.int64)
        g = en3["subject_id"].to_numpy()
        cv_res = {}
        for nm, cols in [
            ("M0_no_demo", m0),
            ("M0_plus_demo", m0 + ["age", "sex"]),
            ("M2h_ext_no_demo", m2h_ext),
            ("M2h_ext_plus_demo", m2h_ext + ["age", "sex"]),
            ("M4_4hist_diffs_no_demo", m4_4hist_diffs),
            ("M4_4hist_diffs_plus_demo", m4_4hist_diffs + ["age", "sex"]),
        ]:
            oof = np.full(len(en3), np.nan, dtype=np.float64)
            X = en3[cols].to_numpy(dtype=np.float64)
            for tr, te in gkf.split(X, y, g):
                clf = xgb.XGBClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                    n_jobs=16, random_state=2026, eval_metric="logloss", tree_method="hist",
                )
                clf.fit(X[tr], y[tr])
                oof[te] = clf.predict_proba(X[te])[:, 1]
            cv_res[nm] = {"auroc": float(roc_auc_score(y, oof)), "brier": float(brier_score_loss(y, oof))}

        out[name] = {
            "n_subj_extracted": int(len(all_subj)),
            "age_extracted_mean": float(all_subj["age"].mean()),
            "age_extracted_sd": float(all_subj["age"].std(ddof=1)),
            "age_extracted_range": [float(all_subj["age"].min()), float(all_subj["age"].max())],
            "sex_extracted_counts": {str(k): int(v) for k, v in all_subj["sex"].value_counts().items()},
            "n_subj_n3_complete": int(len(subj_df)),
            "age_n3_mean": float(subj_df["age"].mean()),
            "age_n3_sd": float(subj_df["age"].std(ddof=1)),
            "age_n3_range": [float(subj_df["age"].min()), float(subj_df["age"].max())],
            "sex_n3_counts": {str(k): int(v) for k, v in subj_df["sex"].value_counts().items()},
            "age_sex_cv_sensitivity": cv_res,
        }
    return out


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
    print(f"[VerificationSuite] Starting unified verification suite (device={device}, seed={args.seed}, B={args.n_boot})", flush=True)

    # Feature blocks (exact canonical definitions)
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
    m1 = m0 + ae_cols
    m0_lin_no_ae = m0 + lin_full_cols
    m1b = m1 + lin_full_cols
    m2 = m1b + cplx_full_cols
    m2h = m2 + phys_hist_diffs
    m2h_no_ae = m0 + lin_full_cols + cplx_full_cols + phys_hist_diffs_no_ae
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    m2h_ext_no_ae = m0 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs_no_ae
    phys_single_epoch = sw_cols + ae_cols + lin_full_cols + cplx_full_cols  # 19 features: ZERO history & ZERO stage-reset lags!
    phys_no_exp_hist = phys_single_epoch + phys_hist_diffs  # 34 features: no explicit history, retains stage-reset lags
    m4_2hist = hist2_cols + deep_cols
    m4_4hist = hist4_cols + deep_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m5c = m1 + deep_cols
    m6_full = m2h + deep_cols
    m6_ext = m2h_ext + deep_cols

    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m6_ext + deep_hist_diffs))

    out: dict = {"seed": args.seed, "n_boot": args.n_boot, "p_formula": "min(1.0, (2*min(k_lo,k_hi)+1)/(B+1))"}

    # 1. Exact updated 6-cohort flow (now with offset-aligned DOD-H!)
    print("\n=== [1/7] Updated 6-Cohort Eligibility Flow & SHHS-1 QC Exclusion Audit ===", flush=True)
    out["cohort_eligibility_flow"] = compute_cohort_flow(args.features, args.stagers, req_shhs, req_ext)
    out["shhs1_qc_exclusion_audit"] = run_qc_exclusion_audit(args.features, args.stagers, req_shhs)
    for k, v in out["cohort_eligibility_flow"].items():
        print(f"  [Flow] {k:23s}: subj={v['n_participants_final']:4d}, N3_final={v['n_n3_complete_case_final']:6d}, prev={v['exit_prevalence_final']:.4f}", flush=True)
    qa = out["shhs1_qc_exclusion_audit"]
    print(f"  [QC Audit] total={qa['n_n3_total']:,}, amp_fail={qa['n_amp_qc_both_channels_fail']:,} ({qa['pct_amp_qc_fail']:.2f}%), sp_mae>0.15={qa['n_specparam_mae_gt_015']:,} ({qa['pct_specparam_mae_gt_015']:.2f}%), sp_nan={qa['n_specparam_nan']:,}, right_cens={qa['n_right_censored_exit2min']:,}", flush=True)

    # Load SHHS-1 common complete-case N3 table
    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    # Deterministic 5-fold inner subject split per outer fold (exact match to exp10b)
    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)

    # 2. Same-checkpoint representation-bottleneck test (causal_fold{k}_seed0)
    print("\n=== [2/7] Same-Checkpoint Representation-Bottleneck Comparison (causal_fold{k}_seed0) ===", flush=True)
    t_rep = time.time()
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}

    rep_models = [
        "S4_ckpt_0h_LR", "S4_ckpt_0h_XGB", "S4_ckpt_4h_LR", "S4_ckpt_4h_XGB",
        "P5_ckpt_0h_LR", "P5_ckpt_0h_XGB", "P5_ckpt_4h_LR", "P5_ckpt_4h_XGB",
        "Z5_ckpt_0h_LR", "Z5_ckpt_0h_XGB", "Z5_ckpt_4h_LR", "Z5_ckpt_4h_XGB",
        "Z5_lags_0h_LR", "Z5_lags_0h_XGB", "Z5_lags_4h_LR", "Z5_lags_4h_XGB",
        "P5_lags_4h_XGB",
        "H128_ckpt_0h_LR", "H128_ckpt_0h_XGB", "H128_ckpt_4h_LR", "H128_ckpt_4h_XGB",
        "Ens_M4_4h_diffs_nested_XGB", "M2h_nested_XGB",
    ]
    rep_preds = {nm: np.full(len(sub), np.nan, dtype=np.float64) for nm in rep_models}
    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)
    M4d_all = sub[m4_4hist_diffs].to_numpy(dtype=np.float64)
    M2h_all = sub[m2h].to_numpy(dtype=np.float64)

    rep_cache = args.out / "representation_probe_preds_cache.npz"
    if rep_cache.exists():
        print(f"  [Rep] Loading cached rep_preds from {rep_cache}", flush=True)
        z_rc = np.load(rep_cache)
        rep_preds = {nm: z_rc[nm] for nm in rep_models}
    else:
        for k in range(5):
            ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
            meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
            rows_k, H_k, E_k, Z_k, P_k = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
            y_k = y_shhs[rows_k]
            in_k = inner_folds[rows_k]
            hist_k = H4_all[rows_k]

            # 4 scalar summaries from THIS exact checkpoint: p_n3, entropy, n3_n2_logodds, max_prob
            p_clip = np.clip(P_k, 1e-7, 1.0)
            ent_k = -np.sum(P_k * np.log(p_clip), axis=1, keepdims=True)
            pn3_k = P_k[:, 3:4]
            lo_k = np.log(p_clip[:, 3:4] / p_clip[:, 2:3])
            mp_k = np.max(P_k, axis=1, keepdims=True)
            S4_k = np.concatenate([pn3_k, ent_k, lo_k, mp_k], axis=1)

            # Causal 2-min backward lags for Z5 and P5 on fold k rows
            sub_k = sub.iloc[rows_k].reset_index(drop=True)
            Z5_lags_k = build_array_lags(sub_k, Z_k, "z5")
            P5_lags_k = build_array_lags(sub_k, P_k, "p5")

            feat_map_k = {
                "S4_ckpt_0h": S4_k,
                "S4_ckpt_4h": np.concatenate([S4_k, hist_k], axis=1),
                "P5_ckpt_0h": P_k,
                "P5_ckpt_4h": np.concatenate([P_k, hist_k], axis=1),
                "Z5_ckpt_0h": Z_k,
                "Z5_ckpt_4h": np.concatenate([Z_k, hist_k], axis=1),
                "Z5_lags_0h": Z5_lags_k,
                "Z5_lags_4h": np.concatenate([Z5_lags_k, hist_k], axis=1),
                "P5_lags_4h": np.concatenate([P5_lags_k, hist_k], axis=1),
                "H128_ckpt_0h": H_k,
                "H128_ckpt_4h": np.concatenate([H_k, hist_k], axis=1),
            }

            for m in range(5):
                tr, te = in_k != m, in_k == m
                te_rows = rows_k[te]
                for base_nm, X_mat in feat_map_k.items():
                    if f"{base_nm}_LR" in rep_preds:
                        sc = StandardScaler().fit(X_mat[tr])
                        clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_mat[tr]), y_k[tr])
                        rep_preds[f"{base_nm}_LR"][te_rows] = clf_lr.predict_proba(sc.transform(X_mat[te]))[:, 1]
                    cs = 0.5 if X_mat.shape[1] >= 64 else 0.8
                    clf_x = xgb.XGBClassifier(
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=cs, reg_lambda=2.0,
                        n_jobs=args.n_jobs, random_state=4026 + k * 10 + m,
                        eval_metric="logloss", tree_method="hist",
                    )
                    clf_x.fit(X_mat[tr], y_k[tr])
                    rep_preds[f"{base_nm}_XGB"][te_rows] = clf_x.predict_proba(X_mat[te])[:, 1]

                clf_m4 = xgb.XGBClassifier(
                    n_estimators=250, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                    n_jobs=args.n_jobs, random_state=5026 + k * 10 + m,
                    eval_metric="logloss", tree_method="hist",
                )
                clf_m4.fit(M4d_all[rows_k[tr]], y_k[tr])
                rep_preds["Ens_M4_4h_diffs_nested_XGB"][te_rows] = clf_m4.predict_proba(M4d_all[rows_k[te]])[:, 1]

                clf_m2 = xgb.XGBClassifier(
                    n_estimators=250, max_depth=4, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                    n_jobs=args.n_jobs, random_state=6026 + k * 10 + m,
                    eval_metric="logloss", tree_method="hist",
                )
                clf_m2.fit(M2h_all[rows_k[tr]], y_k[tr])
                rep_preds["M2h_nested_XGB"][te_rows] = clf_m2.predict_proba(M2h_all[rows_k[te]])[:, 1]
            print(f"  [Rep] Fold {k} done ({len(rows_k):,} rows, {time.time() - t_rep:.1f}s)", flush=True)
        np.savez_compressed(rep_cache, **rep_preds)

    rep_pairs = {
        "H128_0h_vs_S4_0h_LR": ("H128_ckpt_0h_LR", "S4_ckpt_0h_LR"),
        "H128_0h_vs_P5_0h_LR": ("H128_ckpt_0h_LR", "P5_ckpt_0h_LR"),
        "H128_0h_vs_Z5_0h_LR": ("H128_ckpt_0h_LR", "Z5_ckpt_0h_LR"),
        "H128_0h_vs_Z5_lags_0h_LR": ("H128_ckpt_0h_LR", "Z5_lags_0h_LR"),
        "H128_0h_vs_S4_0h_XGB": ("H128_ckpt_0h_XGB", "S4_ckpt_0h_XGB"),
        "H128_0h_vs_P5_0h_XGB": ("H128_ckpt_0h_XGB", "P5_ckpt_0h_XGB"),
        "H128_0h_vs_Z5_0h_XGB": ("H128_ckpt_0h_XGB", "Z5_ckpt_0h_XGB"),
        "H128_0h_vs_Z5_lags_0h_XGB": ("H128_ckpt_0h_XGB", "Z5_lags_0h_XGB"),
        "Z5_0h_vs_P5_0h_XGB": ("Z5_ckpt_0h_XGB", "P5_ckpt_0h_XGB"),
        "Z5_0h_vs_S4_0h_XGB": ("Z5_ckpt_0h_XGB", "S4_ckpt_0h_XGB"),
        "H128_4h_vs_S4_4h_XGB": ("H128_ckpt_4h_XGB", "S4_ckpt_4h_XGB"),
        "H128_4h_vs_P5_4h_XGB": ("H128_ckpt_4h_XGB", "P5_ckpt_4h_XGB"),
        "H128_4h_vs_Z5_4h_XGB": ("H128_ckpt_4h_XGB", "Z5_ckpt_4h_XGB"),
        "H128_4h_vs_Z5_lags_4h_XGB": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_Ens_M4_4h_diffs_XGB": ("H128_ckpt_4h_XGB", "Ens_M4_4h_diffs_nested_XGB"),
        "H128_4h_vs_M2h_nested_XGB": ("H128_ckpt_4h_XGB", "M2h_nested_XGB"),
        "Z5_lags_4h_vs_M2h_nested_XGB": ("Z5_lags_4h_XGB", "M2h_nested_XGB"),
    }
    out["same_ckpt_representation_bottleneck"] = run_unified_bootstrap(
        y_shhs, rids_shhs, rep_preds, rep_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
    )
    for nm, v in out["same_ckpt_representation_bottleneck"]["models"].items():
        print(f"  [Rep] {nm:28s}: AUROC={v['auroc']:.4f} [{v['auroc_ci95'][0]:.4f}, {v['auroc_ci95'][1]:.4f}] | Brier={v['brier']:.4f}", flush=True)

    # 3. SHHS-1 unified OOF models (including Phys_single_epoch & Phys_no_exp_hist) + Output regression + Established N3 + Operating points
    print("\n=== [3/7] SHHS-1 Unified OOF, Stage-Independent Physiology, Established N3, & Operating Points ===", flush=True)
    shhs_specs = {
        "H_4hist_xgb": (hist4_cols, "xgb"),
        "N_only_xgb": (deep_cols, "xgb"),
        "Phys_single_epoch_lr": (phys_single_epoch, "logreg"),
        "Phys_single_epoch_xgb": (phys_single_epoch, "xgb"),
        "Phys_no_exp_hist_lr": (phys_no_exp_hist, "logreg"),
        "Phys_no_exp_hist_xgb": (phys_no_exp_hist, "xgb"),
        "M0_lr": (m0, "logreg"),
        "M1_lr": (m1, "logreg"),
        "M1b_lr": (m1b, "logreg"),
        "M2h_lr": (m2h, "logreg"),
        "M4_lr": (m4_2hist, "logreg"),
        "M4_4hist_diffs_lr": (m4_4hist_diffs, "logreg"),
        "M0_xgb": (m0, "xgb"),
        "M1_xgb": (m1, "xgb"),
        "M1b_xgb": (m1b, "xgb"),
        "M2_xgb": (m2, "xgb"),
        "M2h_xgb": (m2h, "xgb"),
        "M2h_NoAE_xgb": (m2h_no_ae, "xgb"),
        "M2h_ext_xgb": (m2h_ext, "xgb"),
        "M4_2hist_xgb": (m4_2hist, "xgb"),
        "M4_4hist_xgb": (m4_4hist, "xgb"),
        "M4_4hist_diffs_xgb": (m4_4hist_diffs, "xgb"),
        "M6_xgb": (m6_full, "xgb"),
    }
    shhs_preds = {nm: eval_cv_classifier(sub, cols, "exit_2min", outer_folds, mt, args.n_jobs) for nm, (cols, mt) in shhs_specs.items()}
    shhs_pairs = {
        "Phys_single_epoch_vs_N_only_xgb": ("Phys_single_epoch_xgb", "N_only_xgb"),
        "Phys_single_epoch_vs_H_4hist_xgb": ("Phys_single_epoch_xgb", "H_4hist_xgb"),
        "Phys_no_exp_hist_vs_Phys_single_epoch_xgb": ("Phys_no_exp_hist_xgb", "Phys_single_epoch_xgb"),
        "Phys_no_exp_hist_vs_H_4hist_xgb": ("Phys_no_exp_hist_xgb", "H_4hist_xgb"),
        "M1_vs_M0_lr": ("M1_lr", "M0_lr"),
        "M2h_vs_M4_4hist_diffs_lr": ("M2h_lr", "M4_4hist_diffs_lr"),
        "M1_vs_M0_xgb": ("M1_xgb", "M0_xgb"),
        "M2h_vs_M2h_NoAE_xgb": ("M2h_xgb", "M2h_NoAE_xgb"),
        "M2h_vs_M4_4hist_diffs_xgb": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "M6_vs_M2h_xgb": ("M6_xgb", "M2h_xgb"),
    }
    out["shhs1_unified_oof"] = run_unified_bootstrap(
        y_shhs, rids_shhs, shhs_preds, shhs_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
    )
    for nm in ("Phys_single_epoch_xgb", "Phys_no_exp_hist_xgb", "H_4hist_xgb", "N_only_xgb", "M2h_xgb", "M4_4hist_diffs_xgb"):
        v = out["shhs1_unified_oof"]["models"][nm]
        print(f"  [SHHS] {nm:24s}: AUROC={v['auroc']:.4f} [{v['auroc_ci95'][0]:.4f}, {v['auroc_ci95'][1]:.4f}] | Brier={v['brier']:.4f}", flush=True)

    # Canonical output regression R2 on exact sub (so main text & Table S10 match 100%)
    out_reg = {}
    for target in ("causal_n3_n2_logodds", "causal_p_n3", "causal_entropy", "bidir_p_n3", "bidir_entropy"):
        out_reg[target] = {}
        for bnm, cols in [
            ("M0", m0), ("M1", m1), ("M0_LinNoAE", m0_lin_no_ae),
            ("M1b", m1b), ("M2", m2), ("M2h_NoAE", m2h_no_ae), ("M2h", m2h),
        ]:
            out_reg[target][bnm] = eval_oof_xgb_regressor(sub, cols, target, outer_folds, args.n_jobs)
    out["shhs1_canonical_output_regression"] = out_reg

    # Established N3 (>= 5 min elapsed bout duration) full evaluation
    est_mask = sub["elapsed_bout_min"].to_numpy() >= 5.0
    est_preds = {
        "M0_xgb": shhs_preds["M0_xgb"][est_mask],
        "M1_xgb": shhs_preds["M1_xgb"][est_mask],
        "M2h_xgb": shhs_preds["M2h_xgb"][est_mask],
        "M4_4hist_diffs_xgb": shhs_preds["M4_4hist_diffs_xgb"][est_mask],
        "M6_xgb": shhs_preds["M6_xgb"][est_mask],
        "Phys_single_epoch_xgb": shhs_preds["Phys_single_epoch_xgb"][est_mask],
        "Z5_ckpt_4h_XGB": rep_preds["Z5_ckpt_4h_XGB"][est_mask],
        "Z5_lags_4h_XGB": rep_preds["Z5_lags_4h_XGB"][est_mask],
        "H128_ckpt_4h_XGB": rep_preds["H128_ckpt_4h_XGB"][est_mask],
    }
    est_pairs = {
        "M1_vs_M0_xgb": ("M1_xgb", "M0_xgb"),
        "M2h_vs_M4_4hist_diffs_xgb": ("M2h_xgb", "M4_4hist_diffs_xgb"),
        "H128_4h_vs_Z5_lags_4h_XGB": ("H128_ckpt_4h_XGB", "Z5_lags_4h_XGB"),
        "H128_4h_vs_M2h_xgb": ("H128_ckpt_4h_XGB", "M2h_xgb"),
    }
    out["established_n3_ge_5min"] = {
        "n_epochs": int(est_mask.sum()),
        "n_subjects": int(len(np.unique(rids_shhs[est_mask]))),
        "event_prevalence": float(y_shhs[est_mask].mean()),
        **run_unified_bootstrap(y_shhs[est_mask], rids_shhs[est_mask], est_preds, est_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16),
    }
    print(f"  [Est N3 >=5m] n={est_mask.sum():,} ({len(np.unique(rids_shhs[est_mask])):,} subj, prev={y_shhs[est_mask].mean():.3f}): "
          f"M0={out['established_n3_ge_5min']['models']['M0_xgb']['auroc']:.4f}, "
          f"M2h={out['established_n3_ge_5min']['models']['M2h_xgb']['auroc']:.4f}, "
          f"M4d={out['established_n3_ge_5min']['models']['M4_4hist_diffs_xgb']['auroc']:.4f}, "
          f"H128+4h={out['established_n3_ge_5min']['models']['H128_ckpt_4h_XGB']['auroc']:.4f}", flush=True)

    # Illustrative OOF operating-point analysis
    ep_idx_shhs = sub["epoch_idx"].to_numpy(dtype=np.int64)
    out["shhs1_operating_points"] = {
        "M0_xgb": operating_point_oof(y_shhs, shhs_preds["M0_xgb"], outer_folds, rids_shhs, ep_idx_shhs),
        "M2h_xgb": operating_point_oof(y_shhs, shhs_preds["M2h_xgb"], outer_folds, rids_shhs, ep_idx_shhs),
        "M4_4hist_diffs_xgb": operating_point_oof(y_shhs, shhs_preds["M4_4hist_diffs_xgb"], outer_folds, rids_shhs, ep_idx_shhs),
        "H128_ckpt_4h_XGB": operating_point_oof(y_shhs, rep_preds["H128_ckpt_4h_XGB"], outer_folds, rids_shhs, ep_idx_shhs),
    }
    op_m2 = out["shhs1_operating_points"]["M2h_xgb"]["sens_70"]
    print(f"  [OpPt M2h @70% sens] sens={op_m2['sensitivity']:.3f}, spec={op_m2['specificity']:.3f}, PPV={op_m2['ppv']:.3f}, cons_FP/hr={op_m2['false_alerts_per_hour_n3']:.2f}", flush=True)

    # 4. IAAFT convergence check (20 vs 100 iterations)
    print("\n=== [4/7] IAAFT Convergence Check (20 vs 100 iterations) ===", flush=True)
    out["iaaft_convergence_check"] = run_iaaft_convergence_check(args.cache, sub)
    for k_it, v in out["iaaft_convergence_check"].items():
        print(f"  [IAAFT {k_it}] spec_err={v['rel_spectral_l2_err_mean']:.2e}, q_rmse={v['marginal_quantile_rmse_sd_mean']:.4f} SD, ratio={v['sur_to_obs_ratio_pct']:.2f}%", flush=True)

    # 5. Sleep-EDF SC/ST & ANPHY demographics + age/sex sensitivity
    print("\n=== [5/7] Demographics & Sleep-EDF Age/Sex Sensitivity ===", flush=True)
    out["demographics_and_age_sex_sensitivity"] = run_demographics_and_sleep_edf_cov_sensitivity(
        args.features, args.stagers, m0, m2h_ext, m4_4hist_diffs, req_ext
    )

    # 6. Unified single-seed frozen external transfer across all 7 subsets (including re-aligned DOD-H 5/5!) + reliability curves
    print("\n=== [6/7] Unified Single-Seed Frozen External Transfer + Calibration Intercepts + Reliability Curves ===", flush=True)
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
    fitted = {}
    for nm, (cols, mt) in ext_model_defs.items():
        X_tr = sub[cols].to_numpy(dtype=np.float64)
        if mt == "lr":
            sc = StandardScaler().fit(X_tr)
            clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_shhs)
            fitted[nm] = (cols, mt, sc, clf)
        else:
            clf = xgb.XGBClassifier(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist",
            )
            clf.fit(X_tr, y_shhs)
            fitted[nm] = (cols, mt, None, clf)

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
    }
    ext_specs = [
        ("dodh_all_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", False),
        ("dodh_unanimous_5of5_n3", "dodh_features_64hz.csv.gz", "dodh", "rid", "rid", True),
        ("dodo_all_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", False),
        ("dodo_unanimous_5of5_n3", "dodo_features_64hz.csv.gz", "dodo", "rid", "rid", True),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "rid", "subject_id", False),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "rid", "subject_id", False),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "subject_id", "subject_id", False),
    ]
    ext_out = {}
    rel_curves = {
        "shhs1_oof": {
            "M2h_xgb": reliability_curve_10bin(y_shhs, shhs_preds["M2h_xgb"]),
            "M4_4hist_diffs_xgb": reliability_curve_10bin(y_shhs, shhs_preds["M4_4hist_diffs_xgb"]),
        }
    }
    for label, fn, z_pref, night_col, subj_col, only_unan in ext_specs:
        edf = pd.read_csv(args.features / fn)
        z = pd.read_csv(args.stagers / f"{z_pref}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        en3 = add_causal_backward_diffs(en3, night_col, phys_diff_cols + tuple(deep_cols))
        en3 = en3.dropna(subset=req_ext).copy().reset_index(drop=True)
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy().reset_index(drop=True)
        ye = en3["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3[subj_col].to_numpy()
        preds_e = {}
        for nm, (cols, mt, sc, clf) in fitted.items():
            Xe = en3[cols].to_numpy(dtype=np.float64)
            preds_e[nm] = clf.predict_proba(sc.transform(Xe) if sc is not None else Xe)[:, 1]
        b_res = run_unified_bootstrap(ye, ge, preds_e, ext_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        ext_out[label] = {
            "n_rows": int(len(en3)),
            "n_subjects": int(en3[subj_col].nunique()),
            "n_nights": int(en3[night_col].nunique()),
            "event_prevalence": float(ye.mean()),
            **b_res,
        }
        rel_curves[label] = {
            "M2h_ext_xgb": reliability_curve_10bin(ye, preds_e["M2h_ext_xgb"]),
            "M4_4hist_diffs_xgb": reliability_curve_10bin(ye, preds_e["M4_4hist_diffs_xgb"]),
            "M0_xgb": reliability_curve_10bin(ye, preds_e["M0_xgb"]),
        }
        print(f"  [Ext {label:23s}] n={len(en3):5d} ({en3[subj_col].nunique():2d} subj, prev={ye.mean():.3f}) | "
              f"M1-M0_LR p={b_res['pairs']['M1_vs_M0_lr']['p_auroc']:.4f} | "
              f"M2h_XGB={b_res['models']['M2h_ext_xgb']['auroc']:.4f} (int={b_res['models']['M2h_ext_xgb']['cal_intercept']:+.2f}, slp={b_res['models']['M2h_ext_xgb']['cal_slope']:.2f}) | "
              f"M4d_XGB={b_res['models']['M4_4hist_diffs_xgb']['auroc']:.4f}", flush=True)

    # Apply Holm-Bonferroni multiplicity control within Primary (5 all-N3) and Secondary (2 unanimous 5/5) families
    prim = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    holm_summary = {"primary_5_all_n3": {}, "secondary_2_unanimous_5of5": {}}
    for pk in ext_pairs:
        p_prim = [ext_out[c]["pairs"][pk]["p_auroc"] for c in prim]
        h_prim = holm_adjust(p_prim)
        holm_summary["primary_5_all_n3"][pk] = {c: {"p_raw": p_prim[i], "p_holm": h_prim[i]} for i, c in enumerate(prim)}
        for i, c in enumerate(prim):
            ext_out[c]["pairs"][pk]["p_auroc_holm_primary5"] = h_prim[i]

        p_sec = [ext_out[c]["pairs"][pk]["p_auroc"] for c in sec]
        h_sec = holm_adjust(p_sec)
        holm_summary["secondary_2_unanimous_5of5"][pk] = {c: {"p_raw": p_sec[i], "p_holm": h_sec[i]} for i, c in enumerate(sec)}
        for i, c in enumerate(sec):
            ext_out[c]["pairs"][pk]["p_auroc_holm_secondary2"] = h_sec[i]

    out["unified_external_transfer"] = ext_out
    out["holm_multiplicity_summary"] = holm_summary
    out["reliability_curves_10bin"] = rel_curves

    # 7. Save JSON
    out_p = args.out / "representation_and_verification_suite.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[VerificationSuite] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
