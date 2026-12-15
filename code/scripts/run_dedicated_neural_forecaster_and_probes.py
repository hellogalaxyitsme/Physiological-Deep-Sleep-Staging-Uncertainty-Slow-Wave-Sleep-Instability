#!/usr/bin/env python3
"""Dedicated End-to-End Neural Transition Forecaster and
Frozen 128-d CNN-CausalGRU Hidden Representation Probe.

- Hidden-state probe: Extracts frozen 128-d final GRU hidden states h_t (and 128-d CNN encoder
      embeddings e_t) from Stage-1 causal_fold{k}_seed0.pt strictly on unseen
      outer fold k, then runs 5-fold inner subject-level linear and XGBoost probes
      (embedding-only and embedding + 4 matched sleep-history covariates) inside
      each fixed outer fold without concatenating misaligned hidden coordinates.
- Dedicated binary forecaster: Trains dedicated binary 2-minute N3-exit CNN-CausalGRU models from scratch
      on SHHS-1 (same 5 subject folds, 2 seeds/fold, same 4-ch 21-epoch causal
      encoder+GRU, nested 5% inner validation early stopping & scalar temperature
      scaling) in two variants:
        (1) Dedicated_PSG_only: raw 21-epoch 4-channel PSG only (zero history)
        (2) Dedicated_PSG_plus_4hist: raw 21-epoch 4-channel PSG + 4 matched history covs
      Evaluates 5-fold OOF on SHHS-1 (517,543 clean N3 epochs, including within-night
      AUROC across 4,232 nights) AND frozen 10-model ensemble zero-shot transfer
      across all 7 external subsets from 5 independent cohorts, with 2,000-draw
      participant-clustered bootstraps and Holm-Bonferroni multiplicity adjustment.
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
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import (
    add_causal_backward_diffs,
    eval_cv_classifier,
    eval_strictly_nested_classifier,
    run_parallel_cluster_bootstrap,
)
from run_block_order_and_external_calibration import calibration_intercept_slope, holm_adjust
from train_stagers_shhs1 import CH, L, SPE, SleepStagerNet


class BinaryExitCausalNet(nn.Module):
    """Exact same 4-ch CNN + 2-layer unidirectional GRU encoder as CNN-CausalGRU,
    with a binary 2-minute N3-exit head (optional 4 matched history covariates).
    """

    def __init__(self, n_ch: int = len(CH), d: int = 128, n_hist: int = 0):
        super().__init__()
        self.d = d
        self.n_hist = n_hist

        def block(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o), nn.GELU())

        self.enc = nn.Sequential(
            block(n_ch, 32, 7, 2),
            block(32, 32, 7, 1),
            nn.MaxPool1d(2),
            block(32, 64, 7, 1),
            nn.MaxPool1d(2),
            block(64, 64, 7, 1),
            nn.MaxPool1d(2),
            block(64, 128, 5, 1),
            nn.MaxPool1d(2),
            block(128, d, 5, 1),
            nn.AdaptiveAvgPool1d(1),
        )
        self.drop = nn.Dropout(0.2)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=False, dropout=0.2)
        if n_hist > 0:
            self.head = nn.Sequential(
                nn.Linear(d + n_hist, 64),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
            )
        else:
            self.head = nn.Linear(d, 1)

    def encode_and_gather(
        self,
        x_unique: torch.Tensor,
        win_local_idx: torch.Tensor,
        hist_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode each unique epoch ONCE, gather exact L=21 causal windows, run GRU.
        x_unique: (N_u, C, T) where index 0 is the zero-padding epoch!
        win_local_idx: (N_targets, L) integer indices into x_unique.
        """
        # Keep padding embedding strictly zero for left-padded positions (index 0)
        e_real = self.enc(x_unique[1:]).squeeze(-1)  # (N_u - 1, d)
        e_pad = torch.zeros((1, e_real.shape[1]), device=e_real.device, dtype=e_real.dtype)
        e_all = torch.cat([e_pad, e_real], dim=0)  # (N_u, d)
        seq = e_all[win_local_idx]  # (N_targets, L, d)
        h, _ = self.gru(self.drop(seq))
        h_last = self.drop(h[:, -1, :])  # (N_targets, d)
        if self.n_hist > 0:
            assert hist_feats is not None
            h_last = torch.cat([h_last, hist_feats.to(h_last.dtype)], dim=-1)
        return self.head(h_last).squeeze(-1)


def fit_binary_temperature(logits_np: np.ndarray, y_np: np.ndarray) -> float:
    z = torch.from_numpy(logits_np.astype(np.float32))
    y = torch.from_numpy(y_np.astype(np.float32))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), 0.25, 10.0))


def build_night_index_pack(
    X_mem: np.ndarray,
    rid_to_span: dict[str, tuple[int, int, int]],
    df: pd.DataFrame,
    night_col: str,
    hist_cols: list[str],
) -> list[dict]:
    """Pre-index each night's unique needed epochs and L=21 local gather matrix."""
    packs = []
    ar_l = np.arange(-(L - 1), 1, dtype=np.int64)  # [-20 .. 0]
    for rid, g in df.groupby(night_col, sort=False):
        if rid not in rid_to_span:
            continue
        off, ln, s0 = rid_to_span[rid]
        ep_rel = g["epoch_idx"].to_numpy(dtype=np.int64) - s0
        ok = (ep_rel >= 0) & (ep_rel < ln)
        if not ok.any():
            continue
        row_idx = g.index.to_numpy(dtype=np.int64)[ok]
        ep_ok = ep_rel[ok]
        win_rel = ep_ok[:, None] + ar_l[None, :]  # (N_t, L), values < 0 mean zero-pad
        pos_mask = win_rel >= 0
        uniq_pos = np.unique(win_rel[pos_mask])  # sorted non-negative epoch offsets inside night
        # Map each unique offset to 1..len(uniq_pos); 0 reserved for zero-pad
        local_idx = np.zeros_like(win_rel, dtype=np.int64)
        local_idx[pos_mask] = np.searchsorted(uniq_pos, win_rel[pos_mask]) + 1
        packs.append({
            "rid": rid,
            "row_idx": row_idx,
            "global_ep": off + uniq_pos,  # indices into X_mem
            "local_idx": local_idx,       # (N_t, L)
            "y": g["exit_2min"].to_numpy(dtype=np.float32)[ok],
            "hist": g[hist_cols].to_numpy(dtype=np.float32)[ok],
            "fold": int(g["fold"].iloc[0]) if "fold" in g.columns else -1,
        })
    return packs


def collate_night_batch(
    X_mem: np.ndarray,
    batch_packs: list[dict],
    hist_scaler: StandardScaler | None,
    device: torch.device,
    jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate multiple nights into one unique-epoch tensor + shifted gather indices."""
    xs = [np.zeros((1, len(CH), SPE), dtype=np.float32)]
    idx_list, y_list, h_list = [], [], []
    offset = 1
    for pk in batch_packs:
        x_u = np.array(X_mem[pk["global_ep"]], dtype=np.float32, copy=True)
        if jitter and rng is not None:
            scale = rng.uniform(0.8, 1.25, size=(1, len(CH), 1)).astype(np.float32)
            x_u *= scale
        xs.append(x_u)
        li = pk["local_idx"].copy()
        li[li > 0] += (offset - 1)
        idx_list.append(li)
        y_list.append(pk["y"])
        h_list.append(pk["hist"])
        offset += len(x_u)

    x_cat = torch.from_numpy(np.concatenate(xs, axis=0)).to(device, non_blocking=True)
    li_cat = torch.from_numpy(np.concatenate(idx_list, axis=0)).to(device, non_blocking=True)
    y_cat = torch.from_numpy(np.concatenate(y_list, axis=0)).to(device, non_blocking=True)
    h_np = np.concatenate(h_list, axis=0)
    if hist_scaler is not None:
        h_np = hist_scaler.transform(h_np).astype(np.float32)
    h_cat = torch.from_numpy(h_np).to(device, non_blocking=True)
    return x_cat, li_cat, y_cat, h_cat


def predict_packs(
    model: BinaryExitCausalNet,
    X_mem: np.ndarray,
    packs: list[dict],
    hist_scaler: StandardScaler | None,
    device: torch.device,
    n_rows_total: int,
    temp: float = 1.0,
    batch_nights: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, probs) aligned to df row indices."""
    model.eval()
    logits_out = np.full(n_rows_total, np.nan, dtype=np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(packs), batch_nights):
            bp = packs[i : i + batch_nights]
            x_u, li, _, h = collate_night_batch(X_mem, bp, hist_scaler, device, jitter=False)
            z = model.encode_and_gather(x_u, li, h if model.n_hist > 0 else None).float().cpu().numpy()
            pos = 0
            for pk in bp:
                n_t = len(pk["row_idx"])
                logits_out[pk["row_idx"]] = z[pos : pos + n_t]
                pos += n_t
    probs_out = 1.0 / (1.0 + np.exp(-np.clip(logits_out / temp, -30.0, 30.0)))
    return logits_out, probs_out


def extract_frozen_embeddings_for_fold(
    ckpt_path: Path,
    X_mem: np.ndarray,
    packs_fold: list[dict],
    device: torch.device,
    n_rows_total: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract frozen 128-d GRU hidden states h_t and 128-d CNN encoder embeddings e_t
    for unseen nights in outer fold k using Stage-1 causal_fold{k}_seed0.pt.
    """
    model = SleepStagerNet(n_ch=len(CH), d=128, bidirectional=False).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    row_list, h_list, e_list = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(packs_fold), 16):
            bp = packs_fold[i : i + 16]
            x_u, li, _, _ = collate_night_batch(X_mem, bp, None, device, jitter=False)
            e_real = model.enc(x_u[1:]).squeeze(-1)
            e_pad = torch.zeros((1, e_real.shape[1]), device=device, dtype=e_real.dtype)
            e_all = torch.cat([e_pad, e_real], dim=0)
            seq = e_all[li]  # (N_t, L, 128)
            h_seq, _ = model.gru(seq)
            h_last = h_seq[:, -1, :].float().cpu().numpy()
            e_last = seq[:, -1, :].float().cpu().numpy()
            pos = 0
            for pk in bp:
                n_t = len(pk["row_idx"])
                row_list.append(pk["row_idx"])
                h_list.append(h_last[pos : pos + n_t])
                e_list.append(e_last[pos : pos + n_t])
                pos += n_t
    return np.concatenate(row_list), np.concatenate(h_list, axis=0), np.concatenate(e_list, axis=0)


def within_night_auroc_stats(y: np.ndarray, p: np.ndarray, rids: np.ndarray) -> dict:
    df_idx = pd.DataFrame({"rid": rids, "y": y})
    vals = []
    for _, idx in df_idx.groupby("rid", sort=False).groups.items():
        g = np.asarray(idx, dtype=np.int64)
        n_pos = int(y[g].sum())
        if n_pos >= 3 and (len(g) - n_pos) >= 3:
            vals.append(roc_auc_score(y[g], p[g]))
    vals = np.asarray(vals, dtype=np.float64)
    return {
        "n_nights": int(len(vals)),
        "mean_within_subj_auroc": float(np.mean(vals)),
        "median_within_subj_auroc": float(np.median(vals)),
        "iqr": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
        "frac_gt_05": float(np.mean(vals > 0.5)),
    }


def load_external_npz_mem(npz_dir: Path) -> tuple[np.ndarray, dict[str, tuple[int, int, int]]]:
    """Load and robust-scale external 4-ch 64 Hz NPZs matching run_zero_shot_stagers.py."""
    files = sorted(npz_dir.glob("*.npz"))
    xs_list = []
    spans = {}
    pos = 0
    for f in files:
        z = np.load(f)
        x = np.nan_to_num(z["x"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        med = np.median(x, axis=(0, 2), keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=(0, 2), keepdims=True)
        iqr = q75 - q25
        x = np.clip((x - med) / np.where(iqr > 1e-6, iqr, 1.0), -20.0, 20.0).astype(np.float16)
        xs_list.append(x)
        spans[f.stem] = (pos, len(x), 0)
        pos += len(x)
    return np.concatenate(xs_list, axis=0), spans


def train_one_binary_forecaster(
    X_mem: np.ndarray,
    tr_packs: list[dict],
    val_packs: list[dict],
    n_hist: int,
    seed: int,
    device: torch.device,
    n_passes: int = 6,
    batch_nights: int = 12,
) -> tuple[BinaryExitCausalNet, StandardScaler | None, float, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    hist_scaler = None
    if n_hist > 0:
        h_all = np.concatenate([pk["hist"] for pk in tr_packs], axis=0)
        hist_scaler = StandardScaler().fit(h_all)

    model = BinaryExitCausalNet(n_ch=len(CH), d=128, n_hist=n_hist).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    steps_per_pass = max(1, (len(tr_packs) + batch_nights - 1) // batch_nights)
    total_steps = steps_per_pass * n_passes
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=total_steps, pct_start=0.1)

    best_auc = -1.0
    best_state = None
    best_val_z = None
    best_val_y = None

    for ep in range(n_passes):
        model.train()
        perm = rng.permutation(len(tr_packs))
        for i in range(0, len(perm), batch_nights):
            bp = [tr_packs[j] for j in perm[i : i + batch_nights]]
            x_u, li, y_b, h_b = collate_night_batch(X_mem, bp, hist_scaler, device, jitter=True, rng=rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode_and_gather(x_u, li, h_b if n_hist > 0 else None)
                loss = F.binary_cross_entropy_with_logits(z, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        # Inner validation AUROC
        model.eval()
        vz_list, vy_list = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(val_packs), 16):
                bp = val_packs[i : i + 16]
                x_u, li, y_b, h_b = collate_night_batch(X_mem, bp, hist_scaler, device, jitter=False)
                z = model.encode_and_gather(x_u, li, h_b if n_hist > 0 else None).float().cpu().numpy()
                vz_list.append(z)
                vy_list.append(y_b.cpu().numpy())
        vz = np.concatenate(vz_list)
        vy = np.concatenate(vy_list)
        v_auc = float(roc_auc_score(vy, vz))
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_z = vz
            best_val_y = vy

    assert best_state is not None
    model.load_state_dict(best_state)
    temp = fit_binary_temperature(best_val_z, best_val_y)
    return model, hist_scaler, temp, {"n_params": int(n_params), "best_inner_val_auroc": best_auc, "temp": temp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--passes", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NeuralComparators] Device={device}, seeds={args.seeds}, passes={args.passes}", flush=True)

    # Load SHHS-1 clean N3 table matching the primary clean N3 cohort identically
    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist2_cols = ["tso_min", "elapsed_bout_min"]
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
    phys_no_hist = sw_cols + ae_cols + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m4_2hist = hist2_cols + deep_cols
    m4_4hist = hist4_cols + deep_cols
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m6_full = m2h + deep_cols
    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m2h_ext + deep_cols + deep_hist_diffs))

    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    # Deterministic 5-fold inner subject split per outer fold (matching the within-outer-fold split)
    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)

    # Open SHHS-1 memmap
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}
    print(f"[NeuralComparators] Built {len(shhs_packs):,} SHHS-1 night packs covering {len(sub):,} clean N3 epochs.", flush=True)

    # Baseline OOF predictions on identical rows for paired tests
    oof_base = {
        "H_4hist_xgb": eval_cv_classifier(sub, hist4_cols, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "N_only_xgb": eval_cv_classifier(sub, deep_cols, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "Phys_no_hist_xgb": eval_cv_classifier(sub, phys_no_hist, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M0_xgb": eval_cv_classifier(sub, m0, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M1_xgb": eval_cv_classifier(sub, m1, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M2h_xgb": eval_cv_classifier(sub, m2h, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M4_4hist_xgb": eval_cv_classifier(sub, m4_4hist, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M4_4hist_diffs_xgb": eval_cv_classifier(sub, m4_4hist_diffs, "exit_2min", outer_folds, "xgb", args.n_jobs),
        "M6_xgb": eval_cv_classifier(sub, m6_full, "exit_2min", outer_folds, "xgb", args.n_jobs),
    }

    # =========================================================================
    # Frozen 128-d CNN-CausalGRU Hidden Representation Probe
    # =========================================================================
    print("\n=== [HiddenProbe] Frozen 128-d CNN-CausalGRU Hidden Representation Probe ===", flush=True)
    t_e2 = time.time()
    e2_preds = {
        "Probe_GRU_Emb_LR": np.full(len(sub), np.nan, dtype=np.float64),
        "Probe_GRU_Emb_XGB": np.full(len(sub), np.nan, dtype=np.float64),
        "Probe_GRU_Emb_4Hist_LR": np.full(len(sub), np.nan, dtype=np.float64),
        "Probe_GRU_Emb_4Hist_XGB": np.full(len(sub), np.nan, dtype=np.float64),
        "Probe_Enc_Emb_4Hist_LR": np.full(len(sub), np.nan, dtype=np.float64),
    }
    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)

    for k in range(5):
        ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
        rows_k, H_k, E_k = extract_frozen_embeddings_for_fold(ckpt, X_shhs, packs_by_fold[k], device, len(sub))
        y_k = y_shhs[rows_k]
        in_k = inner_folds[rows_k]
        hist_k = H4_all[rows_k]
        H_plus = np.concatenate([H_k, hist_k], axis=1)
        E_plus = np.concatenate([E_k, hist_k], axis=1)

        for m in range(5):
            tr, te = in_k != m, in_k == m
            te_rows = rows_k[te]
            # 1. GRU Emb LR
            sc = StandardScaler().fit(H_k[tr])
            e2_preds["Probe_GRU_Emb_LR"][te_rows] = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(H_k[tr]), y_k[tr]).predict_proba(sc.transform(H_k[te]))[:, 1]
            # 2. GRU Emb + 4Hist LR
            sc2 = StandardScaler().fit(H_plus[tr])
            e2_preds["Probe_GRU_Emb_4Hist_LR"][te_rows] = LogisticRegression(C=0.5, max_iter=500).fit(sc2.transform(H_plus[tr]), y_k[tr]).predict_proba(sc2.transform(H_plus[te]))[:, 1]
            # 3. Enc Emb + 4Hist LR
            sc3 = StandardScaler().fit(E_plus[tr])
            e2_preds["Probe_Enc_Emb_4Hist_LR"][te_rows] = LogisticRegression(C=0.5, max_iter=500).fit(sc3.transform(E_plus[tr]), y_k[tr]).predict_proba(sc3.transform(E_plus[te]))[:, 1]
            # 4. GRU Emb XGB
            clf_x1 = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=2026 + k * 10 + m, eval_metric="logloss", tree_method="hist")
            clf_x1.fit(H_k[tr], y_k[tr])
            e2_preds["Probe_GRU_Emb_XGB"][te_rows] = clf_x1.predict_proba(H_k[te])[:, 1]
            # 5. GRU Emb + 4Hist XGB
            clf_x2 = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=3026 + k * 10 + m, eval_metric="logloss", tree_method="hist")
            clf_x2.fit(H_plus[tr], y_k[tr])
            e2_preds["Probe_GRU_Emb_4Hist_XGB"][te_rows] = clf_x2.predict_proba(H_plus[te])[:, 1]
        print(f"  [HiddenProbe] Fold {k} done ({len(rows_k):,} rows, {time.time() - t_e2:.1f}s)", flush=True)

    # Strictly nested baselines for exact same 25-fit comparison against hidden-state probes
    e2_preds["Nested_N_only_xgb"] = eval_strictly_nested_classifier(sub, deep_cols, "exit_2min", outer_folds, inner_folds, "xgb", args.n_jobs)
    e2_preds["Nested_M4_4hist_xgb"] = eval_strictly_nested_classifier(sub, m4_4hist, "exit_2min", outer_folds, inner_folds, "xgb", args.n_jobs)
    e2_preds["Nested_M2h_xgb"] = eval_strictly_nested_classifier(sub, m2h, "exit_2min", outer_folds, inner_folds, "xgb", args.n_jobs)
    e2_preds["Nested_Phys_no_hist_xgb"] = eval_strictly_nested_classifier(sub, phys_no_hist, "exit_2min", outer_folds, inner_folds, "xgb", args.n_jobs)

    for nm, pv in e2_preds.items():
        print(f"  [HiddenProbe OOF] {nm:24s}: AUROC={roc_auc_score(y_shhs, pv):.4f} AUPRC={average_precision_score(y_shhs, pv):.4f} Brier={brier_score_loss(y_shhs, pv):.4f}", flush=True)

    e2_pairs = [
        ("Probe_GRU_Emb_XGB", "Nested_N_only_xgb"),
        ("Probe_GRU_Emb_LR", "Nested_N_only_xgb"),
        ("Nested_Phys_no_hist_xgb", "Probe_GRU_Emb_XGB"),
        ("Probe_GRU_Emb_4Hist_XGB", "Nested_M4_4hist_xgb"),
        ("Nested_M2h_xgb", "Probe_GRU_Emb_4Hist_XGB"),
        ("Nested_M2h_xgb", "Probe_GRU_Emb_4Hist_LR"),
    ]
    boot_e2 = run_parallel_cluster_bootstrap(y_shhs, e2_preds, rids_shhs, e2_pairs, args.n_boot, 20261230, args.n_jobs)
    e2_cal = {nm: calibration_intercept_slope(y_shhs, pv) for nm, pv in e2_preds.items()}
    e2_wn = {nm: within_night_auroc_stats(y_shhs, e2_preds[nm], rids_shhs) for nm in ("Probe_GRU_Emb_XGB", "Probe_GRU_Emb_4Hist_XGB", "Nested_M2h_xgb")}

    # =========================================================================
    # Dedicated End-to-End Binary 2-Minute N3-Exit CNN-CausalGRU (SHHS-1 + 5 External Cohorts)
    # =========================================================================
    print("\n=== [DedForecaster] Dedicated End-to-End Binary N3-Exit CNN-CausalGRU ===", flush=True)
    t_e1 = time.time()
    e1_shhs_preds = {}
    e1_train_meta = {}
    e1_models_store: dict[str, list[tuple[BinaryExitCausalNet, StandardScaler | None, float]]] = {}

    for variant, n_hist in [("Dedicated_PSG_only", 0), ("Dedicated_PSG_plus_4hist", 4)]:
        oof_prob_sum = np.zeros(len(sub), dtype=np.float64)
        oof_cnt = np.zeros(len(sub), dtype=np.float64)
        meta_list = []
        models_v = []

        for k in range(5):
            te_packs = packs_by_fold[k]
            tr_all = [pk for f in range(5) if f != k for pk in packs_by_fold[f]]
            # Strictly nested 5% inner validation split of training nights
            rng_sp = np.random.default_rng(1000 + k)
            perm_n = rng_sp.permutation(len(tr_all))
            n_val = max(50, int(round(0.05 * len(tr_all))))
            val_packs = [tr_all[i] for i in perm_n[:n_val]]
            tr_packs = [tr_all[i] for i in perm_n[n_val:]]

            for s in args.seeds:
                tm0 = time.time()
                mdl, hsc, temp, info = train_one_binary_forecaster(
                    X_shhs, tr_packs, val_packs, n_hist=n_hist,
                    seed=202600 + k * 100 + s * 17 + n_hist,
                    device=device, n_passes=args.passes, batch_nights=12,
                )
                _, p_te = predict_packs(mdl, X_shhs, te_packs, hsc, device, len(sub), temp=temp)
                ok_te = np.isfinite(p_te)
                oof_prob_sum[ok_te] += p_te[ok_te]
                oof_cnt[ok_te] += 1.0
                # Move model to CPU for external transfer ensemble
                mdl_cpu = mdl.cpu()
                models_v.append((mdl_cpu, hsc, temp))
                info.update({"fold": k, "seed": s, "sec": round(time.time() - tm0, 1)})
                meta_list.append(info)
                print(
                    f"  [DedForecaster {variant}] fold={k} seed={s} val_auc={info['best_inner_val_auroc']:.4f} "
                    f"T={temp:.3f} test_auc={roc_auc_score(y_shhs[ok_te], p_te[ok_te]):.4f} ({info['sec']}s)",
                    flush=True,
                )
                torch.cuda.empty_cache()

        assert np.all(oof_cnt == len(args.seeds))
        oof_p = oof_prob_sum / oof_cnt
        e1_shhs_preds[variant] = oof_p
        e1_train_meta[variant] = meta_list
        e1_models_store[variant] = models_v
        print(
            f"  [DedForecaster {variant} FULL OOF] AUROC={roc_auc_score(y_shhs, oof_p):.4f} "
            f"AUPRC={average_precision_score(y_shhs, oof_p):.4f} "
            f"Brier={brier_score_loss(y_shhs, oof_p):.4f}",
            flush=True,
        )

    # SHHS-1 Dedicated forecaster vs all comparators (2,000-draw subject-clustered bootstrap + within-night AUROC)
    e1_all_shhs = {**oof_base, **e1_shhs_preds}
    e1_shhs_pairs = [
        ("Dedicated_PSG_only", "N_only_xgb"),
        ("Dedicated_PSG_only", "Phys_no_hist_xgb"),
        ("Phys_no_hist_xgb", "Dedicated_PSG_only"),
        ("Dedicated_PSG_plus_4hist", "H_4hist_xgb"),
        ("Dedicated_PSG_plus_4hist", "M4_4hist_xgb"),
        ("Dedicated_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        ("M2h_xgb", "Dedicated_PSG_plus_4hist"),
        ("Dedicated_PSG_plus_4hist", "M2h_xgb"),
        ("M6_xgb", "Dedicated_PSG_plus_4hist"),
    ]
    boot_e1_shhs = run_parallel_cluster_bootstrap(y_shhs, e1_all_shhs, rids_shhs, e1_shhs_pairs, args.n_boot, 20261240, args.n_jobs)
    cal_e1_shhs = {nm: calibration_intercept_slope(y_shhs, pv) for nm, pv in e1_all_shhs.items()}
    wn_e1_shhs = {nm: within_night_auroc_stats(y_shhs, e1_all_shhs[nm], rids_shhs) for nm in ("H_4hist_xgb", "Phys_no_hist_xgb", "M2h_xgb", "M4_4hist_diffs_xgb", "Dedicated_PSG_only", "Dedicated_PSG_plus_4hist")}
    for pk in ("Dedicated_PSG_only_vs_N_only_xgb", "Phys_no_hist_xgb_vs_Dedicated_PSG_only", "Dedicated_PSG_plus_4hist_vs_M4_4hist_diffs_xgb", "M2h_xgb_vs_Dedicated_PSG_plus_4hist"):
        v = boot_e1_shhs["paired"][pk]
        print(f"  [DedForecaster SHHS Boot] {pk:40s}: dAUC={v['delta_auroc']:+.4f} {v['delta_auroc_ci95']} p={v['p_auroc']:.4g}", flush=True)

    # =========================================================================
    # Frozen External Zero-Shot Transfer of Dedicated forecaster (10-model ensembles) vs M2h_ext & M4_4hist_diffs
    # =========================================================================
    print("\n=== [DedForecaster External] Frozen 10-Model Ensemble Transfer Across 7 External Subsets ===", flush=True)
    # Fit frozen SHHS-1 XGBoost comparators on identical sub
    f_m2h_xgb = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist").fit(sub[m2h_ext].to_numpy(dtype=np.float64), y_shhs)
    f_m4d_xgb = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist").fit(sub[m4_4hist_diffs].to_numpy(dtype=np.float64), y_shhs)
    f_m0_xgb = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=2026, eval_metric="logloss", tree_method="hist").fit(sub[m0].to_numpy(dtype=np.float64), y_shhs)

    ext_cohorts = [
        ("dodh", "npz_dodh", "dodh_features_64hz.csv.gz", "rid", "rid", [("dodh_all_n3", False), ("dodh_unanimous_5of5_n3", True)]),
        ("dodo", "npz_dodo", "dodo_features_64hz.csv.gz", "rid", "rid", [("dodo_all_n3", False), ("dodo_unanimous_5of5_n3", True)]),
        ("sleep_edf_sc", "npz_sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "rid", "subject_id", [("sleep_edf_sc", False)]),
        ("sleep_edf_st", "npz_sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "rid", "subject_id", [("sleep_edf_st", False)]),
        ("anphy", "npz_anphy", "anphy_epoch_features_64hz.csv.gz", "subject_id", "subject_id", [("anphy", False)]),
    ]
    e1_ext_res = {}
    ext_pairs_e1 = [
        ("M2h_ext_xgb", "Dedicated_PSG_plus_4hist"),
        ("M2h_ext_xgb", "Dedicated_PSG_only"),
        ("Dedicated_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        ("Dedicated_PSG_plus_4hist", "M0_xgb"),
    ]

    for z_pref, npz_sub, fn, night_col, subj_col, sub_list in ext_cohorts:
        X_ext, spans_ext = load_external_npz_mem(args.features / npz_sub)
        edf = pd.read_csv(args.features / fn)
        z = pd.read_csv(args.stagers / f"{z_pref}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")

        for label, only_unan in sub_list:
            en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
            en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
            if only_unan and "n_agree_n3" in en3.columns:
                en3 = en3[en3["n_agree_n3"] == 5].copy()
            en3 = add_causal_backward_diffs(en3, night_col, phys_diff_cols + tuple(deep_cols))
            en3_cc = en3.dropna(subset=[c for c in req_ext if c in en3.columns]).copy().reset_index(drop=True)
            packs_e = build_night_index_pack(X_ext, spans_ext, en3_cc, night_col, hist4_cols)

            preds_e = {
                "M0_xgb": f_m0_xgb.predict_proba(en3_cc[m0].to_numpy(dtype=np.float64))[:, 1],
                "M2h_ext_xgb": f_m2h_xgb.predict_proba(en3_cc[m2h_ext].to_numpy(dtype=np.float64))[:, 1],
                "M4_4hist_diffs_xgb": f_m4d_xgb.predict_proba(en3_cc[m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1],
            }
            for variant in ("Dedicated_PSG_only", "Dedicated_PSG_plus_4hist"):
                psum = np.zeros(len(en3_cc), dtype=np.float64)
                for mdl_cpu, hsc, temp in e1_models_store[variant]:
                    mdl_gpu = mdl_cpu.to(device)
                    _, p_m = predict_packs(mdl_gpu, X_ext, packs_e, hsc, device, len(en3_cc), temp=temp)
                    mdl_cpu = mdl_gpu.cpu()
                    psum += p_m
                preds_e[variant] = psum / len(e1_models_store[variant])

            y_e = en3_cc["exit_2min"].to_numpy(dtype=np.int64)
            cl_e = en3_cc[subj_col].to_numpy()
            boot_e = run_parallel_cluster_bootstrap(y_e, preds_e, cl_e, ext_pairs_e1, args.n_boot, 20261250, args.n_jobs)
            cal_e = {nm: calibration_intercept_slope(y_e, pv) for nm, pv in preds_e.items()}
            e1_ext_res[label] = {
                "n_participants": int(en3_cc[subj_col].nunique()),
                "n_nights": int(en3_cc[night_col].nunique()),
                "n_epochs": int(len(en3_cc)),
                "n_pos_exits": int(y_e.sum()),
                "exit_prevalence": float(y_e.mean()),
                "boot2000": boot_e,
                "calibration": cal_e,
            }
            p_m2h = boot_e["paired"]["M2h_ext_xgb_vs_Dedicated_PSG_plus_4hist"]
            print(
                f"  [DedForecaster Ext {label:22s}] E1_PSG={boot_e['models']['Dedicated_PSG_only']['auroc']:.4f} | "
                f"E1_PSG+4h={boot_e['models']['Dedicated_PSG_plus_4hist']['auroc']:.4f} (Brier={boot_e['models']['Dedicated_PSG_plus_4hist']['brier']:.4f}) | "
                f"M2h_XGB={boot_e['models']['M2h_ext_xgb']['auroc']:.4f} | "
                f"M2h-Ded={p_m2h['delta_auroc']:+.4f} (p={p_m2h['p_auroc']:.4g})",
                flush=True,
            )

    # Holm adjustment across primary 5 external cohorts for Dedicated forecaster comparisons
    prim5 = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec2 = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    e1_holm = {}
    for pk in ("M2h_ext_xgb_vs_Dedicated_PSG_plus_4hist", "Dedicated_PSG_plus_4hist_vs_M4_4hist_diffs_xgb"):
        raw5 = [e1_ext_res[c]["boot2000"]["paired"][pk]["p_auroc"] for c in prim5]
        adj5 = holm_adjust(raw5)
        raw2 = [e1_ext_res[c]["boot2000"]["paired"][pk]["p_auroc"] for c in sec2]
        adj2 = holm_adjust(raw2)
        e1_holm[pk] = {
            "primary5": {c: {"raw_p": r, "holm_p": a, "delta_auroc": e1_ext_res[c]["boot2000"]["paired"][pk]["delta_auroc"]} for c, r, a in zip(prim5, raw5, adj5)},
            "secondary2": {c: {"raw_p": r, "holm_p": a, "delta_auroc": e1_ext_res[c]["boot2000"]["paired"][pk]["delta_auroc"]} for c, r, a in zip(sec2, raw2, adj2)},
        }

    out = {
        "e2_frozen_embedding_probe": {
            "boot2000": boot_e2,
            "calibration": e2_cal,
            "within_night": e2_wn,
        },
        "e1_dedicated_neural_forecaster": {
            "train_meta": e1_train_meta,
            "shhs1_boot2000": boot_e1_shhs,
            "shhs1_calibration": cal_e1_shhs,
            "shhs1_within_night": wn_e1_shhs,
            "external_transfer_boot2000": e1_ext_res,
            "external_holm_multiplicity": e1_holm,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = args.out / "dedicated_neural_forecaster_and_probes.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[NeuralComparators] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
