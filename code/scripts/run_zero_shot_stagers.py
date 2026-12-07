#!/usr/bin/env python3
"""Run zero-shot SHHS-1 trained Bidirectional (CNN-BiGRU) and Strictly Causal
(CNN-CausalGRU) 15-model ensembles on external cohorts (DOD-H, Sleep-EDF SC,
Sleep-EDF ST, ANPHY-Sleep), and also aggregate out-of-fold SHHS-1 predictions
across seeds to compute calibrated probabilities, Shannon entropy H(p),
epistemic JSD across ensemble members, and N3-vs-N2 log-odds margin.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_stagers_shhs1 import L, SPE, SleepStagerNet, predict_nights


def shannon_entropy(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), 1e-7, 1.0)
    return -np.sum(p_clip * np.log(p_clip), axis=-1)


def compute_uncertainty_metrics(probs_list: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Given M ensemble probability arrays of shape (n_ep, 5):
    Returns mean probs, Shannon entropy H(mean_p), epistemic JSD = H(mean_p) - mean(H(p_m)),
    p_n3, p_n2, n3_n2_logodds, and predicted class.
    """
    stack = np.stack([p.astype(np.float64) for p in probs_list], axis=0)  # (M, n_ep, 5)
    p_mean = np.mean(stack, axis=0)  # (n_ep, 5)
    h_total = shannon_entropy(p_mean)
    h_members = np.mean(shannon_entropy(stack), axis=0)
    jsd = np.maximum(h_total - h_members, 0.0)
    p_n3 = p_mean[:, 3]
    p_n2 = p_mean[:, 2]
    margin = np.log(np.clip(p_n3, 1e-6, 1.0)) - np.log(np.clip(p_n2, 1e-6, 1.0))
    return {
        "p_w": p_mean[:, 0].astype(np.float32),
        "p_n1": p_mean[:, 1].astype(np.float32),
        "p_n2": p_n2.astype(np.float32),
        "p_n3": p_n3.astype(np.float32),
        "p_rem": p_mean[:, 4].astype(np.float32),
        "pred_stage": np.argmax(p_mean, axis=-1).astype(np.int8),
        "entropy": h_total.astype(np.float32),
        "epistemic_jsd": jsd.astype(np.float32),
        "n3_n2_logodds": margin.astype(np.float32),
    }


def aggregate_shhs1_oof(models_dir: Path, cache_dir: Path, out_dir: Path) -> None:
    """Aggregate 5-fold x 3-seed OOF predictions on SHHS-1 for both bidir and causal modes."""
    meta = json.loads((cache_dir / "shhs1_meta.json").read_text())
    rids = meta["rids"]
    starts = {r: s for r, s in zip(meta["rids"], meta["starts"])}
    lens = {r: ln for r, ln in zip(meta["rids"], meta["lens"])}
    offs = {r: o for r, o in zip(meta["rids"], meta["offs"])}
    Y_all = np.memmap(cache_dir / "shhs1_Y.i8", dtype=np.int8, mode="r", shape=(meta["total_epochs"],))

    for mode in ("bidir", "causal"):
        mdir = models_dir / mode
        out_path = out_dir / f"shhs1_oof_{mode}_summary.npz"
        if out_path.exists():
            print(f"[shhs1-oof-{mode}] already exists, skipping.", flush=True)
            continue
        t0 = time.time()
        # Load per-fold predictions across available seeds
        per_rid_probs: dict[str, list[np.ndarray]] = {}
        for k in range(5):
            seed_files = sorted(mdir.glob(f"{mode}_fold{k}_seed*_shhs1.npz"))
            if not seed_files:
                print(f"[shhs1-oof-{mode}] WARN: no files for fold {k}", flush=True)
                continue
            loaded = [np.load(sf) for sf in seed_files]
            fold_rids = list(loaded[0].files)
            for rid in fold_rids:
                per_rid_probs[rid] = [ld[rid] for ld in loaded if rid in ld.files]

        print(f"[shhs1-oof-{mode}] Aggregating {len(per_rid_probs)} nights...", flush=True)
        # Save compact per-night arrays: rid -> [p_w, p_n1, p_n2, p_n3, p_rem, entropy, epistemic_jsd, n3_n2_logodds]
        # And also compute overall accuracy / N3 F1 / ECE!
        all_yt, all_p, all_h = [], [], []
        packed = {}
        for rid, plist in per_rid_probs.items():
            m = compute_uncertainty_metrics(plist)
            # Stack (n_ep, 8) float16
            arr = np.stack([
                m["p_w"], m["p_n1"], m["p_n2"], m["p_n3"], m["p_rem"],
                m["entropy"], m["epistemic_jsd"], m["n3_n2_logodds"],
            ], axis=-1).astype(np.float16)
            packed[rid] = arr
            o, ln = offs[rid], lens[rid]
            yt = np.array(Y_all[o : o + ln])
            valid = (yt >= 0) & (yt < 5)
            all_yt.append(yt[valid])
            all_p.append(arr[valid, :5].astype(np.float32))
            all_h.append(m["entropy"][valid])

        yt_cat = np.concatenate(all_yt)
        p_cat = np.concatenate(all_p)
        yp_cat = np.argmax(p_cat, axis=-1)
        acc = float((yt_cat == yp_cat).mean())
        f1s = {}
        for c in range(5):
            tp = int(((yt_cat == c) & (yp_cat == c)).sum())
            fp = int(((yt_cat != c) & (yp_cat == c)).sum())
            fn = int(((yt_cat == c) & (yp_cat == c) == False) & (yt_cat == c)).sum() if False else int(((yt_cat == c) & (yp_cat != c)).sum())
            f1s[str(c)] = float(2 * tp / max(2 * tp + fp + fn, 1))
        # Expected Calibration Error (15 bins)
        conf = np.max(p_cat, axis=-1)
        corr = (yt_cat == yp_cat).astype(np.float64)
        bins = np.linspace(0, 1, 16)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mb = (conf >= b0) & (conf < b1) if b1 < 1.0 else (conf >= b0) & (conf <= b1)
            if mb.any():
                ece += (mb.sum() / len(conf)) * abs(corr[mb].mean() - conf[mb].mean())
        # Brier score (multiclass)
        y_oh = np.eye(5, dtype=np.float32)[yt_cat]
        brier = float(np.mean(np.sum((p_cat - y_oh) ** 2, axis=-1)))

        np.savez_compressed(out_path, **packed)
        metrics = {
            "mode": mode,
            "n_nights": len(packed),
            "n_epochs": int(len(yt_cat)),
            "accuracy": acc,
            "macro_f1": float(np.mean(list(f1s.values()))),
            "class_f1": f1s,
            "ece_15bin": float(ece),
            "brier": brier,
            "mean_entropy_all": float(np.mean(np.concatenate(all_h))),
            "mean_entropy_n3": float(np.mean(np.concatenate(all_h)[yt_cat == 3])),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (out_dir / f"shhs1_oof_{mode}_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"[shhs1-oof-{mode}] DONE: acc={acc:.4f} macro_f1={metrics['macro_f1']:.4f} N3_F1={f1s['3']:.4f} ECE={ece:.4f} Brier={brier:.4f}", flush=True)


def infer_external_cohort(cohort_name: str, npz_dir: Path, models_dir: Path, out_dir: Path) -> None:
    """Zero-shot ensemble inference on any external cohort with 4-ch 64 Hz NPZ files."""
    files = sorted(npz_dir.glob("*.npz"))
    if not files:
        print(f"[ext-{cohort_name}] No npz files found in {npz_dir}, skipping.", flush=True)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Build in-memory dict matching predict_nights interface (robust-scaled per night & channel!)
    rids, starts, lens, offs = [], [], [], []
    xs_list, ys_list = [], []
    pos = 0
    for f in files:
        z = np.load(f)
        x, y = z["x"], z["y"]  # (n_ep, 4, 1920), (n_ep,)
        xs = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        med = np.median(xs, axis=(0, 2), keepdims=True)
        q75, q25 = np.percentile(xs, [75, 25], axis=(0, 2), keepdims=True)
        iqr = q75 - q25
        xs = np.clip((xs - med) / np.where(iqr > 1e-6, iqr, 1.0), -20.0, 20.0).astype(np.float16)
        xs_list.append(xs)
        ys_list.append(y.astype(np.int8))
        rids.append(f.stem)
        starts.append(0)
        lens.append(len(y))
        offs.append(pos)
        pos += len(y)

    data = {
        "X": np.concatenate(xs_list, axis=0),
        "Y": np.concatenate(ys_list, axis=0),
        "rids": rids,
        "starts": starts,
        "lens": lens,
        "offs": offs,
    }
    night_indices = list(range(len(rids)))

    for mode in ("bidir", "causal"):
        bidirectional = mode == "bidir"
        mdir = models_dir / mode
        ckpts = sorted(mdir.glob(f"{mode}_fold*_seed*.pt"))
        if not ckpts:
            print(f"[ext-{cohort_name}-{mode}] No checkpoints found in {mdir}", flush=True)
            continue
        print(f"[ext-{cohort_name}-{mode}] Zero-shot inference with {len(ckpts)} models on {len(rids)} nights...", flush=True)
        t0 = time.time()
        per_rid_probs: dict[str, list[np.ndarray]] = {r: [] for r in rids}
        for ck in ckpts:
            meta_p = ck.with_suffix(".json")
            temp = json.loads(meta_p.read_text()).get("temperature", 1.0) if meta_p.exists() else 1.0
            model = SleepStagerNet(n_ch=4, d=128, bidirectional=bidirectional).to(dev)
            model.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
            preds = predict_nights(model, data, night_indices, temp, dev, bidirectional=bidirectional)
            for r in rids:
                per_rid_probs[r].append(preds[r])

        rows = []
        all_yt, all_p = [], []
        for idx_n, rid in enumerate(rids):
            m = compute_uncertainty_metrics(per_rid_probs[rid])
            o, ln = offs[idx_n], lens[idx_n]
            yt = data["Y"][o : o + ln]
            valid = (yt >= 0) & (yt < 5)
            all_yt.append(yt[valid])
            all_p.append(np.stack([m["p_w"], m["p_n1"], m["p_n2"], m["p_n3"], m["p_rem"]], axis=-1)[valid])
            for t in range(ln):
                rows.append({
                    "rid": rid,
                    "epoch_idx": t,
                    "stage_true": int(yt[t]),
                    f"{mode}_pred_stage": int(m["pred_stage"][t]),
                    f"{mode}_p_w": float(m["p_w"][t]),
                    f"{mode}_p_n1": float(m["p_n1"][t]),
                    f"{mode}_p_n2": float(m["p_n2"][t]),
                    f"{mode}_p_n3": float(m["p_n3"][t]),
                    f"{mode}_p_rem": float(m["p_rem"][t]),
                    f"{mode}_entropy": float(m["entropy"][t]),
                    f"{mode}_epistemic_jsd": float(m["epistemic_jsd"][t]),
                    f"{mode}_n3_n2_logodds": float(m["n3_n2_logodds"][t]),
                })

        df_out = pd.DataFrame(rows)
        df_out.to_csv(out_dir / f"{cohort_name}_zeroshot_{mode}.csv.gz", index=False, compression="gzip")

        yt_cat = np.concatenate(all_yt)
        p_cat = np.concatenate(all_p)
        yp_cat = np.argmax(p_cat, axis=-1)
        acc = float((yt_cat == yp_cat).mean())
        f1s = {}
        for c in range(5):
            tp = int(((yt_cat == c) & (yp_cat == c)).sum())
            fp = int(((yt_cat != c) & (yp_cat == c)).sum())
            fn = int(((yt_cat == c) & (yp_cat != c)).sum())
            f1s[str(c)] = float(2 * tp / max(2 * tp + fp + fn, 1))
        metrics = {
            "cohort": cohort_name,
            "mode": mode,
            "n_models": len(ckpts),
            "n_nights": len(rids),
            "n_epochs": int(len(yt_cat)),
            "accuracy": acc,
            "macro_f1": float(np.mean(list(f1s.values()))),
            "class_f1": f1s,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (out_dir / f"{cohort_name}_zeroshot_{mode}_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"[ext-{cohort_name}-{mode}] DONE: acc={acc:.4f} macro_f1={metrics['macro_f1']:.4f} N3_F1={f1s['3']:.4f} ({time.time()-t0:.1f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=["shhs1", "sleep_edf_sc", "sleep_edf_st", "anphy", "dodh", "dodo"])
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if "shhs1" in args.targets:
        aggregate_shhs1_oof(args.models, args.cache, args.out)
    # Automatically include dodo whenever dodh is requested and npz_dodo exists!
    targets = list(args.targets)
    if "dodh" in targets and "dodo" not in targets and (args.features / "npz_dodo").exists():
        targets.append("dodo")
    for ext in ("sleep_edf_sc", "sleep_edf_st", "anphy", "dodh", "dodo"):
        if ext in targets:
            infer_external_cohort(ext, args.features / f"npz_{ext}", args.models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
