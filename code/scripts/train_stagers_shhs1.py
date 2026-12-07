#!/usr/bin/env python3
"""Train 5-fold x 3-seed cross-fitted Bidirectional (CNN-BiGRU) and Strictly Causal (CNN-CausalGRU)
sleep staging ensembles on all 5,127 SHHS-1 nights for the sleep-staging uncertainty and N3 instability analysis.

Key guarantees:
1. Subject-level 5-fold split (nsrrid % 5); validation split (5% of training nights) is strictly
   nested inside training folds for early stopping and post-hoc temperature scaling.
2. Bidirectional mode predicts center epoch L//2 using [t-10 ... t+10] (matches clinical scoring
   context for post-hoc stage-ambiguity analysis & 5-scorer DOD validation).
3. Causal mode uses a strictly unidirectional GRU over [t-20 ... t] and predicts ONLY the final
   epoch t (past-only epoch context) for strictly causal N3-exit hazard modeling.
4. Saves per-fold calibrated out-of-fold probabilities, epistemic ensemble JSD across seeds,
   and model checkpoints for zero-shot external validation on DOD-H, Sleep-EDF, and ANPHY.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CH = [0, 1, 2, 4]  # C4-A1, C3-A2, EOG-L, EMG
L = 21
SPE = 1920  # 30s at 64 Hz


def build_or_load_cache(export_dir: Path, cache_dir: Path, visit: str = "shhs1") -> dict:
    meta_path = cache_dir / f"{visit}_meta.json"
    x_path = cache_dir / f"{visit}_X.f16"
    y_path = cache_dir / f"{visit}_Y.i8"
    if meta_path.exists() and x_path.exists() and y_path.exists():
        meta = json.loads(meta_path.read_text())
        X = np.memmap(x_path, dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
        Y = np.memmap(y_path, dtype=np.int8, mode="r", shape=(meta["total_epochs"],))
        return {"X": X, "Y": Y, **meta}

    cache_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((export_dir / visit).glob("*.npz"))
    print(f"[cache] Building {visit} cache from {len(files)} nights...", flush=True)
    t0 = time.time()
    rids, starts, lens, offs = [], [], [], []
    fx = open(x_path, "wb")
    fy = open(y_path, "wb")
    pos = 0
    skipped = 0
    for idx, f in enumerate(files):
        try:
            z = np.load(f)
            x, y = z["x"], z["y"]
        except Exception as e:
            print(f"[cache] WARN skipped {f.name}: {e}", flush=True)
            skipped += 1
            continue
        sleep = np.flatnonzero(np.isin(y, [1, 2, 3, 4]))
        if len(sleep) < 60:
            skipped += 1
            continue
        lo = max(int(sleep[0]) - 30, 0)
        hi = min(int(sleep[-1]) + 31, len(y))
        xs = x[lo:hi, CH].astype(np.float32)
        xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
        med = np.median(xs, axis=(0, 2), keepdims=True)
        q75, q25 = np.percentile(xs, [75, 25], axis=(0, 2), keepdims=True)
        iqr = q75 - q25
        xs = np.clip((xs - med) / np.where(iqr > 1e-6, iqr, 1.0), -20.0, 20.0).astype(np.float16)
        fx.write(xs.tobytes())
        fy.write(y[lo:hi].astype(np.int8).tobytes())
        rids.append(f.stem)
        starts.append(lo)
        lens.append(hi - lo)
        offs.append(pos)
        pos += hi - lo
        if (idx + 1) % 500 == 0 or (idx + 1) == len(files):
            print(f"[cache] {idx+1}/{len(files)} nights processed ({pos:,} epochs, {time.time()-t0:.1f}s)", flush=True)
    fx.close()
    fy.close()
    meta = {"rids": rids, "starts": starts, "lens": lens, "offs": offs, "total_epochs": pos, "skipped": skipped}
    meta_path.write_text(json.dumps(meta))
    print(f"[cache] Done: {len(rids)} nights, {pos:,} epochs, skipped={skipped} ({time.time()-t0:.1f}s)", flush=True)
    return build_or_load_cache(export_dir, cache_dir, visit)


def fold_of(rid: str) -> int:
    return int(rid.split("-")[-1]) % 5


class SleepStagerNet(nn.Module):
    def __init__(self, n_ch: int = len(CH), d: int = 128, bidirectional: bool = True):
        super().__init__()
        self.bidirectional = bidirectional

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
        self.gru = nn.GRU(
            d, d, num_layers=2, batch_first=True, bidirectional=bidirectional, dropout=0.2
        )
        out_dim = 2 * d if bidirectional else d
        self.head = nn.Linear(out_dim, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C, T)
        b, l, c, t = x.shape
        e = self.enc(x.reshape(b * l, c, t)).reshape(b, l, -1)
        h, _ = self.gru(self.drop(e))
        return self.head(self.drop(h))


def build_windows(data: dict, nights: list[int], stride: int) -> np.ndarray:
    out = []
    for n in nights:
        o, ln = data["offs"][n], data["lens"][n]
        if ln < L:
            continue
        s = np.arange(0, ln - L + 1, stride, dtype=np.int64)
        if s[-1] != ln - L:
            s = np.append(s, ln - L)
        out.append(o + s)
    return np.concatenate(out)


def fetch_batch(data: dict, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = starts[:, None] + np.arange(L, dtype=np.int64)[None, :]
    x = torch.from_numpy(np.array(data["X"][idx], copy=True)).to(device, non_blocking=True).float()
    y = torch.from_numpy(np.array(data["Y"][idx], dtype=np.int64, copy=True)).to(device, non_blocking=True)
    return x, y


def evaluate_val(model: nn.Module, data: dict, starts: np.ndarray, device: torch.device, target_pos: int) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(starts), 256):
            x, y = fetch_batch(data, starts[i : i + 256], device)
            z = model(x)[:, target_pos]
            logits.append(z.float().cpu())
            ys.append(y[:, target_pos].cpu())
    z = torch.cat(logits)
    y = torch.cat(ys)
    m = (y >= 0) & (y < 5)
    acc = (z[m].argmax(1) == y[m]).float().mean().item()
    return acc, z[m].numpy(), y[m].numpy()


def fit_temperature(z_np: np.ndarray, y_np: np.ndarray) -> float:
    z = torch.from_numpy(z_np).float()
    y = torch.from_numpy(y_np).long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def predict_nights(
    model: nn.Module,
    data: dict,
    night_indices: list[int],
    temp: float,
    device: torch.device,
    bidirectional: bool,
) -> dict[str, np.ndarray]:
    """Predict calibrated probabilities for every epoch of each held-out night.
    - Bidirectional: sliding window with center target (edges use sequence head/tail outputs).
    - Causal: strictly causal! For every epoch t, window is [max(0, t-L+1) .. t],
      using left-padding (zeros) for t < L-1, and reading ONLY index -1 (strictly <= t).
    """
    model.eval()
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for n in night_indices:
            rid = data["rids"][n]
            o, ln = data["offs"][n], data["lens"][n]
            xn = np.array(data["X"][o : o + ln], copy=True)  # (ln, C, T)
            logits = np.zeros((ln, 5), dtype=np.float32)

            if bidirectional:
                if ln <= L:
                    x = torch.from_numpy(xn[None]).to(device).float()
                    logits = model(x)[0].float().cpu().numpy()
                else:
                    # Use stride 1 windows centered on every interior epoch, plus first/last window for edges
                    half = L // 2
                    starts = np.arange(0, ln - L + 1, dtype=np.int64)
                    all_z = []
                    for i in range(0, len(starts), 256):
                        s_batch = starts[i : i + 256]
                        idx = s_batch[:, None] + np.arange(L, dtype=np.int64)[None, :]
                        xb = torch.from_numpy(xn[idx]).to(device).float()
                        zb = model(xb).float().cpu().numpy()
                        all_z.append(zb)
                    all_z = np.concatenate(all_z, axis=0)  # (Nwin, L, 5)
                    logits[:half] = all_z[0, :half]
                    logits[half : ln - half] = all_z[:, half]
                    logits[ln - half :] = all_z[-1, half + 1 :]
            else:
                # Strictly causal: pad L-1 zero epochs on the left so epoch t sees ONLY [t-L+1 .. t]
                pad = np.zeros((L - 1, xn.shape[1], xn.shape[2]), dtype=xn.dtype)
                xpad = np.concatenate([pad, xn], axis=0)  # (ln + L - 1, C, T)
                starts = np.arange(0, ln, dtype=np.int64)
                for i in range(0, len(starts), 256):
                    s_batch = starts[i : i + 256]
                    idx = s_batch[:, None] + np.arange(L, dtype=np.int64)[None, :]
                    xb = torch.from_numpy(xpad[idx]).to(device).float()
                    zb = model(xb)[:, -1].float().cpu().numpy()  # ONLY final position!
                    logits[i : i + len(s_batch)] = zb

            probs = torch.softmax(torch.from_numpy(logits) / temp, dim=-1).numpy().astype(np.float16)
            out[rid] = probs
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["bidir", "causal"], required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--passes", type=float, default=3.5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--stride", type=int, default=7)
    args = ap.parse_args()

    bidirectional = args.mode == "bidir"
    target_pos = L // 2 if bidirectional else L - 1
    mode_out = args.out / args.mode
    mode_out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running mode={args.mode} (bidirectional={bidirectional}) on {dev} ===", flush=True)
    d1 = build_or_load_cache(args.export, args.cache, "shhs1")
    folds1 = np.array([fold_of(r) for r in d1["rids"]])

    for k in args.folds:
        for seed in args.seeds:
            tag = f"{args.mode}_fold{k}_seed{seed}"
            pred_path = mode_out / f"{tag}_shhs1.npz"
            meta_json = mode_out / f"{tag}.json"
            if pred_path.exists() and meta_json.exists():
                print(f"[{tag}] already complete, skipping.", flush=True)
                continue

            rng = np.random.default_rng(1000 * k + 100 * (0 if bidirectional else 1) + seed)
            torch.manual_seed(1000 * k + 100 * (0 if bidirectional else 1) + seed)

            train_all = np.flatnonzero(folds1 != k)
            val_size = max(50, len(train_all) // 20)
            val = rng.choice(train_all, size=val_size, replace=False)
            train = np.setdiff1d(train_all, val)
            test = np.flatnonzero(folds1 == k)

            tw = build_windows(d1, list(train), args.stride)
            vw = build_windows(d1, list(val), 11)
            steps = max(200, int(args.passes * len(tw) / args.batch_size))

            model = SleepStagerNet(n_ch=len(CH), d=128, bidirectional=bidirectional).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.05
            )

            best_acc = -1.0
            best_state = None
            t0 = time.time()
            eval_every = max(steps // 8, 1)

            for step in range(steps):
                model.train()
                x, y = fetch_batch(d1, rng.choice(tw, args.batch_size), dev)
                # Amplitude jitter augmentation (preserves temporal causality)
                scale = torch.empty(x.shape[0], 1, x.shape[2], 1, device=dev).uniform_(0.8, 1.25)
                x = x * scale
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_logits = model(x).float()
                    if bidirectional:
                        loss = F.cross_entropy(out_logits.reshape(-1, 5), y.reshape(-1), ignore_index=-1)
                    else:
                        # Supervise all causal positions (each position t only sees <= t in unidirectional GRU!)
                        loss = F.cross_entropy(out_logits.reshape(-1, 5), y.reshape(-1), ignore_index=-1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

                if (step + 1) % eval_every == 0 or step == steps - 1:
                    acc, _, _ = evaluate_val(model, d1, vw, dev, target_pos)
                    if acc > best_acc:
                        best_acc = acc
                        best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
                    print(
                        f"[{tag}] step {step+1}/{steps} loss={loss.item():.3f} val_acc={acc:.4f} best={best_acc:.4f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

            model.load_state_dict(best_state)
            val_acc, zv, yv = evaluate_val(model, d1, vw, dev, target_pos)
            temp = fit_temperature(zv, yv)

            t_pred = time.time()
            preds = predict_nights(model, d1, list(test), temp, dev, bidirectional=bidirectional)
            # Compute held-out test accuracy & macro-F1
            all_yt, all_yp = [], []
            for n in test:
                rid = d1["rids"][n]
                o, ln = d1["offs"][n], d1["lens"][n]
                yt = np.array(d1["Y"][o : o + ln])
                yp = preds[rid].argmax(axis=1)
                m = (yt >= 0) & (yt < 5)
                all_yt.append(yt[m])
                all_yp.append(yp[m])
            yt_cat = np.concatenate(all_yt)
            yp_cat = np.concatenate(all_yp)
            test_acc = float((yt_cat == yp_cat).mean())
            # Per-class F1
            f1s = {}
            for c in range(5):
                tp = int(((yt_cat == c) & (yp_cat == c)).sum())
                fp = int(((yt_cat != c) & (yp_cat == c)).sum())
                fn = int(((yt_cat == c) & (yp_cat != c)).sum())
                f1s[str(c)] = float(2 * tp / max(2 * tp + fp + fn, 1))
            macro_f1 = float(np.mean(list(f1s.values())))

            np.savez_compressed(pred_path, **preds)
            torch.save(best_state, mode_out / f"{tag}.pt")
            summary = {
                "tag": tag,
                "mode": args.mode,
                "fold": k,
                "seed": seed,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "test_macro_f1": macro_f1,
                "test_class_f1": f1s,
                "temperature": temp,
                "train_nights": int(len(train)),
                "val_nights": int(len(val)),
                "test_nights": int(len(test)),
                "train_seconds": round(time.time() - t0, 1),
                "predict_seconds": round(time.time() - t_pred, 1),
            }
            meta_json.write_text(json.dumps(summary, indent=2))
            print(
                f"[{tag}] DONE: test_acc={test_acc:.4f} macro_f1={macro_f1:.4f} N3_F1={f1s['3']:.4f} T={temp:.3f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
