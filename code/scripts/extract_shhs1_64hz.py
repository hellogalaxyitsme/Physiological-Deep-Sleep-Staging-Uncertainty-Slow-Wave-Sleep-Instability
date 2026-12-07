#!/usr/bin/env python3
"""Extract harmonized 64 Hz (0.5-30 Hz) physiological, spectral, aperiodic, slow-wave,
complexity, artifact, strictly causal context, and IAAFT surrogate features across all
5,127 SHHS-1 nights.

Design guarantees:
- Strictly 64 Hz, 0.5-30 Hz bandpass, 1-30 Hz specparam (fixed mode).
- Past-only temporal context in covariates (only tso_min, elapsed_bout_min, log_cum_swa, prev_stage).
- Future exit outcomes (exit_30s, exit_2min, exit_5min, time_to_exit_ep, exit_dest) stored
  separately for discrete-time hazard evaluation.
- 5 IAAFT phase-randomized surrogates per N3 epoch (C4-A1) on a stratified 500-night
  stratified subset (first 100 nights per fold with >=20 N3 epochs).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_features_64hz as ef

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


def fold_of(rid: str) -> int:
    return int(rid.split("-")[-1]) % 5


def compute_aux_rms_hf(ep: np.ndarray) -> tuple[float, float]:
    x = np.asarray(ep, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return np.nan, np.nan
    rms = float(np.sqrt(np.mean(x * x)))
    freqs, psd = signal.welch(x, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128)
    m = (freqs >= 15.0) & (freqs <= 30.0)
    df = float(freqs[1] - freqs[0])
    hf = float(np.sum(psd[m]) * df)
    return rms, float(np.log10(max(hf, 1e-30)))


def process_one_night(task: tuple[str, bool]) -> tuple[str, list[dict], dict]:
    path_str, do_iaaft = task
    p = Path(path_str)
    rid = p.stem
    fold = fold_of(rid)
    try:
        z = np.load(p)
        x = z["x"]  # (n_ep, 5, 1920) float16
        y = z["y"].astype(np.int8)
    except Exception as e:
        return rid, [], {"rid": rid, "fold": fold, "status": f"load_error:{e}"}

    n_ep = len(y)
    sleep_idx = np.flatnonzero(np.isin(y, [1, 2, 3, 4]))
    n3_idx = np.flatnonzero(y == 3)
    n2_idx = np.flatnonzero(y == 2)
    if len(sleep_idx) < 60 or len(n3_idx) == 0:
        return rid, [], {
            "rid": rid,
            "fold": fold,
            "n_ep": int(n_ep),
            "n_sleep": int(len(sleep_idx)),
            "n_n3": int(len(n3_idx)),
            "status": "insufficient_sleep_or_n3",
        }

    ctx = ef.build_causal_and_outcome_table(y)
    first_sleep = int(sleep_idx[0])

    # Vectorized bandpass on C4-A1 (ch 0) and C3-A2 (ch 1)
    eeg0 = ef.bandpass_64hz(np.nan_to_num(x[:, 0, :].astype(np.float64), nan=0.0))
    eeg1 = ef.bandpass_64hz(np.nan_to_num(x[:, 1, :].astype(np.float64), nan=0.0))

    # Fast causal cumulative SWA (0.5-4 Hz Welch delta power from sleep onset) on C4-A1 and C3-A2
    freqs_all, psd0_all = signal.welch(eeg0, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    _, psd1_all = signal.welch(eeg1, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    df = float(freqs_all[1] - freqs_all[0])
    md = (freqs_all >= 0.5) & (freqs_all < 4.0)
    dp0 = np.sum(psd0_all[:, md], axis=-1) * df
    dp1 = np.sum(psd1_all[:, md], axis=-1) * df
    cum_swa0 = np.zeros(n_ep, dtype=np.float64)
    cum_swa1 = np.zeros(n_ep, dtype=np.float64)
    cum_swa0[first_sleep:] = np.cumsum(np.clip(dp0[first_sleep:], 0.0, 1e6))
    cum_swa1[first_sleep:] = np.cumsum(np.clip(dp1[first_sleep:], 0.0, 1e6))
    log_cum_swa0 = np.log1p(cum_swa0)
    log_cum_swa1 = np.log1p(cum_swa1)

    # Select all N3 epochs + up to 20 stratified N2 epochs for N2-vs-N3 boundary comparison
    rng = np.random.default_rng(int(rid.split("-")[-1]) + 20261205)
    if len(n2_idx) > 20:
        n2_sample = np.sort(rng.choice(n2_idx, size=20, replace=False))
    else:
        n2_sample = n2_idx
    target_epochs = np.unique(np.concatenate([n3_idx, n2_sample]))

    rows = []
    for t in target_epochs:
        st = int(y[t])
        eog_rms, eog_hf = compute_aux_rms_hf(x[t, 2, :])
        emg_rms, emg_hf = compute_aux_rms_hf(x[t, 4, :])

        # Extract C4-A1 (primary) and C3-A2 (secondary)
        n_iaaft_c0 = 5 if (do_iaaft and st == 3) else 0
        f0 = ef.extract_epoch_features(eeg0[t], run_specparam=True, n_iaaft=n_iaaft_c0, rng=rng)
        f1 = ef.extract_epoch_features(eeg1[t], run_specparam=True, n_iaaft=0, rng=rng)

        # Save epoch-level row with both channels averaged where QC passes + primary C4-A1 intact
        row = {
            "rid": rid,
            "fold": fold,
            "epoch_idx": int(t),
            "stage": st,
            "tso_min": float(ctx["tso_min"][t]),
            "elapsed_bout_min": float(ctx["elapsed_bout_min"][t]),
            "n3_bout_idx": int(ctx["n3_bout_idx"][t]),
            "cum_n3_min_sofar": float(ctx["cum_n3_min_sofar"][t]),
            "prev_stage": int(ctx["prev_stage"][t]),
            "log_cum_swa": float(0.5 * (log_cum_swa0[t] + log_cum_swa1[t])),
            "eog_rms": eog_rms,
            "eog_hf": eog_hf,
            "emg_rms": emg_rms,
            "emg_hf": emg_hf,
            # Separate future outcomes
            "exit_30s": int(ctx["exit_30s"][t]),
            "exit_2min": int(ctx["exit_2min"][t]),
            "exit_5min": int(ctx["exit_5min"][t]),
            "time_to_exit_ep": float(ctx["time_to_exit_ep"][t]),
            "exit_dest": int(ctx["exit_dest"][t]),
            # C4-A1 primary features
            "qc_c4": float(f0.get("qc_pass", 0.0)),
            "qc_c3": float(f1.get("qc_pass", 0.0)),
            "iaaft_computed": int(n_iaaft_c0 > 0),
        }
        # Store C4-A1 and C3-A2 averaged features (or single valid channel if one fails QC)
        keys = [
            "so_rel", "delta_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel",
            "log_total_pow", "log_delta_pow", "log_sigma_pow", "log_beta_pow",
            "se", "sef95", "ae_loglog", "ao_loglog",
            "sw_count", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean",
            "lzc", "pe", "hjorth_mob", "hjorth_comp",
            "ae", "ao", "sp_r2", "sp_err",
        ]
        q0 = f0.get("qc_pass", 0.0) > 0.5
        q1 = f1.get("qc_pass", 0.0) > 0.5
        for k in keys:
            v0 = f0.get(k, np.nan)
            v1 = f1.get(k, np.nan)
            if q0 and q1 and np.isfinite(v0) and np.isfinite(v1):
                row[k] = float(0.5 * (v0 + v1))
            elif q0 and np.isfinite(v0):
                row[k] = float(v0)
            elif q1 and np.isfinite(v1):
                row[k] = float(v1)
            else:
                row[k] = np.nan
            # Keep single-channel C4 values for core 4 metrics to match IAAFT exactly
            if k in ("lzc", "pe", "se", "ae", "ae_loglog", "delta_rel", "sp_err"):
                row[f"c4_{k}"] = float(v0) if np.isfinite(v0) else np.nan
        if n_iaaft_c0 > 0:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = float(f0.get(k, np.nan))
        else:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = np.nan
        rows.append(row)

    meta = {
        "rid": rid,
        "fold": fold,
        "n_ep": int(n_ep),
        "n_sleep": int(len(sleep_idx)),
        "n_n3": int(len(n3_idx)),
        "n_n2_sampled": int(len(n2_sample)),
        "iaaft_night": int(do_iaaft),
        "status": "ok",
    }
    return rid, rows, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--iaaft-per-fold", type=int, default=100)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted((args.export / "shhs1").glob("*.npz"))
    print(f"[shhs1] Found {len(files)} nights. Selecting stratified {args.iaaft_per_fold}/fold IAAFT subset...", flush=True)

    # Deterministic stratified selection for IAAFT: first 100 nights per fold with >=30 N3 epochs
    iaaft_counts = {k: 0 for k in range(5)}
    tasks = []
    for f in files:
        k = fold_of(f.stem)
        do_iaaft = False
        if iaaft_counts[k] < args.iaaft_per_fold:
            # Quick check of N3 count
            try:
                y = np.load(f)["y"]
                if int((y == 3).sum()) >= 30:
                    do_iaaft = True
                    iaaft_counts[k] += 1
            except Exception:
                pass
        tasks.append((str(f), do_iaaft))
    print(f"[shhs1] IAAFT nights per fold: {iaaft_counts} (total={sum(iaaft_counts.values())})", flush=True)

    # Process fold by fold so each fold saves immediately to disk
    t0 = time.time()
    all_meta = []
    for k in range(5):
        fold_out = args.out / f"shhs1_features_fold{k}.csv.gz"
        if fold_out.exists():
            print(f"[shhs1] Fold {k} already exists ({fold_out}), skipping.", flush=True)
            continue
        fold_tasks = [t for t in tasks if fold_of(Path(t[0]).stem) == k]
        print(f"[shhs1] Processing fold {k}: {len(fold_tasks)} nights with {args.workers} workers...", flush=True)
        fk_t0 = time.time()
        fold_rows = []
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rid, rows, meta in ex.map(process_one_night, fold_tasks, chunksize=4):
                all_meta.append(meta)
                if rows:
                    fold_rows.extend(rows)
                done += 1
                if done % 200 == 0 or done == len(fold_tasks):
                    print(
                        f"  [fold {k}] {done}/{len(fold_tasks)} nights | {len(fold_rows):,} rows | {time.time()-fk_t0:.1f}s",
                        flush=True,
                    )
        df_k = pd.DataFrame(fold_rows)
        df_k.to_csv(fold_out, index=False, compression="gzip")
        print(f"[shhs1] Saved {fold_out} ({len(df_k):,} rows, {time.time()-fk_t0:.1f}s)", flush=True)

    if all_meta:
        pd.DataFrame(all_meta).to_csv(args.out / "shhs1_extraction_inventory.csv", index=False)
    print(f"[shhs1] ALL FOLDS COMPLETE in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
