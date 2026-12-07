#!/usr/bin/env python3
"""Extract harmonized 64 Hz (0.5-30 Hz) features, 5 IAAFT surrogates, 4-ch 64 Hz NPZ,
and EXACT 5-scorer human consensus/disagreement annotations across all 25 DOD-H recordings.

Supports multi-scorer external validation across healthy (DOD-H) and OSA (DOD-O) recordings.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import h5py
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


def find_signal_dataset(h: h5py.File, preferred_substrings: list[str]) -> tuple[str | None, np.ndarray | None, float]:
    """Recursively find a signal dataset matching preferred substrings and its sampling rate."""
    candidates = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 1 and obj.size > 10000:
            fs = None
            for attr_k in ("fs", "sfreq", "sampling_rate", "frequency"):
                if attr_k in obj.attrs:
                    fs = float(obj.attrs[attr_k])
                    break
            if fs is None and obj.parent is not None:
                for attr_k in ("fs", "sfreq", "sampling_rate", "frequency"):
                    if attr_k in obj.parent.attrs:
                        fs = float(obj.parent.attrs[attr_k])
                        break
            candidates.append((name, obj, fs))

    h.visititems(visitor)
    for sub in preferred_substrings:
        for name, obj, fs in candidates:
            if sub.lower() in name.lower():
                return name, np.asarray(obj[:], dtype=np.float64), (fs if fs else 250.0)
    return None, None, 250.0


def extract_scorers(h: h5py.File, rid: str, scorers_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extract (n_scorers, n_ep) scorer matrix from official Dreem scorer_1..5 JSONs
    and consensus hypnogram (n_ep,) from HDF5 /hypnogram.
    Stage encoding in DOD-H: 0=W, 1=N1, 2=N2, 3=N3, 4=REM, -1=Unscored.
    """
    scorer_arrays = []
    consensus = np.asarray(h["hypnogram"][:], dtype=np.int8) if "hypnogram" in h else None

    if scorers_dir is not None and scorers_dir.exists():
        for sdir in sorted(scorers_dir.glob("scorer_*")):
            jp = sdir / f"{rid}.json"
            if jp.exists():
                arr = np.asarray(json.loads(jp.read_text()), dtype=np.int8)
                if arr.ndim == 1:
                    scorer_arrays.append(arr)

    if not scorer_arrays and "scorers" in h:
        grp = h["scorers"]
        for k in sorted(grp.keys()):
            arr = np.asarray(grp[k][:], dtype=np.int8)
            if arr.ndim == 1:
                scorer_arrays.append(arr)

    if not scorer_arrays and consensus is None:
        raise RuntimeError(f"Could not find scorers or hypnogram; root keys={list(h.keys())}")

    if scorer_arrays:
        min_sc = min(len(a) for a in scorer_arrays)
        smat_full = np.stack([a[:min_sc] for a in scorer_arrays], axis=0)  # (S, L_sc)
        if consensus is not None:
            L_h = len(consensus)
            if min_sc > L_h:
                # Align untrimmed scorer JSONs (e.g., DOD-O) to trimmed HDF5 /hypnogram via exact contiguous offset
                mv = np.full(min_sc, -1, dtype=np.int8)
                for t in range(min_sc):
                    v = smat_full[:, t]
                    v = v[(v >= 0) & (v < 5)]
                    if len(v) > 0:
                        vals, cnts = np.unique(v, return_counts=True)
                        mv[t] = vals[int(np.argmax(cnts))]
                best_off, best_acc = 0, -1.0
                for off in range(min_sc - L_h + 1):
                    acc = float(np.mean(mv[off : off + L_h] == consensus))
                    if acc > best_acc:
                        best_acc, best_off = acc, off
                smat = smat_full[:, best_off : best_off + L_h]
            else:
                min_len = min(min_sc, L_h)
                smat = smat_full[:, :min_len]
                consensus = consensus[:min_len]
        else:
            smat = smat_full
            min_len = min_sc
            consensus = np.full(min_len, -1, dtype=np.int8)
            for t in range(min_len):
                valid = smat[:, t]
                valid = valid[(valid >= 0) & (valid < 5)]
                if len(valid) > 0:
                    vals, cnts = np.unique(valid, return_counts=True)
                    consensus[t] = vals[int(np.argmax(cnts))]
        return smat, consensus
    else:
        return consensus[None, :], consensus


def compute_human_scorer_stats(smat: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact 5-scorer agreement & Shannon entropy for every epoch."""
    n_s, n_ep = smat.shape
    p_human = np.zeros((n_ep, 5), dtype=np.float32)
    n_valid = np.zeros(n_ep, dtype=np.int8)
    for c in range(5):
        p_human[:, c] = (smat == c).sum(axis=0)
    n_valid = np.sum(p_human, axis=1).astype(np.int8)
    denom = np.maximum(n_valid[:, None].astype(np.float32), 1.0)
    p_dist = p_human / denom

    p_clip = np.clip(p_dist, 1e-7, 1.0)
    h_human = -np.sum(np.where(p_dist > 0, p_dist * np.log(p_clip), 0.0), axis=1).astype(np.float32)
    agreement_frac = np.max(p_dist, axis=1).astype(np.float32)
    n_agree_n3 = p_human[:, 3].astype(np.int8)
    n_agree_n2 = p_human[:, 2].astype(np.int8)
    return {
        "n_scorers_valid": n_valid,
        "n_agree_n3": n_agree_n3,
        "n_agree_n2": n_agree_n2,
        "p_human_n3": p_dist[:, 3].astype(np.float32),
        "p_human_n2": p_dist[:, 2].astype(np.float32),
        "human_agreement_frac": agreement_frac,
        "human_entropy": h_human,
    }


def process_one_h5(task: tuple) -> tuple[str, list[dict], list[dict], dict]:
    h5_str, scorers_dir_str, npz_dir_str, n_iaaft = task
    p = Path(h5_str)
    rid = p.stem
    scorers_dir = Path(scorers_dir_str) if scorers_dir_str else None
    try:
        with h5py.File(p, "r") as h:
            smat, consensus = extract_scorers(h, rid, scorers_dir)
            # Pick central + frontal EEG channels closest to SHHS-1 [C4-A1, C3-A2, EOG, EMG]
            # DOD-H EEG channels typically: C3_M2, F4_M1, F3_M2, F3_O1, F4_O2, FP1_M2, FP2_M1, etc.
            n1, eeg1_raw, fs1 = find_signal_dataset(h, ["C3_M2", "C3-M2", "C4_M1", "C4-M1", "F4_M1", "F4-M1"])
            n2, eeg2_raw, fs2 = find_signal_dataset(h, ["F4_M1", "F4-M1", "F3_M2", "F3-M2", "F4_O2", "F3_O1", "C4_M1"])
            if n2 == n1:
                n2, eeg2_raw, fs2 = find_signal_dataset(h, ["F3_M2", "F3-M2", "F4_O2", "F3_O1", "FP2_M1", "FP1_M2"])
            neog, eog_raw, fseog = find_signal_dataset(h, ["EOG1", "EOG_L", "EOG"])
            nemg, emg_raw, fsemg = find_signal_dataset(h, ["EMG", "CHIN"])
    except Exception as e:
        return rid, [], [], {"rid": rid, "status": f"h5_err:{e}"}

    if eeg1_raw is None:
        return rid, [], [], {"rid": rid, "status": "no_eeg_found"}

    # Check units: if std < 1e-2, likely Volts -> convert to microvolts
    def to_uv(arr: np.ndarray | None, ref_len: int) -> np.ndarray:
        if arr is None:
            return np.zeros(ref_len, dtype=np.float64)
        sd = float(np.nanstd(arr))
        if 0 < sd < 1e-2:
            return arr * 1e6
        return arr

    eeg1_uv = to_uv(eeg1_raw, len(eeg1_raw))
    eeg2_uv = to_uv(eeg2_raw, len(eeg1_raw))
    eog_uv = to_uv(eog_raw, len(eeg1_raw))
    emg_uv = to_uv(emg_raw, len(eeg1_raw))

    # Resample identically to 64 Hz
    e1_64 = ef.resample_to_64hz(eeg1_uv, fs1)
    e2_64 = ef.resample_to_64hz(eeg2_uv, fs2 if eeg2_raw is not None else fs1)
    eog_64 = ef.resample_to_64hz(eog_uv, fseog if eog_raw is not None else fs1)
    emg_64 = ef.resample_to_64hz(emg_uv, fsemg if emg_raw is not None else fs1)

    n_ep = min(len(consensus), len(e1_64) // ef.EPOCH_SAMPLES, len(e2_64) // ef.EPOCH_SAMPLES)
    if n_ep < 60:
        return rid, [], [], {"rid": rid, "status": "too_short"}

    smat = smat[:, :n_ep]
    consensus = consensus[:n_ep]
    tot_s = n_ep * ef.EPOCH_SAMPLES
    x4 = np.stack([
        e1_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        e2_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        eog_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        emg_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
    ], axis=1)
    np.savez_compressed(Path(npz_dir_str) / f"{rid}.npz", x=x4.astype(np.float16), y=consensus)

    hstats = compute_human_scorer_stats(smat)
    ctx = ef.build_causal_and_outcome_table(consensus)

    # Save ALL-epoch human scorer table (for full-night 5-scorer validation of deep stager!)
    scorer_rows = []
    for t in range(n_ep):
        scorer_rows.append({
            "rid": rid,
            "epoch_idx": t,
            "consensus_stage": int(consensus[t]),
            "n_scorers_valid": int(hstats["n_scorers_valid"][t]),
            "n_agree_n3": int(hstats["n_agree_n3"][t]),
            "n_agree_n2": int(hstats["n_agree_n2"][t]),
            "p_human_n3": float(hstats["p_human_n3"][t]),
            "p_human_n2": float(hstats["p_human_n2"][t]),
            "human_agreement_frac": float(hstats["human_agreement_frac"][t]),
            "human_entropy": float(hstats["human_entropy"][t]),
            "tso_min": float(ctx["tso_min"][t]),
            "elapsed_bout_min": float(ctx["elapsed_bout_min"][t]),
            "exit_30s": int(ctx["exit_30s"][t]),
            "exit_2min": int(ctx["exit_2min"][t]),
            "exit_5min": int(ctx["exit_5min"][t]),
            "time_to_exit_ep": float(ctx["time_to_exit_ep"][t]),
            "exit_dest": int(ctx["exit_dest"][t]),
        })

    # Harmonized 0.5-30 Hz bandpass & causal SWA
    eeg0_bp = ef.bandpass_64hz(x4[:, 0, :])
    eeg1_bp = ef.bandpass_64hz(x4[:, 1, :])
    sleep_idx = np.flatnonzero(np.isin(consensus, [1, 2, 3, 4]))
    first_sleep = int(sleep_idx[0]) if len(sleep_idx) > 0 else 0

    freqs_all, psd0_all = signal.welch(eeg0_bp, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    _, psd1_all = signal.welch(eeg1_bp, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    df_w = float(freqs_all[1] - freqs_all[0])
    md = (freqs_all >= 0.5) & (freqs_all < 4.0)
    dp = 0.5 * (np.sum(psd0_all[:, md], axis=-1) + np.sum(psd1_all[:, md], axis=-1)) * df_w
    cum_swa = np.zeros(n_ep, dtype=np.float64)
    cum_swa[first_sleep:] = np.cumsum(np.clip(dp[first_sleep:], 0.0, 1e6))
    log_cum_swa = np.log1p(cum_swa)

    # Extract detailed features for ALL epochs where ANY human scorer voted N3 (covers consensus N3 + split N2/N3!)
    # PLUS up to 40 unanimous N2 epochs per night!
    any_n3_idx = np.flatnonzero((consensus == 3) | (hstats["n_agree_n3"] >= 1))
    unan_n2_idx = np.flatnonzero((consensus == 2) & (hstats["n_agree_n3"] == 0))
    rng = np.random.default_rng(abs(hash(rid)) % (2**31))
    n2_sample = np.sort(rng.choice(unan_n2_idx, size=min(40, len(unan_n2_idx)), replace=False)) if len(unan_n2_idx) > 0 else np.array([], dtype=int)
    target_epochs = np.unique(np.concatenate([any_n3_idx, n2_sample]))

    feat_rows = []
    for t in target_epochs:
        st = int(consensus[t])
        eog_rms = float(np.sqrt(np.mean(x4[t, 2, :] ** 2)))
        emg_rms = float(np.sqrt(np.mean(x4[t, 3, :] ** 2)))
        ni = n_iaaft if (st == 3 or hstats["n_agree_n3"][t] >= 1) else 0
        f0 = ef.extract_epoch_features(eeg0_bp[t], run_specparam=True, n_iaaft=ni, rng=rng)
        f1 = ef.extract_epoch_features(eeg1_bp[t], run_specparam=True, n_iaaft=0, rng=rng)

        row = {
            "rid": rid,
            "epoch_idx": int(t),
            "stage": st,
            "n_scorers_valid": int(hstats["n_scorers_valid"][t]),
            "n_agree_n3": int(hstats["n_agree_n3"][t]),
            "n_agree_n2": int(hstats["n_agree_n2"][t]),
            "p_human_n3": float(hstats["p_human_n3"][t]),
            "human_agreement_frac": float(hstats["human_agreement_frac"][t]),
            "human_entropy": float(hstats["human_entropy"][t]),
            "tso_min": float(ctx["tso_min"][t]),
            "elapsed_bout_min": float(ctx["elapsed_bout_min"][t]),
            "n3_bout_idx": int(ctx["n3_bout_idx"][t]),
            "cum_n3_min_sofar": float(ctx["cum_n3_min_sofar"][t]),
            "prev_stage": int(ctx["prev_stage"][t]),
            "log_cum_swa": float(log_cum_swa[t]),
            "eog_rms": eog_rms,
            "emg_rms": emg_rms,
            "exit_30s": int(ctx["exit_30s"][t]),
            "exit_2min": int(ctx["exit_2min"][t]),
            "exit_5min": int(ctx["exit_5min"][t]),
            "time_to_exit_ep": float(ctx["time_to_exit_ep"][t]),
            "exit_dest": int(ctx["exit_dest"][t]),
            "qc_ch0": float(f0.get("qc_pass", 0.0)),
            "qc_ch1": float(f1.get("qc_pass", 0.0)),
            "iaaft_computed": int(ni > 0),
        }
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
            v0, v1 = f0.get(k, np.nan), f1.get(k, np.nan)
            if q0 and q1 and np.isfinite(v0) and np.isfinite(v1):
                row[k] = float(0.5 * (v0 + v1))
            elif q0 and np.isfinite(v0):
                row[k] = float(v0)
            elif q1 and np.isfinite(v1):
                row[k] = float(v1)
            else:
                row[k] = np.nan
            if k in ("lzc", "pe", "se", "ae", "ae_loglog", "delta_rel", "sp_err"):
                row[f"ch0_{k}"] = float(v0) if np.isfinite(v0) else np.nan
        if ni > 0:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = float(f0.get(k, np.nan))
        else:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = np.nan
        feat_rows.append(row)

    summ = {
        "rid": rid, "eeg1": n1, "eeg2": n2, "eog": neog, "emg": nemg,
        "fs": fs1, "n_scorers": int(smat.shape[0]), "n_ep": int(n_ep),
        "n_consensus_n3": int((consensus == 3).sum()),
        "n_unanimous_n3": int((hstats["n_agree_n3"] == smat.shape[0]).sum()),
        "n_split_n3": int(((hstats["n_agree_n3"] >= 1) & (hstats["n_agree_n3"] < smat.shape[0])).sum()),
        "status": "ok",
    }
    return rid, feat_rows, scorer_rows, summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dodh-dir", type=Path, required=True)
    ap.add_argument("--scorers-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", type=str, default="dodh")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-iaaft", type=int, default=5)
    args = ap.parse_args()

    pref = args.prefix
    args.out.mkdir(parents=True, exist_ok=True)
    npz_dir = args.out / f"npz_{pref}"
    npz_dir.mkdir(parents=True, exist_ok=True)
    h5s = sorted([p for p in args.dodh_dir.rglob("*.h5") if not p.name.startswith("._") and "__MACOSX" not in str(p)])
    print(f"[{pref}] Found {len(h5s)} clean .h5 recordings (scorers_dir={args.scorers_dir})", flush=True)

    sdir_str = str(args.scorers_dir) if args.scorers_dir else ""
    tasks = [(str(p), sdir_str, str(npz_dir), args.n_iaaft) for p in h5s]
    t0 = time.time()
    all_feat, all_sc, all_sum = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (rid, frows, srows, summ) in enumerate(ex.map(process_one_h5, tasks), 1):
            all_sum.append(summ)
            all_feat.extend(frows)
            all_sc.extend(srows)
            print(f"  [{pref}] {i}/{len(tasks)} {rid}: {summ.get('status')} (n3={summ.get('n_consensus_n3')}, unan={summ.get('n_unanimous_n3')}, split={summ.get('n_split_n3')}, {time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(all_feat).to_csv(args.out / f"{pref}_features_64hz.csv.gz", index=False, compression="gzip")
    pd.DataFrame(all_sc).to_csv(args.out / f"{pref}_all_epochs_5scorers.csv.gz", index=False, compression="gzip")
    pd.DataFrame(all_sum).to_csv(args.out / f"{pref}_inventory.csv", index=False)
    print(f"[{pref}] DONE in {time.time()-t0:.1f}s: {len(all_feat):,} feature rows, {len(all_sc):,} scorer rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
