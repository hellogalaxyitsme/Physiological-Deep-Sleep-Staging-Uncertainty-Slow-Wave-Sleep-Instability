#!/usr/bin/env python3
"""Extract harmonized 64 Hz (0.5-30 Hz) features + 5 IAAFT surrogates + 4-ch 64 Hz NPZ
for Sleep-EDF Sleep Cassette (SC, test-retest) and Sleep Telemetry (ST, Placebo vs Temazepam).

Strictly zero-leakage causal context + separate future exit outcomes.
Exact Placebo vs Temazepam night mapping parsed directly from ST-subjects.xls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import sys
import time
from pathlib import Path

import mne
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

STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # R&K 3+4 -> N3
    "Sleep stage R": 4,
    "Sleep stage ?": -1,
    "Movement time": -1,
}


def load_sc_demographics(root: Path) -> dict[int, dict]:
    df = pd.read_excel(root / "SC-subjects.xls")
    # Columns: subject, night, age, sex (F=1, M=2)
    out = {}
    for _, row in df.iterrows():
        try:
            subj = int(row.iloc[0])
            night = int(row.iloc[1])
            age = float(row.iloc[2])
            sex = int(row.iloc[3])
            out[(subj, night)] = {"age": age, "sex": sex}
        except Exception:
            continue
    return out


def load_st_metadata(root: Path) -> dict[tuple[int, int], dict]:
    """Parse exact Placebo vs Temazepam night mapping from ST-subjects.xls.
    Note: ST-subjects.xls header encodes sex as M1/F2 (1=Male, 2=Female),
    whereas SC-subjects.xls encodes sex as F=1, M=2.
    """
    df = pd.read_excel(root / "ST-subjects.xls")
    out = {}
    for _, row in df.iloc[1:].iterrows():
        try:
            nr = int(row.iloc[0])
            age = float(row.iloc[1])
            sex = int(row.iloc[2])
            placebo_night = int(row.iloc[3])
            temaz_night = int(row.iloc[5])
            out[(nr, placebo_night)] = {"age": age, "sex": sex, "treatment": "placebo"}
            out[(nr, temaz_night)] = {"age": age, "sex": sex, "treatment": "temazepam"}
        except Exception:
            continue
    return out


def pair_psg_hypnogram(folder: Path) -> list[tuple[Path, Path, str, int, int]]:
    psgs = sorted(folder.glob("*-PSG.edf"))
    hyps = sorted(folder.glob("*-Hypnogram.edf"))
    hyp_by_prefix = {}
    for h in hyps:
        # e.g., SC4001EC-Hypnogram.edf -> prefix SC4001 (first 6 chars)
        hyp_by_prefix[h.name[:6]] = h
    pairs = []
    for p in psgs:
        prefix = p.name[:6]
        h = hyp_by_prefix.get(prefix)
        if h is None:
            continue
        # SC4001 -> subj=0, night=1; ST7011 -> subj=1, night=1
        m = re.match(r"^(SC4|ST7)(\d{2})(\d)$", prefix)
        if not m:
            continue
        subj_num = int(m.group(2))
        night_num = int(m.group(3))
        pairs.append((p, h, prefix, subj_num, night_num))
    return pairs


def extract_hypnogram_stages(hyp_path: Path, n_epochs: int) -> np.ndarray:
    ann = mne.read_annotations(str(hyp_path))
    stages = np.full(n_epochs, -1, dtype=np.int8)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        code = STAGE_MAP.get(str(desc).strip(), -1)
        s0 = max(0, int(round(onset / 30.0)))
        s1 = min(n_epochs, int(round((onset + dur) / 30.0)))
        if s1 > s0:
            stages[s0:s1] = code
    return stages


def process_recording(task: tuple) -> tuple[str, list[dict], dict]:
    cohort, psg_str, hyp_str, prefix, subj_num, night_num, meta_info, npz_dir_str, n_iaaft = task
    psg_path = Path(psg_str)
    hyp_path = Path(hyp_str)
    npz_dir = Path(npz_dir_str)
    subj_id = f"{cohort.upper()}_{subj_num:02d}"
    rid = prefix

    try:
        raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose="ERROR")
    except Exception as e:
        return rid, [], {"rid": rid, "cohort": cohort, "status": f"load_err:{e}"}

    orig_fs = float(raw.info["sfreq"])
    ch_names = raw.ch_names

    def pick_ch(candidates: list[str]) -> np.ndarray:
        for cand in candidates:
            for c in ch_names:
                if cand.lower() in c.lower():
                    # MNE EDF data is in Volts -> convert to microvolts
                    return raw.get_data(picks=[c])[0] * 1e6
        return np.zeros(raw.n_times, dtype=np.float64)

    eeg0_raw = pick_ch(["EEG Fpz-Cz"])
    eeg1_raw = pick_ch(["EEG Pz-Oz"])
    eog_raw = pick_ch(["EOG horizontal", "EOG"])
    emg_raw = pick_ch(["EMG submental", "EMG"])

    # Resample all 4 channels identically to 64 Hz
    eeg0_64 = ef.resample_to_64hz(eeg0_raw, orig_fs)
    eeg1_64 = ef.resample_to_64hz(eeg1_raw, orig_fs)
    eog_64 = ef.resample_to_64hz(eog_raw, orig_fs)
    emg_64 = ef.resample_to_64hz(emg_raw, orig_fs)

    n_ep = min(len(eeg0_64), len(eeg1_64), len(eog_64), len(emg_64)) // ef.EPOCH_SAMPLES
    if n_ep < 60:
        return rid, [], {"rid": rid, "cohort": cohort, "status": "too_short"}

    tot_s = n_ep * ef.EPOCH_SAMPLES
    # Save 4-channel 64 Hz NPZ (matches SHHS-1 CH=[EEG1, EEG2, EOG, EMG] layout for zero-shot deep stager!)
    x4 = np.stack([
        eeg0_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        eeg1_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        eog_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
        emg_64[:tot_s].reshape(n_ep, ef.EPOCH_SAMPLES),
    ], axis=1)
    y = extract_hypnogram_stages(hyp_path, n_ep)
    np.savez_compressed(npz_dir / f"{rid}.npz", x=x4.astype(np.float16), y=y)

    sleep_idx = np.flatnonzero(np.isin(y, [1, 2, 3, 4]))
    n3_idx = np.flatnonzero(y == 3)
    n2_idx = np.flatnonzero(y == 2)
    if len(sleep_idx) < 60 or len(n3_idx) == 0:
        return rid, [], {
            "rid": rid, "cohort": cohort, "subject_id": subj_id, "night": night_num,
            "n_ep": int(n_ep), "n_sleep": int(len(sleep_idx)), "n_n3": int(len(n3_idx)),
            "status": "no_n3_or_short", **meta_info,
        }

    ctx = ef.build_causal_and_outcome_table(y)
    first_sleep = int(sleep_idx[0])

    # Bandpass 0.5-30 Hz at 64 Hz identically to SHHS-1
    eeg0_bp = ef.bandpass_64hz(x4[:, 0, :])
    eeg1_bp = ef.bandpass_64hz(x4[:, 1, :])

    # Causal cumulative SWA
    freqs_all, psd0_all = signal.welch(eeg0_bp, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    _, psd1_all = signal.welch(eeg1_bp, fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
    df = float(freqs_all[1] - freqs_all[0])
    md = (freqs_all >= 0.5) & (freqs_all < 4.0)
    dp0 = np.sum(psd0_all[:, md], axis=-1) * df
    dp1 = np.sum(psd1_all[:, md], axis=-1) * df
    cum0 = np.zeros(n_ep, dtype=np.float64)
    cum1 = np.zeros(n_ep, dtype=np.float64)
    cum0[first_sleep:] = np.cumsum(np.clip(dp0[first_sleep:], 0.0, 1e6))
    cum1[first_sleep:] = np.cumsum(np.clip(dp1[first_sleep:], 0.0, 1e6))
    lcswa0 = np.log1p(cum0)
    lcswa1 = np.log1p(cum1)

    rng = np.random.default_rng(subj_num * 100 + night_num + 20261205)
    n2_sample = np.sort(rng.choice(n2_idx, size=min(40, len(n2_idx)), replace=False)) if len(n2_idx) > 0 else np.array([], dtype=int)
    target_epochs = np.unique(np.concatenate([n3_idx, n2_sample]))

    rows = []
    for t in target_epochs:
        st = int(y[t])
        # Compute per-channel features for both Fpz-Cz and Pz-Oz
        eog_rms = float(np.sqrt(np.mean(x4[t, 2, :] ** 2)))
        emg_rms = float(np.sqrt(np.mean(x4[t, 3, :] ** 2)))
        ni = n_iaaft if st == 3 else 0
        f0 = ef.extract_epoch_features(eeg0_bp[t], run_specparam=True, n_iaaft=ni, rng=rng)
        f1 = ef.extract_epoch_features(eeg1_bp[t], run_specparam=True, n_iaaft=0, rng=rng)

        row = {
            "cohort": cohort,
            "rid": rid,
            "subject_id": subj_id,
            "night": int(night_num),
            "age": float(meta_info.get("age", np.nan)),
            "sex": int(meta_info.get("sex", -1)),
            "treatment": str(meta_info.get("treatment", "none")),
            "epoch_idx": int(t),
            "stage": st,
            "tso_min": float(ctx["tso_min"][t]),
            "elapsed_bout_min": float(ctx["elapsed_bout_min"][t]),
            "n3_bout_idx": int(ctx["n3_bout_idx"][t]),
            "cum_n3_min_sofar": float(ctx["cum_n3_min_sofar"][t]),
            "prev_stage": int(ctx["prev_stage"][t]),
            "log_cum_swa": float(0.5 * (lcswa0[t] + lcswa1[t])),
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
            if k in ("lzc", "pe", "se", "ae", "ae_loglog", "delta_rel", "sp_err"):
                row[f"fpz_{k}"] = float(v0) if np.isfinite(v0) else np.nan
                row[f"pz_{k}"] = float(v1) if np.isfinite(v1) else np.nan
        if ni > 0:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = float(f0.get(k, np.nan))
        else:
            for k in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "ae_loglog_iaaft", "lzc_nl_excess", "pe_nl_excess", "se_nl_excess"):
                row[k] = np.nan
        rows.append(row)

    summary = {
        "rid": rid, "cohort": cohort, "subject_id": subj_id, "night": night_num,
        "n_ep": int(n_ep), "n_sleep": int(len(sleep_idx)), "n_n3": int(len(n3_idx)),
        "status": "ok", **meta_info,
    }
    return rid, rows, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep-edf-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-iaaft", type=int, default=5)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sc_meta = load_sc_demographics(args.sleep_edf_root)
    st_meta = load_st_metadata(args.sleep_edf_root)

    for cohort, subdir, meta_map in [
        ("sleep_edf_sc", "sleep-cassette", sc_meta),
        ("sleep_edf_st", "sleep-telemetry", st_meta),
    ]:
        npz_dir = args.out / f"npz_{cohort}"
        npz_dir.mkdir(parents=True, exist_ok=True)
        pairs = pair_psg_hypnogram(args.sleep_edf_root / subdir)
        print(f"[{cohort}] Found {len(pairs)} PSG-Hypnogram pairs", flush=True)
        tasks = [
            (cohort, str(p), str(h), pref, snum, nnum, meta_map.get((snum, nnum), {}), str(npz_dir), args.n_iaaft)
            for (p, h, pref, snum, nnum) in pairs
        ]
        t0 = time.time()
        all_rows, all_sum = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (rid, rows, summ) in enumerate(ex.map(process_recording, tasks), 1):
                all_sum.append(summ)
                if rows:
                    all_rows.extend(rows)
                if i % 25 == 0 or i == len(tasks):
                    print(f"  [{cohort}] {i}/{len(tasks)} done | {len(all_rows):,} rows ({time.time()-t0:.1f}s)", flush=True)
        pd.DataFrame(all_rows).to_csv(args.out / f"{cohort}_features_64hz.csv.gz", index=False, compression="gzip")
        pd.DataFrame(all_sum).to_csv(args.out / f"{cohort}_inventory.csv", index=False)
        print(f"[{cohort}] Saved {len(all_rows):,} rows in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
