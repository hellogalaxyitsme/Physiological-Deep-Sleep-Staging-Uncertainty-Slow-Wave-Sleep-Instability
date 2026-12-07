#!/usr/bin/env python3
"""Extract harmonized 64 Hz (0.5-30 Hz), Common-Average-Referenced (CAR) high-density
EEG features, 5-surrogate IAAFT controls, and 4-ch 64 Hz NPZ across all ANPHY-Sleep
recordings.

Extracts 71-channel CAR 64 Hz spectral, slow-wave, complexity, and IAAFT surrogate features.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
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

SUBJECT_RE = re.compile(r"(EPCTL\d{2})", re.IGNORECASE)

STAGE_MAP = {
    "W": 0, "WAKE": 0,
    "N1": 1, "S1": 1, "1": 1,
    "N2": 2, "S2": 2, "2": 2,
    "N3": 3, "S3": 3, "S4": 3, "3": 3, "4": 3,
    "R": 4, "REM": 4,
}


def norm_ch(name: str) -> str:
    s = name.upper().strip()
    for tok in ["EEG ", "EEG-", "-REF", "_REF", " REF", " "]:
        s = s.replace(tok, "")
    return s


def load_scalp_positions(dataset_root: Path) -> pd.DataFrame:
    pos_path = dataset_root / "Co-registered average positions.pos"
    rows = []
    with pos_path.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            ch = parts[1]
            try:
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                continue
            key = norm_ch(ch)
            is_periph = key.startswith(("SO", "ZY")) or (z < 0.0)
            rows.append({"channel": ch, "key": key, "x": x, "y": y, "z": z, "is_peripheral": is_periph})
    df = pd.DataFrame(rows)
    return df[~df["is_peripheral"]].reset_index(drop=True)


def parse_anphy_stages(text: str, n_epochs: int) -> np.ndarray:
    stages = np.full(n_epochs, -1, dtype=np.int8)
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = re.split(r"[\s,;]+", s)
        if len(parts) < 3:
            continue
        code = STAGE_MAP.get(parts[0].upper(), -1)
        try:
            onset = float(parts[1])
            dur = float(parts[2])
        except ValueError:
            continue
        i0 = max(0, int(round(onset / 30.0)))
        i1 = min(n_epochs, int(round((onset + dur) / 30.0)))
        if i1 > i0:
            stages[i0:i1] = code
    return stages


def channel_region(ch_key: str) -> str:
    if ch_key.startswith(("FP", "AF", "F")):
        return "Frontal"
    if ch_key.startswith(("FC", "C")):
        return "Central"
    if ch_key.startswith(("CP", "P")):
        return "Parietal"
    if ch_key.startswith(("PO", "O")):
        return "Occipital"
    if ch_key.startswith(("FT", "T", "TP")):
        return "Temporal"
    return "Other"


def process_subject(task: tuple) -> tuple[str, list[dict], list[dict], dict]:
    zip_str, scalp_keys, tmp_root_str, npz_dir_str, n_iaaft = task
    zip_path = Path(zip_str)
    m = SUBJECT_RE.search(zip_path.name)
    sid = m.group(1).upper() if m else zip_path.stem
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{sid}_", dir=tmp_root_str))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = zf.infolist()
            edf_m = next((x for x in members if not x.is_dir() and x.filename.lower().endswith(".edf")), None)
            txt_m = next((x for x in members if not x.is_dir() and x.filename.lower().endswith(".txt")), None)
            if edf_m is None or txt_m is None:
                return sid, [], [], {"subject_id": sid, "status": "missing_edf_or_txt"}
            ann_text = zf.read(txt_m).decode("utf-8-sig", errors="replace")
            edf_local = Path(zf.extract(edf_m, tmp_dir))

        raw = mne.io.read_raw_edf(str(edf_local), preload=False, verbose="ERROR")
        orig_fs = float(raw.info["sfreq"])
        raw_by_key = {norm_ch(c): c for c in raw.ch_names}
        matched_keys = [k for k in scalp_keys if k in raw_by_key]
        matched_raw_names = [raw_by_key[k] for k in matched_keys]
        if len(matched_raw_names) < 20:
            return sid, [], [], {"subject_id": sid, "status": f"too_few_channels:{len(matched_raw_names)}"}

        # Pick scalp EEG + EOG + EMG and resample cleanly to 64 Hz in chunks to keep RAM modest
        aux_picks = [c for c in ["EOG1", "EOG2", "ChEMG1", "ChEMG2"] if c in raw.ch_names]
        n_ep_total = int(raw.n_times // int(round(orig_fs * 30.0)))
        stages = parse_anphy_stages(ann_text, n_ep_total)
        sleep_idx = np.flatnonzero(np.isin(stages, [1, 2, 3, 4]))
        n3_idx = np.flatnonzero(stages == 3)
        n2_idx = np.flatnonzero(stages == 2)
        if len(sleep_idx) < 60 or len(n3_idx) == 0:
            return sid, [], [], {"subject_id": sid, "orig_fs": orig_fs, "n_ep": n_ep_total, "n_n3": int(len(n3_idx)), "status": "insufficient_n3"}

        # Load only matched EEG + aux channels, resample to 64 Hz
        all_picks = matched_raw_names + aux_picks
        raw_sub = raw.copy().pick(all_picks).load_data()
        # Convert Volts -> microvolts and resample to 64 Hz
        data_uv = raw_sub.get_data() * 1e6  # (n_ch_all, n_times)
        del raw_sub, raw
        data_64 = ef.resample_to_64hz(data_uv, orig_fs)  # (n_ch_all, n_times_64)
        del data_uv

        n_scalp = len(matched_raw_names)
        n_ep = min(n_ep_total, data_64.shape[1] // ef.EPOCH_SAMPLES)
        stages = stages[:n_ep]
        tot_s = n_ep * ef.EPOCH_SAMPLES
        eeg_64 = data_64[:n_scalp, :tot_s].reshape(n_scalp, n_ep, ef.EPOCH_SAMPLES)  # (C, E, T)
        aux_map = {aux_picks[i]: data_64[n_scalp + i, :tot_s].reshape(n_ep, ef.EPOCH_SAMPLES) for i in range(len(aux_picks))}
        del data_64

        # Zero-phase bandpass 0.5-30 Hz across all 71 scalp channels
        eeg_bp = ef.bandpass_64hz(eeg_64)  # (C, E, T)
        del eeg_64

        # Explicit Common Average Reference (CAR) per epoch across QC-valid scalp channels!
        # Exclude any channel in an epoch with max_abs > 500 uV or sd < 0.1 uV from the CAR mean
        ch_max = np.max(np.abs(eeg_bp), axis=-1)  # (C, E)
        ch_sd = np.std(eeg_bp, axis=-1)           # (C, E)
        good_mask = (ch_max <= 500.0) & (ch_sd >= 0.1) & np.all(np.isfinite(eeg_bp), axis=-1)
        # Compute epoch-wise CAR over good channels (fallback to median across channels if <10 good)
        eeg_car = np.empty_like(eeg_bp)
        for t in range(n_ep):
            gm = good_mask[:, t]
            if gm.sum() >= 10:
                ref = np.mean(eeg_bp[gm, t, :], axis=0, keepdims=True)
            else:
                ref = np.median(eeg_bp[:, t, :], axis=0, keepdims=True)
            eeg_car[:, t, :] = eeg_bp[:, t, :] - ref
        del eeg_bp

        # Save 4-channel 64 Hz NPZ [C4-CAR, C3-CAR, EOG1-EOG2, ChEMG1-ChEMG2] for zero-shot SHHS stager
        key_to_idx = {k: i for i, k in enumerate(matched_keys)}
        c4_i = key_to_idx.get("C4", key_to_idx.get("CZ", 0))
        c3_i = key_to_idx.get("C3", key_to_idx.get("FZ", min(1, n_scalp - 1)))
        eog_sig = (aux_map["EOG1"] - aux_map["EOG2"]) if ("EOG1" in aux_map and "EOG2" in aux_map) else aux_map.get("EOG1", np.zeros((n_ep, ef.EPOCH_SAMPLES)))
        emg_sig = (aux_map["ChEMG1"] - aux_map["ChEMG2"]) if ("ChEMG1" in aux_map and "ChEMG2" in aux_map) else aux_map.get("ChEMG1", np.zeros((n_ep, ef.EPOCH_SAMPLES)))
        x4 = np.stack([eeg_car[c4_i], eeg_car[c3_i], eog_sig, emg_sig], axis=1)
        np.savez_compressed(Path(npz_dir_str) / f"{sid}.npz", x=x4.astype(np.float16), y=stages)

        # Causal context & separate future outcomes
        ctx = ef.build_causal_and_outcome_table(stages)
        first_sleep = int(np.flatnonzero(np.isin(stages, [1, 2, 3, 4]))[0])

        # Causal cumulative SWA from mean of C4 & C3
        freqs_a, psd_c4 = signal.welch(eeg_car[c4_i], fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
        _, psd_c3 = signal.welch(eeg_car[c3_i], fs=ef.TARGET_FS, window="hann", nperseg=256, noverlap=128, axis=-1)
        df_w = float(freqs_a[1] - freqs_a[0])
        md = (freqs_a >= 0.5) & (freqs_a < 4.0)
        dp = 0.5 * (np.sum(psd_c4[:, md], axis=-1) + np.sum(psd_c3[:, md], axis=-1)) * df_w
        cum_swa = np.zeros(n_ep, dtype=np.float64)
        cum_swa[first_sleep:] = np.cumsum(np.clip(dp[first_sleep:], 0.0, 1e6))
        log_cum_swa = np.log1p(cum_swa)

        n3_idx = np.flatnonzero(stages == 3)
        n2_idx = np.flatnonzero(stages == 2)
        rng = np.random.default_rng(int(re.sub(r"\D", "", sid) or 1) + 20261205)
        n2_sample = np.sort(rng.choice(n2_idx, size=min(30, len(n2_idx)), replace=False)) if len(n2_idx) > 0 else np.array([], dtype=int)
        target_epochs = np.unique(np.concatenate([n3_idx, n2_sample]))

        ch_rows = []
        ep_rows = []
        f4_i = key_to_idx.get("F4", c4_i)

        for t in target_epochs:
            st = int(stages[t])
            eog_rms = float(np.sqrt(np.mean(eog_sig[t] ** 2)))
            emg_rms = float(np.sqrt(np.mean(emg_sig[t] ** 2)))

            # Extract per-channel features for ALL 71 CAR scalp channels on N3 epochs (and C4/C3/F4 on N2)
            ch_indices = range(n_scalp) if st == 3 else list({c4_i, c3_i, f4_i})
            per_ch_vals = []
            c4_res = None
            f4_res = None
            for ci in ch_indices:
                ni = n_iaaft if (st == 3 and ci in (c4_i, f4_i)) else 0
                res = ef.extract_epoch_features(eeg_car[ci, t], run_specparam=True, n_iaaft=ni, rng=rng)
                if ci == c4_i:
                    c4_res = res
                if ci == f4_i:
                    f4_res = res
                if st == 3:
                    ch_rows.append({
                        "subject_id": sid,
                        "epoch_idx": int(t),
                        "channel": matched_keys[ci],
                        "region": channel_region(matched_keys[ci]),
                        "qc_pass": float(res.get("qc_pass", 0.0)),
                        "delta_rel": float(res.get("delta_rel", np.nan)),
                        "sigma_rel": float(res.get("sigma_rel", np.nan)),
                        "beta_rel": float(res.get("beta_rel", np.nan)),
                        "sw_density": float(res.get("sw_density", np.nan)),
                        "sw_occupancy": float(res.get("sw_occupancy", np.nan)),
                        "lzc": float(res.get("lzc", np.nan)),
                        "pe": float(res.get("pe", np.nan)),
                        "se": float(res.get("se", np.nan)),
                        "ae": float(res.get("ae", np.nan)),
                        "ao": float(res.get("ao", np.nan)),
                        "ae_loglog": float(res.get("ae_loglog", np.nan)),
                        "sp_err": float(res.get("sp_err", np.nan)),
                    })
                if res.get("qc_pass", 0.0) > 0.5:
                    per_ch_vals.append((matched_keys[ci], channel_region(matched_keys[ci]), res))

            if not per_ch_vals:
                continue

            # Epoch-level summary across scalp channels + C4/F4 IAAFT
            ep_row = {
                "subject_id": sid,
                "epoch_idx": int(t),
                "stage": st,
                "n_good_channels": len(per_ch_vals),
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
            }
            for k in ["so_rel", "delta_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel",
                      "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean",
                      "lzc", "pe", "se", "ae", "ao", "ae_loglog", "sp_r2", "sp_err"]:
                vals = [r.get(k, np.nan) for _, _, r in per_ch_vals if np.isfinite(r.get(k, np.nan))]
                ep_row[k] = float(np.mean(vals)) if vals else np.nan
            if c4_res is not None:
                for k in ("lzc", "pe", "se", "ae", "ae_loglog", "delta_rel", "lzc_iaaft", "pe_iaaft", "se_iaaft", "lzc_nl_excess", "pe_nl_excess"):
                    ep_row[f"c4_{k}"] = float(c4_res.get(k, np.nan))
            if f4_res is not None:
                for k in ("lzc", "pe", "se", "ae", "ae_loglog", "lzc_iaaft", "pe_iaaft", "lzc_nl_excess", "pe_nl_excess"):
                    ep_row[f"f4_{k}"] = float(f4_res.get(k, np.nan))
            ep_rows.append(ep_row)

        summary = {
            "subject_id": sid, "orig_fs": orig_fs, "n_scalp_ch": n_scalp,
            "n_ep": int(n_ep), "n_sleep": int(len(sleep_idx)), "n_n3": int(len(n3_idx)),
            "status": "ok",
        }
        return sid, ep_rows, ch_rows, summary
    except Exception as e:
        return sid, [], [], {"subject_id": sid, "status": f"error:{e}"}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anphy-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-iaaft", type=int, default=5)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tmp_root = args.out / "tmp_anphy_extract"
    tmp_root.mkdir(parents=True, exist_ok=True)
    npz_dir = args.out / "npz_anphy"
    npz_dir.mkdir(parents=True, exist_ok=True)

    pos_df = load_scalp_positions(args.anphy_root)
    pos_df.to_csv(args.out / "anphy_scalp71_positions.csv", index=False)
    scalp_keys = pos_df["key"].tolist()
    zips = sorted(args.anphy_root.glob("EPCTL*.zip"))
    print(f"[anphy] Found {len(zips)} subject zips, {len(scalp_keys)} clean scalp channels", flush=True)

    tasks = [(str(z), scalp_keys, str(tmp_root), str(npz_dir), args.n_iaaft) for z in zips]
    t0 = time.time()
    all_ep, all_ch, all_sum = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (sid, ep_rows, ch_rows, summ) in enumerate(ex.map(process_subject, tasks), 1):
            all_sum.append(summ)
            all_ep.extend(ep_rows)
            all_ch.extend(ch_rows)
            print(f"  [anphy] {i}/{len(tasks)} {sid}: {summ.get('status')} (fs={summ.get('orig_fs')}, n3={summ.get('n_n3')}, ep_rows={len(ep_rows)}, ch_rows={len(ch_rows)}, {time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(all_ep).to_csv(args.out / "anphy_epoch_features_64hz.csv.gz", index=False, compression="gzip")
    pd.DataFrame(all_ch).to_csv(args.out / "anphy_hd_channel_features_64hz.csv.gz", index=False, compression="gzip")
    pd.DataFrame(all_sum).to_csv(args.out / "anphy_inventory.csv", index=False)
    print(f"[anphy] DONE in {time.time()-t0:.1f}s: {len(all_ep):,} epoch rows, {len(all_ch):,} HD channel rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
