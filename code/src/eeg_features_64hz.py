#!/usr/bin/env python3
"""Harmonized 64 Hz (0.5-30 Hz) EEG feature & IAAFT surrogate extraction core.

Shared identically across SHHS-1, DOD-H, Sleep-EDF SC, Sleep-EDF ST, and ANPHY-Sleep
to eliminate sampling-rate, bandwidth, and parameter-scale discrepancies.
"""
from __future__ import annotations

import warnings
from math import gcd

import antropy as ant
import numpy as np
from scipy import signal
from specparam import SpectralModel

TARGET_FS = 64.0
EPOCH_SEC = 30.0
EPOCH_SAMPLES = int(TARGET_FS * EPOCH_SEC)  # 1920
BAND_LO = 0.5
BAND_HI = 30.0

_BP_SOS = signal.butter(4, [BAND_LO, BAND_HI], btype="bandpass", fs=TARGET_FS, output="sos")
_SW_SOS = signal.butter(4, [0.5, 2.0], btype="bandpass", fs=TARGET_FS, output="sos")


def resample_to_64hz(x: np.ndarray, orig_fs: float) -> np.ndarray:
    """Anti-aliased polyphase resampling along last axis to 64 Hz."""
    if abs(orig_fs - TARGET_FS) < 1e-3:
        return np.asarray(x, dtype=np.float64)
    up = int(round(TARGET_FS * 10))
    down = int(round(orig_fs * 10))
    g = gcd(up, down)
    up //= g
    down //= g
    return signal.resample_poly(np.asarray(x, dtype=np.float64), up, down, axis=-1)


def bandpass_64hz(x: np.ndarray) -> np.ndarray:
    """Zero-phase 0.5-30 Hz 4th-order Butterworth bandpass filter along last axis."""
    return signal.sosfiltfilt(_BP_SOS, np.asarray(x, dtype=np.float64), axis=-1)


def iaaft_surrogate(x: np.ndarray, rng: np.random.Generator, n_iter: int = 25) -> np.ndarray:
    """Iterative Amplitude Adjusted Fourier Transform (IAAFT) surrogate.
    Preserves exact linear power spectrum AND exact marginal amplitude distribution
    while destroying nonlinear phase structure.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    # Start from random permutation of amplitude values
    s = rng.permutation(x)
    for _ in range(n_iter):
        # Match Fourier amplitudes
        S = np.fft.rfft(s)
        phases = np.angle(S)
        s_spec = np.fft.irfft(target_amp * np.exp(1j * phases), n=n)
        # Match marginal amplitude distribution via rank ordering
        ranks = np.argsort(np.argsort(s_spec))
        s = sorted_x[ranks]
    # Final spectral step so linear PSD matches exactly
    S = np.fft.rfft(s)
    s_final = np.fft.irfft(target_amp * np.exp(1j * np.angle(S)), n=n)
    return s_final


def compute_slow_wave_metrics(epoch_uv: np.ndarray) -> dict[str, float]:
    """Detect slow waves (0.5-2 Hz, negative trough >=37.5 uV, p2p >=75 uV within +-0.5s)."""
    sw = signal.sosfiltfilt(_SW_SOS, epoch_uv)
    n = sw.size
    min_dist = max(1, int(round(0.25 * TARGET_FS)))  # 0.25 s
    half_win = int(round(0.5 * TARGET_FS))  # +-0.5 s

    troughs, _ = signal.find_peaks(-sw, height=37.5, distance=min_dist)
    if len(troughs) == 0:
        return {
            "sw_count": 0.0,
            "sw_density": 0.0,
            "sw_occupancy": 0.0,
            "sw_amp_p90": 0.0,
            "sw_slope_mean": 0.0,
        }

    covered = np.zeros(n, dtype=bool)
    amps = []
    slopes = []
    count = 0
    for idx in troughs:
        lo = max(0, idx - half_win)
        hi = min(n, idx + half_win + 1)
        seg = sw[lo:hi]
        ptp = float(seg.max() - seg.min())
        if ptp >= 75.0:
            count += 1
            covered[lo:hi] = True
            amps.append(ptp)
            # Down-to-up slope: from trough to following local peak within +0.5s
            post = sw[idx:hi]
            if post.size > 1:
                pk_rel = int(np.argmax(post))
                if pk_rel > 0:
                    dt_s = pk_rel / TARGET_FS
                    slopes.append(float((post[pk_rel] - sw[idx]) / dt_s))

    return {
        "sw_count": float(count),
        "sw_density": float(count * 2.0),  # per minute (30s epoch)
        "sw_occupancy": float(covered.mean()),
        "sw_amp_p90": float(np.percentile(amps, 90)) if amps else 0.0,
        "sw_slope_mean": float(np.mean(slopes)) if slopes else 0.0,
    }


def compute_psd_features(epoch_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Welch PSD (4s Hann, 50% overlap, 0.25 Hz resolution) and bandpower/SE features."""
    freqs, psd = signal.welch(
        epoch_uv,
        fs=TARGET_FS,
        window="hann",
        nperseg=256,
        noverlap=128,
        detrend="constant",
        scaling="density",
    )
    m_tot = (freqs >= BAND_LO) & (freqs <= BAND_HI)
    f_use = freqs[m_tot]
    p_use = np.maximum(psd[m_tot], 1e-30)
    df = float(freqs[1] - freqs[0])
    tot_pow = float(np.sum(p_use) * df)

    def band_pow(f0: float, f1: float) -> float:
        m = (freqs >= f0) & (freqs < f1)
        return float(np.sum(psd[m]) * df)

    p_so = band_pow(0.5, 1.5)
    p_delta = band_pow(0.5, 4.0)
    p_theta = band_pow(4.0, 8.0)
    p_alpha = band_pow(8.0, 12.0)
    p_sigma = band_pow(12.0, 15.0)
    p_beta = band_pow(15.0, 30.01)

    denom = max(tot_pow, 1e-30)
    # Normalized Shannon spectral entropy (0.5-30 Hz)
    prob = p_use / np.sum(p_use)
    se = float(-np.sum(prob * np.log(prob)) / np.log(prob.size))

    # Spectral edge frequency 95%
    csum = np.cumsum(prob)
    sef95 = float(f_use[min(int(np.searchsorted(csum, 0.95)), f_use.size - 1)])

    # Fast OLS log-log aperiodic slope (2-30 Hz)
    m_ll = (freqs >= 2.0) & (freqs <= 30.0)
    lf = np.log10(freqs[m_ll])
    lp = np.log10(np.maximum(psd[m_ll], 1e-30))
    slope, intercept = np.polyfit(lf, lp, 1)

    feats = {
        "delta_pow": p_delta,
        "log_total_pow": float(np.log10(denom)),
        "log_delta_pow": float(np.log10(max(p_delta, 1e-30))),
        "log_sigma_pow": float(np.log10(max(p_sigma, 1e-30))),
        "log_beta_pow": float(np.log10(max(p_beta, 1e-30))),
        "so_rel": p_so / denom,
        "delta_rel": p_delta / denom,
        "theta_rel": p_theta / denom,
        "alpha_rel": p_alpha / denom,
        "sigma_rel": p_sigma / denom,
        "beta_rel": p_beta / denom,
        "se": se,
        "sef95": sef95,
        "ae_loglog": float(-slope),
        "ao_loglog": float(intercept),
    }
    return freqs, psd, feats


def fit_specparam_single(freqs: np.ndarray, psd: np.ndarray, fit_range: tuple[float, float] = (1.0, 30.0)) -> dict[str, float]:
    """Fit specparam fixed aperiodic model on 1-30 Hz."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = SpectralModel(
                peak_width_limits=(0.5, 10.0),
                max_n_peaks=6,
                min_peak_height=0.0,
                aperiodic_mode="fixed",
                verbose=False,
            )
            sm.fit(freqs, psd, list(fit_range))
            ap = sm.get_params("aperiodic")
            # specparam 2.0 API compatibility
            if ap is None or len(ap) < 2 or not np.all(np.isfinite(ap)):
                return {"ae": np.nan, "ao": np.nan, "sp_r2": np.nan, "sp_err": np.nan}
            ao, ae = float(ap[0]), float(ap[1])
            # Extract r2 and error robustly across specparam 2.0rc versions
            try:
                r2 = float(sm.get_metrics("gof", "r_squared"))
                err = float(sm.get_metrics("error", "mae"))
            except Exception:
                r2 = float(getattr(sm.results.metrics, "results", {}).get("gof_rsquared", np.nan))
                err = float(getattr(sm.results.metrics, "results", {}).get("error_mae", np.nan))
            return {"ae": ae, "ao": ao, "sp_r2": r2, "sp_err": err}
    except Exception:
        return {"ae": np.nan, "ao": np.nan, "sp_r2": np.nan, "sp_err": np.nan}


def compute_complexity_only(epoch_uv: np.ndarray) -> dict[str, float]:
    """Scale-matched LZc, PE (m=5, tau=1 at 64 Hz => 62.5 ms), and Hjorth parameters."""
    x = np.asarray(epoch_uv, dtype=np.float64)
    # Median-binarized normalized LZc
    med = np.median(x)
    bseq = (x > med).astype(np.uint8)
    lzc = float(ant.lziv_complexity(bseq, normalize=True))
    pe = float(ant.perm_entropy(x, order=5, delay=1, normalize=True))
    mob, comp = ant.hjorth_params(x)
    return {
        "lzc": lzc,
        "pe": pe,
        "hjorth_mob": float(mob),
        "hjorth_comp": float(comp),
    }


def extract_epoch_features(
    epoch_uv: np.ndarray,
    run_specparam: bool = True,
    n_iaaft: int = 0,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Compute complete harmonized 64 Hz feature dictionary for a single filtered 30s epoch (uV)."""
    x = np.asarray(epoch_uv, dtype=np.float64)
    finite = bool(np.all(np.isfinite(x)))
    if not finite:
        return {"qc_pass": 0.0}
    max_abs = float(np.max(np.abs(x)))
    ptp = float(np.ptp(x))
    sd = float(np.std(x))
    qc_pass = float((max_abs <= 500.0) and (ptp <= 1000.0) and (sd >= 0.1))

    freqs, psd, out = compute_psd_features(x)
    out["qc_pass"] = qc_pass
    out["epoch_sd_uv"] = sd
    out.update(compute_slow_wave_metrics(x))
    out.update(compute_complexity_only(x))

    if run_specparam:
        out.update(fit_specparam_single(freqs, psd, (1.0, 30.0)))

    if n_iaaft > 0:
        if rng is None:
            rng = np.random.default_rng(42)
        lzc_s, pe_s, se_s, ae_ll_s = [], [], [], []
        for _ in range(n_iaaft):
            xs = iaaft_surrogate(x, rng=rng, n_iter=20)
            cs = compute_complexity_only(xs)
            _, _, ps = compute_psd_features(xs)
            lzc_s.append(cs["lzc"])
            pe_s.append(cs["pe"])
            se_s.append(ps["se"])
            ae_ll_s.append(ps["ae_loglog"])
        out["lzc_iaaft"] = float(np.mean(lzc_s))
        out["pe_iaaft"] = float(np.mean(pe_s))
        out["se_iaaft"] = float(np.mean(se_s))
        out["ae_loglog_iaaft"] = float(np.mean(ae_ll_s))
        out["lzc_nl_excess"] = out["lzc"] - out["lzc_iaaft"]
        out["pe_nl_excess"] = out["pe"] - out["pe_iaaft"]
        out["se_nl_excess"] = out["se"] - out["se_iaaft"]

    return out


def build_causal_and_outcome_table(stages: np.ndarray) -> dict[str, np.ndarray]:
    """Build strictly causal temporal context (past-only epoch context) AND separate future outcomes.
    Stage encoding: 0=W, 1=N1, 2=N2, 3=N3, 4=REM, <0=Unknown/Artifact.
    """
    n = len(stages)
    sleep_idx = np.flatnonzero(np.isin(stages, [1, 2, 3, 4]))
    first_sleep = int(sleep_idx[0]) if len(sleep_idx) > 0 else n

    tso_min = np.full(n, np.nan, dtype=np.float32)
    elapsed_bout_min = np.zeros(n, dtype=np.float32)
    n3_bout_idx = np.zeros(n, dtype=np.int32)
    cum_n3_min_sofar = np.zeros(n, dtype=np.float32)
    prev_stage = np.full(n, -1, dtype=np.int8)

    in_bout = False
    bout_num = 0
    bout_len_so_far = 0
    cum_n3 = 0

    for t in range(n):
        if t >= first_sleep:
            tso_min[t] = (t - first_sleep) * 0.5
        if t > 0:
            prev_stage[t] = stages[t - 1]
        if stages[t] == 3:
            if not in_bout:
                in_bout = True
                bout_num += 1
                bout_len_so_far = 1
            else:
                bout_len_so_far += 1
            cum_n3 += 1
            elapsed_bout_min[t] = bout_len_so_far * 0.5
            n3_bout_idx[t] = bout_num
            cum_n3_min_sofar[t] = cum_n3 * 0.5
        else:
            in_bout = False
            bout_len_so_far = 0

    # Strictly separate future outcome targets (ONLY used as Y in causal hazard evaluation!)
    exit_30s = np.full(n, -1, dtype=np.int8)
    exit_2min = np.full(n, -1, dtype=np.int8)
    exit_5min = np.full(n, -1, dtype=np.int8)
    time_to_exit_ep = np.full(n, np.nan, dtype=np.float32)
    exit_dest = np.full(n, -1, dtype=np.int8)  # 0=W,1=N1,2=N2,4=REM,9=Other

    for t in range(n):
        if stages[t] != 3:
            continue
        if t + 1 < n and stages[t + 1] >= 0:
            exit_30s[t] = int(stages[t + 1] != 3)
        if t + 4 < n:
            fut4 = stages[t + 1 : t + 5]
            if np.all(fut4 >= 0):
                exit_2min[t] = int(np.any(fut4 != 3))
        if t + 10 < n:
            fut10 = stages[t + 1 : t + 11]
            if np.all(fut10 >= 0):
                exit_5min[t] = int(np.any(fut10 != 3))
        # Find exact time to exit
        for k in range(t + 1, n):
            if stages[k] != 3:
                time_to_exit_ep[t] = float(k - t)
                exit_dest[t] = int(stages[k]) if stages[k] in (0, 1, 2, 4) else 9
                break

    return {
        "tso_min": tso_min,
        "elapsed_bout_min": elapsed_bout_min,
        "n3_bout_idx": n3_bout_idx,
        "cum_n3_min_sofar": cum_n3_min_sofar,
        "prev_stage": prev_stage,
        "exit_30s": exit_30s,
        "exit_2min": exit_2min,
        "exit_5min": exit_5min,
        "time_to_exit_ep": time_to_exit_ep,
        "exit_dest": exit_dest,
    }
