# Datasets, Preprocessing, and Analysis Protocol

## 1. Signal Harmonization and Quality Control

- **Sampling rate:** All EEG, EOG, and EMG signals are resampled to `64 Hz` via
  anti-aliased polyphase resampling (`scipy.signal.resample_poly`).
- **Bandpass filter:** Zero-phase fourth-order Butterworth bandpass filter
  (`0.5-30.0 Hz`, `scipy.signal.sosfiltfilt`) for feature extraction.
- **Recording-level preprocessing note:** Polyphase resampling, zero-phase
  filtering, and per-night robust scaling (median/IQR clipped to `[-20, 20]`)
  operate retrospectively across full recordings. Sequence windows (`[t-20..t]`)
  for `CNN-CausalGRU`, sleep-history covariates, and backward finite differences
  use only current and past epoch indices.
- **Amplitude quality control:** Epochs are excluded if any sample is
  non-finite, `max(|x|) > 500 uV`, peak-to-peak amplitude `> 1000 uV`, or
  `std(x) < 0.1 uV`.
- **SpecParam quality control:** Fixed aperiodic mode on `1-30 Hz`
  (`peak_width_limits=(0.5, 10.0)`, `max_n_peaks=6`, `min_peak_height=0.0`);
  fits with `MAE > 0.15` are excluded from parametric modeling.
- **DOD-H / DOD-O five-scorer alignment:** When untrimmed five-scorer JSON
  arrays from the Dreem evaluation repository are longer than the trimmed HDF5
  `/hypnogram` consensus vector, `extract_dod_64hz.py` aligns the scorer matrix
  via contiguous offset search maximizing majority-vote agreement against
  `/hypnogram` (2/25 DOD-H nights and 51/55 DOD-O nights required a nonzero
  start offset).

## 2. Channel Mappings

| Cohort | Native fs | Primary EEG Channels | Stager 4-Channel Tensor |
| --- | --- | --- | --- |
| SHHS-1 | 125 Hz | C4-A1, C3-A2 | C4-A1, C3-A2, EOG-L, EMG |
| DOD-H | 250 Hz | C3-M2, F4-M1 | C3-M2, F4-M1, EOG, EMG |
| DOD-O | 250 Hz | C3-M2, F3-M2 | C3-M2, F3-M2, EOG, EMG |
| Sleep-EDF SC | 100 Hz | Fpz-Cz, Pz-Oz | Fpz-Cz, Pz-Oz, EOG, EMG |
| Sleep-EDF ST | 100 Hz | Fpz-Cz, Pz-Oz | Fpz-Cz, Pz-Oz, EOG, EMG (zero-padded if absent) |
| ANPHY-Sleep | 1,000 Hz | 71 scalp channels (CAR) | Central/frontal CAR EEG1, EEG2, EOG, EMG |

## 3. Feature Definitions

- **Welch PSD bands (4 s Hann window, 50% overlap, 0.25 Hz resolution):**
  slow oscillation (`0.5-1.5 Hz`), delta (`0.5-4.0 Hz`), theta (`4.0-8.0 Hz`),
  alpha (`8.0-12.0 Hz`), sigma (`12.0-15.0 Hz`), and beta (`15.0-30.0 Hz`).
- **Slow-wave detection (`0.5-2.0 Hz` zero-phase Butterworth):** negative
  troughs `>= 37.5 uV` separated by `>= 0.25 s`, retained when peak-to-peak
  amplitude within `+-0.5 s` is `>= 75 uV`.
- **Backward temporal differences:** `diff_1ep`, `diff_2ep`, `diff_4ep`
  (0.5, 1.0, and 2.0-minute lags across `[t-4..t]`) computed strictly across
  consecutive epoch indices and set to `0.0` across gaps or bout boundaries.
- **Conditional exit targets:** `exit_30s`, `exit_2min`, and `exit_5min`
  require all future epochs in the horizon (`1`, `4`, or `10` epochs) to be
  present prior to recording termination with valid scored stages.

## 4. Cross-Validation and Calibration

- Subject-level 5-fold partitioning (`nsrrid % 5`) on SHHS-1 with 3 random seeds
  per fold for both `CNN-BiGRU` and `CNN-CausalGRU`.
- Early stopping and L-BFGS scalar temperature scaling use a strictly nested 5%
  subject-level inner validation split inside the 4 training folds; outer test
  fold `k` is never used during training or calibration.
- Second-stage SHHS-1 models incorporating first-stage OOF stager predictions
  share the same 5-fold subject partition; purely physiological models and all
  frozen external transfer evaluations have no cross-fold neural sharing.
