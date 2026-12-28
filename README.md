# Physiological Characterization of Deep Sleep-Staging Uncertainty and Slow-Wave Sleep Instability

This repository provides the preprocessing, feature extraction, surrogate
control, deep sleep-staging, and statistical analysis codebase accompanying the
study on physiological correlates of deep sleep-staging uncertainty and
conditional slow-wave sleep (stage N3) instability across six polysomnography
cohorts.

Raw polysomnography recordings, restricted-access datasets, trained neural
network weights, and large intermediate caches are not distributed here.
Aggregate summary tables and JSON outputs from the completed analyses are
included under `results/`.

## Repository Layout

```text
code/src/                    Core 64 Hz feature extraction, slow-wave detection, and IAAFT utilities
code/scripts/                Data download, feature extraction, neural stager training, and analysis scripts
code/requirements.txt        Python dependencies
docs/                        Dataset access, channel mapping, and preprocessing documentation
results/tables/              Aggregate statistical tables and JSON outputs
results/stager_metrics/      In-domain SHHS-1 and zero-shot external staging metrics
```

## Included Analyses

- **Harmonized 64 Hz feature extraction** (`code/src/eeg_features_64hz.py` and
  `code/scripts/extract_*.py`): Polyphase resampling to 64 Hz, fourth-order
  zero-phase Butterworth filtering (0.5-30.0 Hz), Welch spectral bands,
  SpecParam aperiodic exponent and offset (1-30 Hz), slow-wave detection
  (0.5-2.0 Hz), normalized LZc, permutation entropy (m=5, tau=1), spectral
  entropy, Hjorth parameters, and IAAFT spectral surrogates.
- **Paired deep sleep-staging ensembles** (`train_stagers_shhs1.py`,
  `run_zero_shot_stagers.py`): 5-fold x 3-seed CNN-BiGRU and unidirectional
  CNN-CausalGRU ensembles trained on SHHS-1 with strictly nested 5% inner
  validation for early stopping and scalar temperature scaling, plus zero-shot
  transfer to five external cohorts.
- **Six-cohort spectral surrogate coupling** (`run_surrogate_coupling.py`):
  Spline-GAM residual coupling, within-recording circular-shift permutation
  nulls (500 iterations), and IAAFT surrogate-to-observed coupling ratios.
- **Conditional 2-minute N3-exit risk modeling, same-checkpoint representation
  probes, dedicated forecasters, and sensitivity verification**
  (`run_conditional_exit_hazard.py`, `run_ablation_and_transfer.py`,
  `run_nested_cv_and_bootstrap_validation.py`,
  `run_block_order_and_external_calibration.py`,
  `run_dedicated_neural_forecaster_and_probes.py`,
  `run_representation_and_verification.py`,
  `run_dedicated_binary_forecaster_unified.py`, `run_sensitivity_checks.py`,
  `run_extended_probing_and_sensitivity.py`,
  `run_precision_revision_suite.py`,
  `run_multiseed_and_foldmatch_sensitivity.py`,
  `run_lag_availability_baseline.py`,
  `run_matching_delta_and_gap_decomp.py`): Subject-held-out 5-fold
  logistic and XGBoost nested feature ablations, history-only decomposition,
  standalone lag-availability indicator baseline and bout-start vs.
  quality-control-gap decomposition, block-order sensitivity for
  aperiodic parameters, single-epoch physiology,
  within-outer-fold cross-fitting checks, multi-seed (seeds 0-2) and frozen
  external representation probing (4 scalar outputs, 5-class softmax
  probabilities, 5-class pre-softmax logits with/without lags, frozen
  128-dimensional GRU hidden states, matched consecutive-lag availability
  controls, direct 3-seed paired matching-shift CIs, and non-bout-start
  restriction), dedicated end-to-end binary 2-minute N3-exit CNN-CausalGRU
  forecasters, established N3 (>= 5 min) and exact consecutive-lag availability
  sensitivity, conditional delayed-exit forecasting (t+3/t+4 conditional on
  staying in N3 through t+1/t+2), nested operating-point consolidation, epoch
  eligibility and sensitivity analyses, IAAFT convergence checks, calibration
  slope/intercept and 10-bin reliability evaluation with participant-clustered
  bootstrap 95% CIs, and unified single-seed (2,000-draw participant-clustered
  bootstrap, Holm-Bonferroni multiplicity control across AUROC and Brier) frozen
  external transfer across seven external evaluation subsets (55-participant
  five-scorer DOD-O and lag-preserving unanimous 5/5 evaluation).
- **Multi-scorer, pharmacological, topographic, and longitudinal validation**
  (`run_multiscorer_validation.py`, `run_external_physiology_validation.py`,
  `run_ablation_and_transfer.py`): Five-scorer evaluation on DOD-H and DOD-O,
  double-blind temazepam crossover and native 100 Hz bandwidth sensitivity on
  Sleep-EDF ST, 69-channel complete-case spatial cluster permutation on
  ANPHY-Sleep CAR HD-EEG, and two-night ICC(2,1) reliability on Sleep-EDF SC.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

## Datasets

Six public human polysomnography cohorts are analyzed (see
[`docs/DATASETS_AND_PREPROCESSING.md`](docs/DATASETS_AND_PREPROCESSING.md) for
exact access policies, channel mappings, and quality-control rules):

1. **SHHS-1** (National Sleep Research Resource; registration and approved Data
   Access Agreement required).
2. **DOD-H** and **DOD-O** (Dreem Open Datasets; open download via Zenodo
   record `15900394` with five-scorer annotations).
3. **Sleep-EDF Expanded (SC and ST subsets)** (open download via PhysioNet,
   DOI `10.13026/C2X676`).
4. **ANPHY-Sleep** (open download via Open Science Framework, DOI
   `10.17605/OSF.IO/R26FH`).

## Running the Pipeline

After placing extracted 64 Hz feature tables and trained stager checkpoints in
a workspace directory (`features/`, `cache/`, `models/`), execute all
downstream analyses via:

```bash
bash code/scripts/run_analysis_pipeline.sh /path/to/workspace
```
