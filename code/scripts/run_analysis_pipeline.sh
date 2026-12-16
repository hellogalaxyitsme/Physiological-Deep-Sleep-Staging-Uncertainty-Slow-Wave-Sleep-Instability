#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${1:-./workspace}"
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FEAT="$BASE_DIR/features"
CACHE="$BASE_DIR/cache"
MODELS="$BASE_DIR/models"
STAG="$BASE_DIR/stagers"
RES="$BASE_DIR/results"
SLEEP_EDF_ST_RAW="${SLEEP_EDF_ST_RAW:-$BASE_DIR/raw/sleep_edf_st}"

mkdir -p "$STAG" "$RES"

echo "[Stage 1/9] Aggregating SHHS-1 out-of-fold predictions and zero-shot external transfer..."
python3 -u "$CODE_DIR/run_zero_shot_stagers.py" \
  --models "$MODELS" --cache "$CACHE" --features "$FEAT" --out "$STAG"

echo "[Stage 2/9] Running multi-scorer validation (DOD-H and DOD-O)..."
python3 -u "$CODE_DIR/run_multiscorer_validation.py" \
  --features "$FEAT" --stagers "$STAG" --out "$RES"

echo "[Stage 3/9] Running six-cohort IAAFT surrogate and circular-shift coupling analysis..."
python3 -u "$CODE_DIR/run_surrogate_coupling.py" \
  --features "$FEAT" --out "$RES" --n-perm 500

echo "[Stage 4/9] Running SHHS-1 conditional N3-exit prediction and state-space analysis..."
python3 -u "$CODE_DIR/run_conditional_exit_hazard.py" \
  --features "$FEAT" --stagers "$STAG" --out "$RES" --n-boot 500

echo "[Stage 5/9] Running pharmacological, HD-EEG topographic, and two-night reliability analyses..."
python3 -u "$CODE_DIR/run_external_physiology_validation.py" \
  --features "$FEAT" --stagers "$STAG" --out "$RES"

echo "[Stage 6/9] Running nested feature ablation, model-output R^2, 100 Hz check, cluster permutation, and frozen transfer..."
python3 -u "$CODE_DIR/run_ablation_and_transfer.py" \
  --features "$FEAT" --stagers "$STAG" --out "$RES" \
  --sleep-edf-st-raw "$SLEEP_EDF_ST_RAW"

echo "[Stage 7/9] Running unified same-checkpoint representation probing and sensitivity verification suite..."
python3 -u "$CODE_DIR/run_representation_and_verification.py" \
  --features "$FEAT" --cache "$CACHE" --models "$MODELS" \
  --stagers "$STAG" --out "$RES" --n-boot 2000 --seed 20261216

echo "[Stage 8/9] Running unified-seed dedicated binary N3-exit forecaster evaluation..."
python3 -u "$CODE_DIR/run_dedicated_binary_forecaster_unified.py" \
  --features "$FEAT" --cache "$CACHE" --stagers "$STAG" \
  --out "$RES" --n-boot 2000 --seed 20261216

echo "[Stage 9/9] Running SpecParam selection, established-N3 lag, and DOD-H zero-offset sensitivity checks..."
python3 -u "$CODE_DIR/run_sensitivity_checks.py" \
  --features "$FEAT" --cache "$CACHE" --stagers "$STAG" \
  --models "$MODELS" --results "$RES" --n-boot 2000 --seed 20261216

echo "Analysis pipeline complete. Results written to $RES"
