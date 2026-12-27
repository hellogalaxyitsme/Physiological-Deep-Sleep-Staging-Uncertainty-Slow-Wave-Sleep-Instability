#!/usr/bin/env python3
"""Participant-level IAAFT inference, 3-seed matched lag-availability probing, shared column-subsampling,
and fold-matched 200-tree external sensitivity analysis.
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
import xgboost as xgb
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import add_causal_backward_diffs
from run_block_order_and_external_calibration import holm_adjust
from run_dedicated_neural_forecaster_and_probes import build_night_index_pack, load_external_npz_mem
from run_representation_and_verification import (
    build_array_lags,
    extract_same_ckpt_representations,
    run_unified_bootstrap,
)
from run_extended_probing_and_sensitivity import EXTRA_DODO_RID
from run_precision_revision_suite import compute_exact_lag_availability, run_reversal_bootstrap
from train_stagers_shhs1 import CH, SPE


def participant_level_iaaft_excess(
    df: pd.DataFrame,
    night_col: str,
    subj_col: str,
    ch_prefix: str,
    n_boot: int = 2000,
    seed: int = 20261216,
) -> dict:
    """Average within-night Delta LZc_NL per night, then per participant."""
    df = df.copy()
    for base in ("lzc_iaaft", "pe_iaaft", "se_iaaft", "lzc_nl_excess"):
        if base not in df.columns and f"{ch_prefix}{base}" in df.columns:
            df[base] = df[f"{ch_prefix}{base}"]
    lzc_col = f"{ch_prefix}lzc"
    sub = df[(df["stage"] == 3)].dropna(subset=[lzc_col, "lzc_iaaft"]).copy()
    sub["lzc_nl_excess"] = sub[lzc_col] - sub["lzc_iaaft"]
    if subj_col == night_col:
        night_means = sub.groupby(subj_col, as_index=False)["lzc_nl_excess"].mean()
        subj_means = night_means
    else:
        night_means = sub.groupby([subj_col, night_col], as_index=False)["lzc_nl_excess"].mean()
        subj_means = night_means.groupby(subj_col, as_index=False)["lzc_nl_excess"].mean()
    vals = subj_means["lzc_nl_excess"].to_numpy(dtype=np.float64)
    n_subj = len(vals)
    n_nights = int(len(night_means))
    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1))
    dz = float(mean_v / max(sd_v, 1e-12))
    w_stat, w_p = stats.wilcoxon(vals, alternative="two-sided")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_subj, size=(n_boot, n_subj))
    boot_means = vals[idx].mean(axis=1)
    boot_sds = vals[idx].std(axis=1, ddof=1)
    boot_dz = boot_means / np.maximum(boot_sds, 1e-12)
    return {
        "n_n3_epochs": int(len(sub)),
        "n_nights": n_nights,
        "n_participants": int(n_subj),
        "mean": mean_v,
        "mean_ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "sd": sd_v,
        "cohen_dz": dz,
        "cohen_dz_ci95": [float(np.percentile(boot_dz, 2.5)), float(np.percentile(boot_dz, 97.5))],
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Sensitivity] Starting multi-seed and fold-matched sensitivity suite (device={device}, B={args.n_boot})", flush=True)

    out: dict = {"seed": args.seed, "n_boot": args.n_boot}

    # =========================================================================
    # MODULE 1: Participant-level IAAFT Delta LZc_NL across all 6 cohorts
    # =========================================================================
    print("\n=== [1/4] Participant-level IAAFT Delta LZc_NL across all 6 cohorts ===", flush=True)
    iaaft_out = {}
    shhs_parts = [pd.read_csv(args.features / f"shhs1_features_fold{k}.csv.gz") for k in range(5)]
    shhs_raw = pd.concat(shhs_parts, ignore_index=True)
    shhs_id = "nsrrid" if "nsrrid" in shhs_raw.columns else "rid"
    iaaft_out["shhs1"] = participant_level_iaaft_excess(shhs_raw, shhs_id, shhs_id, "c4_", args.n_boot, args.seed)
    del shhs_parts, shhs_raw

    dh_raw = pd.read_csv(args.features / "dodh_features_64hz.csv.gz")
    iaaft_out["dodh"] = participant_level_iaaft_excess(dh_raw, "rid", "rid", "ch0_", args.n_boot, args.seed)

    do_raw = pd.read_csv(args.features / "dodo_features_64hz.csv.gz")
    do_raw = do_raw[do_raw["rid"] != EXTRA_DODO_RID].copy()
    iaaft_out["dodo_55"] = participant_level_iaaft_excess(do_raw, "rid", "rid", "ch0_", args.n_boot, args.seed)

    sc_raw = pd.read_csv(args.features / "sleep_edf_sc_features_64hz.csv.gz")
    iaaft_out["sleep_edf_sc"] = participant_level_iaaft_excess(sc_raw, "rid", "subject_id", "fpz_", args.n_boot, args.seed)

    st_raw = pd.read_csv(args.features / "sleep_edf_st_features_64hz.csv.gz")
    iaaft_out["sleep_edf_st"] = participant_level_iaaft_excess(st_raw, "rid", "subject_id", "fpz_", args.n_boot, args.seed)

    an_raw = pd.read_csv(args.features / "anphy_epoch_features_64hz.csv.gz")
    iaaft_out["anphy"] = participant_level_iaaft_excess(an_raw, "subject_id", "subject_id", "c4_", args.n_boot, args.seed)

    for c, v in iaaft_out.items():
        print(
            f"  [IAAFT {c:13s}] N_subj={v['n_participants']:3d} (nights={v['n_nights']:3d}, ep={v['n_n3_epochs']:6d}) "
            f"mean={v['mean']:+.4f} [{v['mean_ci95'][0]:+.4f},{v['mean_ci95'][1]:+.4f}] "
            f"dz={v['cohen_dz']:+.2f} [{v['cohen_dz_ci95'][0]:+.2f},{v['cohen_dz_ci95'][1]:+.2f}] p={v['wilcoxon_p']:.3e}",
            flush=True,
        )
    out["part1_participant_level_iaaft"] = iaaft_out

    # =========================================================================
    # Load canonical SHHS-1 N3 table (canonical SHHS-1 complete-case N3 table)
    # =========================================================================
    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    ae_cols = ["ae", "ao"]
    lin_ext_cols = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth"]
    lin_full_cols = lin_ext_cols + ["sef95"]
    cplx_ext_cols = ["lzc", "pe", "se"]
    cplx_full_cols = cplx_ext_cols + ["hjorth_mob", "hjorth_comp"]
    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
    phys_hist_diffs = [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    deep_hist_diffs = [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]

    m2h = sw_cols + hist4_cols + ae_cols + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m2h_ext = sw_cols + hist4_cols + ae_cols + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    m6_full = m2h + deep_cols
    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m2h_ext + deep_cols + deep_hist_diffs))

    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = compute_exact_lag_availability(n3, "rid")
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rid_to_in = {r: (idx % 5) for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rid_to_in).to_numpy(dtype=np.int64)

    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}
    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)
    IND_all = sub[["ok_lag1", "ok_lag2", "ok_lag4"]].to_numpy(dtype=np.float64)

    # =========================================================================
    # MODULE 2 & 3:
    #   - Seed 0 shared colsample_bytree=0.8 sensitivity (all 4 cells + interactions)
    #   - Seeds 1 & 2 complete matched 0h+ind and +4h+ind & signed interactions
    # =========================================================================
    print("\n=== [2/4 & 3/4] Seeds 0 (colsample=0.8) & Seeds 1, 2 (Complete Matched 0h/+4h) ===", flush=True)
    s0_col08_preds = {
        k: np.full(len(sub), np.nan, dtype=np.float64)
        for k in [
            "Z5_lags_0h_c08", "H128_0h_c08",
            "Z5_lags_4h_c08", "H128_4h_c08",
            "Z5_lags_0h_ind_c08", "H128_0h_ind_c08",
            "Z5_lags_4h_ind_c08", "H128_4h_ind_c08",
        ]
    }
    shhs_seed0_reps = {}
    seed_full_out = {}

    for seed_idx in (0, 1, 2):
        ts = time.time()
        print(f"  -- Extracting & fitting seed {seed_idx} --", flush=True)
        if seed_idx == 0:
            for k in range(5):
                ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
                meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
                rows_k, H_k, _, Z_k, P_k = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
                sub_k = sub.iloc[rows_k].reset_index(drop=True)
                Z5L_k = build_array_lags(sub_k, Z_k, "z5")
                shhs_seed0_reps[k] = (rows_k, H_k, Z5L_k)
                in_k = inner_folds[rows_k]
                y_k = y_shhs[rows_k]
                h4_k = H4_all[rows_k]
                ind_k = IND_all[rows_k]
                cfg_s0 = [
                    ("Z5_lags_0h_c08", Z5L_k),
                    ("H128_0h_c08", H_k),
                    ("Z5_lags_4h_c08", np.concatenate([Z5L_k, h4_k], axis=1)),
                    ("H128_4h_c08", np.concatenate([H_k, h4_k], axis=1)),
                    ("Z5_lags_0h_ind_c08", np.concatenate([Z5L_k, ind_k], axis=1)),
                    ("H128_0h_ind_c08", np.concatenate([H_k, ind_k], axis=1)),
                    ("Z5_lags_4h_ind_c08", np.concatenate([Z5L_k, h4_k, ind_k], axis=1)),
                    ("H128_4h_ind_c08", np.concatenate([H_k, h4_k, ind_k], axis=1)),
                ]
                for m in range(5):
                    tr, te = in_k != m, in_k == m
                    te_g = rows_k[te]
                    for j, (nm, Xm) in enumerate(cfg_s0):
                        clf = xgb.XGBClassifier(
                            n_estimators=200, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                            n_jobs=args.n_jobs, random_state=4026 + k * 10 + m,
                            eval_metric="logloss", tree_method="hist",
                        ).fit(Xm[tr], y_k[tr])
                        s0_col08_preds[nm][te_g] = clf.predict_proba(Xm[te])[:, 1]
            c08_pairs = {
                "H128_0h_vs_Z5L_0h_c08": ("H128_0h_c08", "Z5_lags_0h_c08"),
                "H128_4h_vs_Z5L_4h_c08": ("H128_4h_c08", "Z5_lags_4h_c08"),
                "H128_0h_ind_vs_Z5L_0h_ind_c08": ("H128_0h_ind_c08", "Z5_lags_0h_ind_c08"),
                "H128_4h_ind_vs_Z5L_4h_ind_c08": ("H128_4h_ind_c08", "Z5_lags_4h_ind_c08"),
            }
            c08_boot = run_unified_bootstrap(y_shhs, rids_shhs, s0_col08_preds, c08_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
            c08_rev = run_reversal_bootstrap(
                y_shhs, rids_shhs, s0_col08_preds,
                {
                    "unmatched_c08": ("H128_4h_c08", "Z5_lags_4h_c08", "H128_0h_c08", "Z5_lags_0h_c08"),
                    "matched_c08": ("H128_4h_ind_c08", "Z5_lags_4h_ind_c08", "H128_0h_ind_c08", "Z5_lags_0h_ind_c08"),
                },
                n_boot=args.n_boot, seed=args.seed, n_workers=16,
            )
            out["part2_seed0_shared_colsample08"] = {"models_and_pairs": c08_boot, "interactions": c08_rev}
            for pk, pv in c08_boot["pairs"].items():
                print(f"    [Seed0 c0.8] {pk:32s}: dAUC={pv['delta_auroc']:+.4f} [{pv['delta_auroc_ci95'][0]:+.4f},{pv['delta_auroc_ci95'][1]:+.4f}] p={pv['p_auroc']:.4g}", flush=True)
            for rk, rv in c08_rev.items():
                print(f"    [Seed0 c0.8] interaction {rk:16s}: {rv['reversal_magnitude']:+.4f} [{rv['ci95'][0]:+.4f},{rv['ci95'][1]:+.4f}] p={rv['p_value']:.4g}", flush=True)
        else:
            pr_s = {
                k: np.full(len(sub), np.nan, dtype=np.float64)
                for k in ["Z5L_0h_ind", "H128_0h_ind", "Z5L_4h_ind", "H128_4h_ind"]
            }
            for k in range(5):
                ckpt = args.models / "causal" / f"causal_fold{k}_seed{seed_idx}.pt"
                meta_j = args.models / "causal" / f"causal_fold{k}_seed{seed_idx}.json"
                rows_k, H_k, _, Z_k, _ = extract_same_ckpt_representations(ckpt, meta_j, X_shhs, packs_by_fold[k], device)
                sub_k = sub.iloc[rows_k].reset_index(drop=True)
                Z5L_k = build_array_lags(sub_k, Z_k, "z5")
                in_k = inner_folds[rows_k]
                y_k = y_shhs[rows_k]
                h4_k = H4_all[rows_k]
                ind_k = IND_all[rows_k]
                Xz0 = np.concatenate([Z5L_k, ind_k], axis=1)
                Xh0 = np.concatenate([H_k, ind_k], axis=1)
                Xz4 = np.concatenate([Z5L_k, h4_k, ind_k], axis=1)
                Xh4 = np.concatenate([H_k, h4_k, ind_k], axis=1)
                for m in range(5):
                    tr, te = in_k != m, in_k == m
                    te_g = rows_k[te]
                    rs = 4026 + seed_idx * 1000 + k * 10 + m
                    pr_s["Z5L_0h_ind"][te_g] = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=rs, eval_metric="logloss", tree_method="hist").fit(Xz0[tr], y_k[tr]).predict_proba(Xz0[te])[:, 1]
                    pr_s["H128_0h_ind"][te_g] = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=rs, eval_metric="logloss", tree_method="hist").fit(Xh0[tr], y_k[tr]).predict_proba(Xh0[te])[:, 1]
                    pr_s["Z5L_4h_ind"][te_g] = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=rs, eval_metric="logloss", tree_method="hist").fit(Xz4[tr], y_k[tr]).predict_proba(Xz4[te])[:, 1]
                    pr_s["H128_4h_ind"][te_g] = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=rs, eval_metric="logloss", tree_method="hist").fit(Xh4[tr], y_k[tr]).predict_proba(Xh4[te])[:, 1]
            spairs = {
                "H128_0h_ind_vs_Z5L_0h_ind": ("H128_0h_ind", "Z5L_0h_ind"),
                "H128_4h_ind_vs_Z5L_4h_ind": ("H128_4h_ind", "Z5L_4h_ind"),
            }
            sboot = run_unified_bootstrap(y_shhs, rids_shhs, pr_s, spairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
            srev = run_reversal_bootstrap(
                y_shhs, rids_shhs, pr_s,
                {"matched_lagind_interaction": ("H128_4h_ind", "Z5L_4h_ind", "H128_0h_ind", "Z5L_0h_ind")},
                n_boot=args.n_boot, seed=args.seed, n_workers=16,
            )
            seed_full_out[f"seed{seed_idx}"] = {"models_and_pairs": sboot, "interactions": srev}
            m_d = sboot["models"]
            p0 = sboot["pairs"]["H128_0h_ind_vs_Z5L_0h_ind"]
            p4 = sboot["pairs"]["H128_4h_ind_vs_Z5L_4h_ind"]
            rv = srev["matched_lagind_interaction"]
            print(
                f"    [Seed{seed_idx} matched] 0h+ind: H128={m_d['H128_0h_ind']['auroc']:.4f} vs Z5L={m_d['Z5L_0h_ind']['auroc']:.4f} (d={p0['delta_auroc']:+.4f} [{p0['delta_auroc_ci95'][0]:+.4f},{p0['delta_auroc_ci95'][1]:+.4f}]) | "
                f"+4h+ind: H128={m_d['H128_4h_ind']['auroc']:.4f} vs Z5L={m_d['Z5L_4h_ind']['auroc']:.4f} (d={p4['delta_auroc']:+.4f} [{p4['delta_auroc_ci95'][0]:+.4f},{p4['delta_auroc_ci95'][1]:+.4f}]) | "
                f"int={rv['reversal_magnitude']:+.4f} [{rv['ci95'][0]:+.4f},{rv['ci95'][1]:+.4f}]",
                flush=True,
            )
        print(f"    (Seed {seed_idx} completed in {time.time() - ts:.1f}s)", flush=True)

    out["part3_seeds12_matched_4h_and_interactions"] = seed_full_out

    # =========================================================================
    # MODULE 4: Fold-matched 200-tree 5-fold-averaged external M2h_ext check
    # =========================================================================
    print("\n=== [4/4] Fold-Matched 200-Tree 5-Fold-Averaged External M2h_ext Sensitivity ===", flush=True)
    fold_clfs_1f = []
    X_shhs_ext = sub[m2h_ext].to_numpy(dtype=np.float64)
    for k in range(5):
        m_k = outer_folds == k
        clf_1f = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            n_jobs=args.n_jobs, random_state=7026 + k,
            eval_metric="logloss", tree_method="hist",
        ).fit(X_shhs_ext[m_k], y_shhs[m_k])
        fold_clfs_1f.append(clf_1f)

    dodo_5s = pd.read_csv(args.features / "dodo_all_epochs_5scorers.csv.gz")
    valid_dodo_rids = set(dodo_5s["rid"].unique().tolist()) - {EXTRA_DODO_RID}

    base_cohorts = [
        ("dodh_all_n3", "dodh_features_64hz.csv.gz", "dodh", "npz_dodh", "rid", "rid", None),
        ("dodo_all_n3", "dodo_features_64hz.csv.gz", "dodo", "npz_dodo", "rid", "rid", valid_dodo_rids),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "npz_sleep_edf_sc", "rid", "subject_id", None),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "npz_sleep_edf_st", "rid", "subject_id", None),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "npz_anphy", "subject_id", "subject_id", None),
    ]
    ext_dfs = {}
    ext_packs_map = {}
    ext_m2h_1f_preds = {}
    ext_probe_sums = {}
    for label, feat_f, stag_p, npz_dir, ncol, scol, allow_set in base_cohorts:
        ef = pd.read_csv(args.features / feat_f)
        if allow_set is not None:
            ef = ef[ef[ncol].isin(allow_set)].copy()
        ezc = pd.read_csv(args.stagers / f"{stag_p}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if ncol not in ezc.columns and "rid" in ezc.columns:
            ezc = ezc.rename(columns={"rid": ncol})
        em = ef.merge(ezc, on=[ncol, "epoch_idx"])
        en3 = em[(em["stage"] == 3) & (em["exit_2min"].isin([0, 1]))].copy()
        if "sp_err" in en3.columns:
            en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        en3 = add_causal_backward_diffs(en3, ncol, phys_diff_cols + tuple(deep_cols))
        en3 = en3.dropna(subset=req_ext).copy().reset_index(drop=True)
        ext_dfs[label] = (en3, ncol, scol)
        X_e, span_e = load_external_npz_mem(args.features / npz_dir)
        pks_e = build_night_index_pack(X_e, span_e, en3, ncol, hist4_cols)
        ext_packs_map[label] = (X_e, pks_e, en3[hist4_cols].to_numpy(dtype=np.float64))
        Xe = en3[m2h_ext].to_numpy(dtype=np.float64)
        ext_m2h_1f_preds[label] = np.mean([c.predict_proba(Xe)[:, 1] for c in fold_clfs_1f], axis=0)
        ext_probe_sums[label] = {
            "Z5_lags_4h_XGB": np.zeros(len(en3), dtype=np.float64),
            "H128_4h_XGB": np.zeros(len(en3), dtype=np.float64),
        }

    for k in range(5):
        ckpt = args.models / "causal" / f"causal_fold{k}_seed0.pt"
        meta_j = args.models / "causal" / f"causal_fold{k}_seed0.json"
        rows_k, H_k, Z5L_k = shhs_seed0_reps[k]
        h4_k = H4_all[rows_k]
        y_k = y_shhs[rows_k]
        clf_z = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=7026 + k, eval_metric="logloss", tree_method="hist").fit(np.concatenate([Z5L_k, h4_k], axis=1), y_k)
        clf_h = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=7026 + k, eval_metric="logloss", tree_method="hist").fit(np.concatenate([H_k, h4_k], axis=1), y_k)
        for label, (X_e, pks_e, hist_e) in ext_packs_map.items():
            en3, ncol, _ = ext_dfs[label]
            r_e, H_e, _, Z_e, _ = extract_same_ckpt_representations(ckpt, meta_j, X_e, pks_e, device)
            ord_e = np.argsort(r_e)
            H_e, Z_e = H_e[ord_e], Z_e[ord_e]
            tmp_e = pd.DataFrame({"rid": en3[ncol].to_numpy(), "epoch_idx": en3["epoch_idx"].to_numpy()})
            Z5Le = build_array_lags(tmp_e, Z_e, "z5")
            ext_probe_sums[label]["Z5_lags_4h_XGB"] += clf_z.predict_proba(np.concatenate([Z5Le, hist_e], axis=1))[:, 1] / 5.0
            ext_probe_sums[label]["H128_4h_XGB"] += clf_h.predict_proba(np.concatenate([H_e, hist_e], axis=1))[:, 1] / 5.0

    foldmatch_out = {}
    fm_pairs = {
        "M2h_1f200_vs_H128_4h": ("M2h_ext_1f200_avg5", "H128_4h_XGB"),
        "M2h_1f200_vs_Z5L_4h": ("M2h_ext_1f200_avg5", "Z5_lags_4h_XGB"),
    }
    prim = [c[0] for c in base_cohorts]
    for label in prim:
        en3, _, scol = ext_dfs[label]
        ye = en3["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3[scol].to_numpy()
        pdict = {"M2h_ext_1f200_avg5": ext_m2h_1f_preds[label], **ext_probe_sums[label]}
        foldmatch_out[label] = run_unified_bootstrap(ye, ge, pdict, fm_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
    for pk in fm_pairs:
        hb = holm_adjust([foldmatch_out[c]["pairs"][pk]["p_brier"] for c in prim])
        ha = holm_adjust([foldmatch_out[c]["pairs"][pk]["p_auroc"] for c in prim])
        for i, c in enumerate(prim):
            foldmatch_out[c]["pairs"][pk]["p_brier_holm"] = hb[i]
            foldmatch_out[c]["pairs"][pk]["p_auroc_holm"] = ha[i]
    for c in prim:
        m = foldmatch_out[c]["models"]
        p1 = foldmatch_out[c]["pairs"]["M2h_1f200_vs_H128_4h"]
        p2 = foldmatch_out[c]["pairs"]["M2h_1f200_vs_Z5L_4h"]
        print(
            f"  [FoldMatch200 {c:13s}] M2h_1f200 Brier={m['M2h_ext_1f200_avg5']['brier']:.4f} (AUROC={m['M2h_ext_1f200_avg5']['auroc']:.4f}) | "
            f"vs H128 dBrier={p1['delta_brier']:+.4f} (pH={p1['p_brier_holm']:.4f}) | "
            f"vs Z5L dBrier={p2['delta_brier']:+.4f} (pH={p2['p_brier_holm']:.4f})",
            flush=True,
        )
    out["part4_fold_matched_200tree_external"] = foldmatch_out

    out_p = args.out / "multiseed_and_foldmatch_sensitivity.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[Sensitivity] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
