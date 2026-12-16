#!/usr/bin/env python3
"""Sensitivity Analyses:
1. SpecParam QC Selection Bias Sensitivity on SHHS-1 (evaluating M0, non-aperiodic
   physiology M2h_NoAE_AO, M4_4hist+diffs, and saved Dedicated PSG+4h checkpoints on
   the broader eligible SHHS-1 N3 population without SpecParam MAE <= 0.15 filtering,
   plus stratified evaluation on the MAE > 0.15 excluded subset).
2. Within-N3 Backward Trends vs. Bout-Boundary Resets: comparing Phys_single_epoch (19f)
   vs. Phys_no_exp_hist (34f) inside established N3 (>= 5 min elapsed, where 2-min
   backward differences never cross a bout start).
3. DOD-H Zero-Offset-Only Multi-Scorer Alignment Sensitivity (excluding the 2 nights
   that required a 60-epoch contiguous start offset).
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
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import add_causal_backward_diffs, eval_cv_classifier
from run_dedicated_neural_forecaster_and_probes import BinaryExitCausalNet, build_night_index_pack, predict_packs
from run_representation_and_verification import run_unified_bootstrap
from run_dedicated_binary_forecaster_unified import compact_packs_to_ram
from train_stagers_shhs1 import CH, SPE

OFFSET_DODH_RIDS = {
    "5bf0f969-304c-581e-949c-50c108f62846",
    "b5d5785d-87ee-5078-b9b9-aac6abd4d8de",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SensitivityChecks] Device={device}, seed={args.seed}, n_boot={args.n_boot}", flush=True)

    sw_cols = ["delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "log_cum_swa", "cum_n3_min_sofar"]
    lin_full_cols = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth", "sef95"]
    cplx_full_cols = ["lzc", "pe", "se", "hjorth_mob", "hjorth_comp"]
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_epistemic_jsd", "causal_n3_n2_logodds"]
    no_ae_diff_cols = ("delta_rel", "sw_occupancy", "beta_rel", "lzc")
    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")

    m0 = sw_cols + hist4_cols
    m2h_no_ae = m0 + lin_full_cols + cplx_full_cols + [f"{c}_diff_{k}ep" for c in no_ae_diff_cols for k in (1, 2, 4)]
    m4_4hist_diffs = hist4_cols + deep_cols + [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]
    req_broad = sorted(set(m2h_no_ae + m4_4hist_diffs))

    # =========================================================================
    # 1. SpecParam QC Selection Sensitivity on SHHS-1 (Broader Eligible N3)
    # =========================================================================
    print("\n=== [1] SpecParam QC Selection Sensitivity on SHHS-1 ===", flush=True)
    shhs = load_shhs1_merged(args.features, args.stagers)
    n3_all = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3_all = add_causal_backward_diffs(n3_all, "rid", no_ae_diff_cols + tuple(deep_cols))
    broad = n3_all.dropna(subset=req_broad).copy().reset_index(drop=True)
    is_sp_clean = (broad["sp_err"].isna() | (broad["sp_err"] <= 0.15)).to_numpy()
    print(f"  Broader eligible SHHS-1 N3: n={len(broad):,} (sp_clean={is_sp_clean.sum():,}, sp_excl={(~is_sp_clean).sum():,})", flush=True)

    y_b = broad["exit_2min"].to_numpy(dtype=np.int64)
    rids_b = broad["rid"].to_numpy()
    folds_b = broad["fold"].to_numpy(dtype=np.int64)

    oof_m0 = eval_cv_classifier(broad, m0, "exit_2min", folds_b, "xgb", args.n_jobs)
    oof_m2_noae = eval_cv_classifier(broad, m2h_no_ae, "exit_2min", folds_b, "xgb", args.n_jobs)
    oof_m4d = eval_cv_classifier(broad, m4_4hist_diffs, "exit_2min", folds_b, "xgb", args.n_jobs)
    print(f"  [Broad XGB] M0={roc_auc_score(y_b, oof_m0):.4f} | M2h_NoAE={roc_auc_score(y_b, oof_m2_noae):.4f} | M4_4h+d={roc_auc_score(y_b, oof_m4d):.4f}", flush=True)

    # Evaluate saved Dedicated PSG+4h checkpoints (trained on SpecParam-clean folds) on ALL broader eligible N3
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs_mm = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    broad_packs_raw = build_night_index_pack(X_shhs_mm, rid_to_span, broad, "rid", hist4_cols)
    X_ram, broad_packs = compact_packs_to_ram(X_shhs_mm, broad_packs_raw)

    # Reconstruct exact fold-specific hist4 scalers from the SpecParam-clean training folds
    sp_clean_df = broad[is_sp_clean].copy()
    packs_by_fold = {k: [pk for pk in broad_packs if pk["fold"] == k] for k in range(5)}

    oof_ded = np.zeros(len(broad), dtype=np.float64)
    oof_ded_cnt = np.zeros(len(broad), dtype=np.float64)
    ckpt_dir = args.models / "dedicated_binary"
    for k in range(5):
        tr_clean = sp_clean_df[sp_clean_df["fold"] != k]
        # Match exact 95% inner train split used in exp11b
        tr_rids = sorted(tr_clean["rid"].unique())
        rng_sp = np.random.default_rng(1000 + k)
        perm_n = rng_sp.permutation(len(tr_rids))
        n_val = max(50, int(round(0.05 * len(tr_rids))))
        tr_rid_set = set(tr_rids[i] for i in perm_n[n_val:])
        H_tr = tr_clean[tr_clean["rid"].isin(tr_rid_set)][hist4_cols].to_numpy(dtype=np.float64)
        h_sc = StandardScaler().fit(H_tr)

        for s in (0, 1):
            ck = torch.load(ckpt_dir / f"Ded_PSG_plus_4hist_fold{k}_seed{s}.pt", map_location=device, weights_only=False)
            model = BinaryExitCausalNet(n_hist=4).to(device)
            model.load_state_dict(ck["state_dict"])
            temp = float(ck["temp"])
            _, p_te = predict_packs(model, X_ram, packs_by_fold[k], h_sc, device, len(broad), temp=temp, batch_nights=32)
            ok = np.isfinite(p_te)
            oof_ded[ok] += p_te[ok]
            oof_ded_cnt[ok] += 1.0
    oof_ded = oof_ded / np.maximum(oof_ded_cnt, 1.0)
    print(f"  [Broad Ded_PSG+4h] all={roc_auc_score(y_b, oof_ded):.4f} | clean={roc_auc_score(y_b[is_sp_clean], oof_ded[is_sp_clean]):.4f} | excl={roc_auc_score(y_b[~is_sp_clean], oof_ded[~is_sp_clean]):.4f}", flush=True)

    broad_preds = {
        "M0_xgb": oof_m0,
        "M2h_NoAE_xgb": oof_m2_noae,
        "M4_4hist_diffs_xgb": oof_m4d,
        "Ded_PSG_plus_4hist": oof_ded,
    }
    broad_pairs = {
        "M2h_NoAE_vs_M0": ("M2h_NoAE_xgb", "M0_xgb"),
        "M2h_NoAE_vs_M4_4h+d": ("M2h_NoAE_xgb", "M4_4hist_diffs_xgb"),
        "Ded_vs_M4_4h+d": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "Ded_vs_M2h_NoAE": ("Ded_PSG_plus_4hist", "M2h_NoAE_xgb"),
    }
    boot_broad_all = run_unified_bootstrap(y_b, rids_b, broad_preds, broad_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
    boot_broad_excl = run_unified_bootstrap(
        y_b[~is_sp_clean], rids_b[~is_sp_clean],
        {k: v[~is_sp_clean] for k, v in broad_preds.items()},
        broad_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )

    # =========================================================================
    # 2. Established N3 (>= 5 min): Isolate Pure Within-N3 Trends vs Resets
    # =========================================================================
    print("\n=== [2] Established N3 (>= 5 min): Phys_single_epoch vs Phys_no_exp_hist ===", flush=True)
    n3_sp = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3_sp = n3_sp[n3_sp["sp_err"].isna() | (n3_sp["sp_err"] <= 0.15)].copy()
    n3_sp = add_causal_backward_diffs(n3_sp, "rid", phys_diff_cols + tuple(deep_cols))
    phys_single = sw_cols + ["ae", "ao"] + lin_full_cols + cplx_full_cols
    phys_no_exp = phys_single + [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    req_full = sorted(set(phys_no_exp + hist4_cols + deep_cols + [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]))
    sub = n3_sp.dropna(subset=req_full).copy().reset_index(drop=True)
    y_s = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_s = sub["rid"].to_numpy()
    folds_s = sub["fold"].to_numpy(dtype=np.int64)
    oof_pse = eval_cv_classifier(sub, phys_single, "exit_2min", folds_s, "xgb", args.n_jobs)
    oof_pno = eval_cv_classifier(sub, phys_no_exp, "exit_2min", folds_s, "xgb", args.n_jobs)

    est_m = sub["elapsed_bout_min"].to_numpy() >= 5.0
    # Verify fraction of exact zero-reset lag rows in all N3 vs established N3
    zero_4ep_all = float(np.mean(sub["delta_rel_diff_4ep"].to_numpy() == 0.0))
    zero_4ep_est = float(np.mean(sub.loc[est_m, "delta_rel_diff_4ep"].to_numpy() == 0.0))
    boot_est_lags = run_unified_bootstrap(
        y_s[est_m], rids_s[est_m],
        {"Phys_single_epoch_xgb": oof_pse[est_m], "Phys_no_exp_hist_xgb": oof_pno[est_m]},
        {"Phys_no_exp_hist_vs_Phys_single_epoch": ("Phys_no_exp_hist_xgb", "Phys_single_epoch_xgb")},
        n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    print(
        f"  Zero diff_4ep fraction: all N3={zero_4ep_all:.4f}, est N3={zero_4ep_est:.4f} | "
        f"Est N3 Phys_single={boot_est_lags['models']['Phys_single_epoch_xgb']['auroc']:.4f} vs "
        f"Phys_no_exp={boot_est_lags['models']['Phys_no_exp_hist_xgb']['auroc']:.4f} "
        f"(dAUC={boot_est_lags['pairs']['Phys_no_exp_hist_vs_Phys_single_epoch']['delta_auroc']:+.4f}, "
        f"p={boot_est_lags['pairs']['Phys_no_exp_hist_vs_Phys_single_epoch']['p_auroc']:.4g})",
        flush=True,
    )

    # =========================================================================
    # 3. DOD-H Zero-Offset-Only (23 nights) Multi-Scorer Alignment Sensitivity
    # =========================================================================
    print("\n=== [3] DOD-H Zero-Offset-Only (23 Nights) Alignment Sensitivity ===", flush=True)
    dh_sc = pd.read_csv(args.features / "dodh_all_epochs_5scorers.csv.gz")
    dh_zc = pd.read_csv(args.stagers / "dodh_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
    dh_zb = pd.read_csv(args.stagers / "dodh_zeroshot_bidir.csv.gz").drop(columns=["stage_true"], errors="ignore")
    dh_m = dh_sc.merge(dh_zc, on=["rid", "epoch_idx"]).merge(dh_zb, on=["rid", "epoch_idx"])
    dh_n3_all = dh_m[(dh_m["consensus_stage"] == 3) & (dh_m["n_scorers_valid"] == 5)].copy()
    dh_n3_off0 = dh_n3_all[~dh_n3_all["rid"].isin(OFFSET_DODH_RIDS)].copy()

    def split_metrics(df_x: pd.DataFrame) -> dict:
        y_sp = (df_x["n_agree_n3"] < 5).astype(int).to_numpy()
        return {
            "n_nights": int(df_x["rid"].nunique()),
            "n_consensus_n3": int(len(df_x)),
            "n_unanimous_5of5": int((df_x["n_agree_n3"] == 5).sum()),
            "causal_split_auroc": float(roc_auc_score(y_sp, df_x["causal_entropy"])),
            "causal_spearman_rho": float(stats.spearmanr(df_x["causal_p_n3"], df_x["p_human_n3"]).statistic),
            "bidir_split_auroc": float(roc_auc_score(y_sp, df_x["bidir_entropy"])),
            "bidir_spearman_rho": float(stats.spearmanr(df_x["bidir_p_n3"], df_x["p_human_n3"]).statistic),
        }

    dodh_split_all = split_metrics(dh_n3_all)
    dodh_split_off0 = split_metrics(dh_n3_off0)
    print("  DOD-H split-N3 (all 25):", dodh_split_all, flush=True)
    print("  DOD-H split-N3 (23 offset-0):", dodh_split_off0, flush=True)

    # Frozen transfer on DOD-H All N3 & DOD-H 5/5 excluding the 2 offset-aligned nights
    dh_feat = pd.read_csv(args.features / "dodh_features_64hz.csv.gz")
    dh_feat = dh_feat.merge(dh_zc, on=["rid", "epoch_idx"])
    dh_feat = dh_feat[(dh_feat["stage"] == 3) & (dh_feat["exit_2min"].isin([0, 1]))].copy()
    dh_feat = dh_feat[dh_feat["sp_err"].isna() | (dh_feat["sp_err"] <= 0.15)].copy()
    dh_feat = add_causal_backward_diffs(dh_feat, "rid", phys_diff_cols + tuple(deep_cols))
    dh_feat["spectral_ratio_depth"] = dh_feat["delta_rel"] / (dh_feat["beta_rel"] + dh_feat["theta_rel"] + 1e-6)
    lin_ext = ["so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel", "spectral_ratio_depth"]
    cplx_ext = ["lzc", "pe", "se"]
    m2h_ext = sw_cols + hist4_cols + ["ae", "ao"] + lin_ext + cplx_ext + [f"{c}_diff_{k}ep" for c in phys_diff_cols for k in (1, 2, 4)]
    req_ext = sorted(set(m2h_ext + deep_cols + [f"{c}_diff_{k}ep" for c in deep_cols for k in (1, 2, 4)]))
    dh_clean = dh_feat.dropna(subset=req_ext).copy().reset_index(drop=True)
    dh_55 = dh_clean[(dh_clean["n_scorers_valid"] == 5) & (dh_clean["n_agree_n3"] == 5)].copy().reset_index(drop=True)

    ded_npz = np.load(args.results / "dedicated_binary_forecaster_preds.npz")
    p_ded_all = ded_npz["ext_dodh_all_n3_Ded_PSG_plus_4hist"]
    p_ded_55 = ded_npz["ext_dodh_unanimous_5of5_n3_Ded_PSG_plus_4hist"]

    # Refit frozen M2h_ext and M4_4h+d on SHHS-1 exactly as in exp11b
    import xgboost as xgb
    sub["spectral_ratio_depth"] = sub["delta_rel"] / (sub["beta_rel"] + sub["theta_rel"] + 1e-6)
    clf_m2h = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=42, eval_metric="logloss", tree_method="hist").fit(sub[m2h_ext].to_numpy(dtype=np.float64), y_s)
    clf_m4d = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=42, eval_metric="logloss", tree_method="hist").fit(sub[m4_4hist_diffs].to_numpy(dtype=np.float64), y_s)

    m_off0_all = ~dh_clean["rid"].isin(OFFSET_DODH_RIDS).to_numpy()
    m_off0_55 = ~dh_55["rid"].isin(OFFSET_DODH_RIDS).to_numpy()
    ext_pairs = {
        "M2h_vs_M4_4h+d": ("M2h_ext_xgb", "M4_4hist_diffs_xgb"),
        "Ded_vs_M4_4h+d": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "M2h_vs_Ded": ("M2h_ext_xgb", "Ded_PSG_plus_4hist"),
    }
    b_dh_all_off0 = run_unified_bootstrap(
        dh_clean.loc[m_off0_all, "exit_2min"].to_numpy(dtype=np.int64),
        dh_clean.loc[m_off0_all, "rid"].to_numpy(),
        {
            "M2h_ext_xgb": clf_m2h.predict_proba(dh_clean.loc[m_off0_all, m2h_ext].to_numpy(dtype=np.float64))[:, 1],
            "M4_4hist_diffs_xgb": clf_m4d.predict_proba(dh_clean.loc[m_off0_all, m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1],
            "Ded_PSG_plus_4hist": p_ded_all[m_off0_all],
        },
        ext_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    b_dh_55_off0 = run_unified_bootstrap(
        dh_55.loc[m_off0_55, "exit_2min"].to_numpy(dtype=np.int64),
        dh_55.loc[m_off0_55, "rid"].to_numpy(),
        {
            "M2h_ext_xgb": clf_m2h.predict_proba(dh_55.loc[m_off0_55, m2h_ext].to_numpy(dtype=np.float64))[:, 1],
            "M4_4hist_diffs_xgb": clf_m4d.predict_proba(dh_55.loc[m_off0_55, m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1],
            "Ded_PSG_plus_4hist": p_ded_55[m_off0_55],
        },
        ext_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16,
    )
    print(f"  DOD-H All (offset-0 only, n={m_off0_all.sum()}): M4={b_dh_all_off0['models']['M4_4hist_diffs_xgb']['auroc']:.4f} | M2h={b_dh_all_off0['models']['M2h_ext_xgb']['auroc']:.4f} | Ded={b_dh_all_off0['models']['Ded_PSG_plus_4hist']['auroc']:.4f}", flush=True)
    print(f"  DOD-H 5/5 (offset-0 only, n={m_off0_55.sum()}): M4={b_dh_55_off0['models']['M4_4hist_diffs_xgb']['auroc']:.4f} | M2h={b_dh_55_off0['models']['M2h_ext_xgb']['auroc']:.4f} | Ded={b_dh_55_off0['models']['Ded_PSG_plus_4hist']['auroc']:.4f}", flush=True)

    out = {
        "seed": args.seed,
        "n_boot": args.n_boot,
        "specparam_selection_sensitivity": {
            "n_broad_total": int(len(broad)),
            "n_broad_nights": int(broad["rid"].nunique()),
            "broad_exit_prevalence": float(y_b.mean()),
            "n_sp_clean": int(is_sp_clean.sum()),
            "n_sp_excluded": int((~is_sp_clean).sum()),
            "sp_excluded_exit_prevalence": float(y_b[~is_sp_clean].mean()),
            "broad_all_boot2000": boot_broad_all,
            "sp_excluded_only_boot2000": boot_broad_excl,
        },
        "established_n3_lags_isolation": {
            "zero_diff4_frac_all_n3": zero_4ep_all,
            "zero_diff4_frac_est_n3": zero_4ep_est,
            "est_n3_boot2000": boot_est_lags,
        },
        "dodh_zero_offset_sensitivity": {
            "split_n3_all25": dodh_split_all,
            "split_n3_offset0_only": dodh_split_off0,
            "transfer_all_n3_offset0_only": {
                "n_rows": int(m_off0_all.sum()),
                "n_subjects": int(dh_clean.loc[m_off0_all, "rid"].nunique()),
                **b_dh_all_off0,
            },
            "transfer_5of5_offset0_only": {
                "n_rows": int(m_off0_55.sum()),
                "n_subjects": int(dh_55.loc[m_off0_55, "rid"].nunique()),
                **b_dh_55_off0,
            },
        },
    }
    out_p = args.results / "sensitivity_checks.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[SensitivityChecks] DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
