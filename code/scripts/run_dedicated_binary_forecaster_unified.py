#!/usr/bin/env python3
"""Unified-Seed Dedicated Binary 2-Minute N3-Exit Forecaster Evaluation.

Preloads unique SHHS-1 N3-window epochs into RAM for fast training of the exact
BinaryExitCausalNet architecture (5 folds x 2 seeds = 10 models per variant:
PSG-only and PSG + 4 matched sleep-history covariates), saves all OOF and
frozen external predictions, and evaluates under the exact same single unified
bootstrap seed (20261216, B=2,000, add-one p-value) across:
  - SHHS-1 all clean N3 (n=517,543)
  - SHHS-1 established N3 (>= 5 min elapsed, n=243,585)
  - SHHS-1 OOF operating-point analysis (consolidated false alerts/hr N3)
  - All 7 external subsets (including offset-aligned DOD-H 5/5 unanimous, n=1,922)
    with Cox calibration intercept & slope, Holm-Bonferroni p-values, and 10-bin
    reliability curves.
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
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_nested_cv_and_bootstrap_validation import add_causal_backward_diffs, eval_cv_classifier
from run_block_order_and_external_calibration import holm_adjust
from run_dedicated_neural_forecaster_and_probes import (
    BinaryExitCausalNet,
    build_night_index_pack,
    load_external_npz_mem,
    predict_packs,
    train_one_binary_forecaster,
)
from run_representation_and_verification import (
    operating_point_oof,
    reliability_curve_10bin,
    run_unified_bootstrap,
)
from train_stagers_shhs1 import CH, SPE


def compact_packs_to_ram(X_mem: np.ndarray, packs: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Copy only unique epochs referenced by packs into a contiguous RAM float16 array."""
    all_g = np.unique(np.concatenate([pk["global_ep"] for pk in packs]))
    print(f"  [RAM] Preloading {len(all_g):,} unique epochs ({len(all_g)*len(CH)*SPE*2/1e9:.2f} GB) into RAM...", flush=True)
    t0 = time.time()
    X_ram = np.empty((len(all_g), len(CH), SPE), dtype=np.float16)
    chunk = 50000
    for i in range(0, len(all_g), chunk):
        X_ram[i : i + chunk] = X_mem[all_g[i : i + chunk]]
    new_packs = []
    for pk in packs:
        npk = dict(pk)
        npk["global_ep"] = np.searchsorted(all_g, pk["global_ep"])
        new_packs.append(npk)
    print(f"  [RAM] Preload complete in {time.time() - t0:.1f}s.", flush=True)
    return X_ram, new_packs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--passes", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[UnifiedDedForecaster] Device={device}, seed={args.seed}, model_seeds={args.seeds}, passes={args.passes}", flush=True)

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

    m0 = sw_cols + hist4_cols
    m1 = m0 + ae_cols
    m2h = m1 + lin_full_cols + cplx_full_cols + phys_hist_diffs
    m2h_ext = m1 + lin_ext_cols + cplx_ext_cols + phys_hist_diffs
    m4_4hist_diffs = hist4_cols + deep_cols + deep_hist_diffs
    m6_full = m2h + deep_cols
    req_shhs = sorted(set(m6_full + deep_hist_diffs))
    req_ext = sorted(set(m2h_ext + deep_cols + deep_hist_diffs))

    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)
    ep_idx_shhs = sub["epoch_idx"].to_numpy(dtype=np.int64)

    # Preload unique SHHS-1 epochs into RAM
    meta = json.loads((args.cache / "shhs1_meta.json").read_text())
    X_shhs_mm = np.memmap(args.cache / "shhs1_X.f16", dtype=np.float16, mode="r", shape=(meta["total_epochs"], len(CH), SPE))
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs_raw = build_night_index_pack(X_shhs_mm, rid_to_span, sub, "rid", hist4_cols)
    X_shhs_ram, shhs_packs = compact_packs_to_ram(X_shhs_mm, shhs_packs_raw)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}

    # Load all 7 external cohorts into memory once
    ext_specs = [
        ("dodh_all_n3", "dodh_features_64hz.csv.gz", "dodh", "npz_dodh", "rid", "rid", False),
        ("dodh_unanimous_5of5_n3", "dodh_features_64hz.csv.gz", "dodh", "npz_dodh", "rid", "rid", True),
        ("dodo_all_n3", "dodo_features_64hz.csv.gz", "dodo", "npz_dodo", "rid", "rid", False),
        ("dodo_unanimous_5of5_n3", "dodo_features_64hz.csv.gz", "dodo", "npz_dodo", "rid", "rid", True),
        ("sleep_edf_sc", "sleep_edf_sc_features_64hz.csv.gz", "sleep_edf_sc", "npz_sleep_edf_sc", "rid", "subject_id", False),
        ("sleep_edf_st", "sleep_edf_st_features_64hz.csv.gz", "sleep_edf_st", "npz_sleep_edf_st", "rid", "subject_id", False),
        ("anphy", "anphy_epoch_features_64hz.csv.gz", "anphy", "npz_anphy", "subject_id", "subject_id", False),
    ]
    npz_cache = {}
    ext_data = {}
    for label, fn, z_pref, npz_sub, night_col, subj_col, only_unan in ext_specs:
        if npz_sub not in npz_cache:
            te0 = time.time()
            npz_cache[npz_sub] = load_external_npz_mem(args.features / npz_sub)
            print(f"  [ExtNPZ] Loaded {npz_sub} in {time.time()-te0:.1f}s", flush=True)
        X_e, spans_e = npz_cache[npz_sub]
        edf = pd.read_csv(args.features / fn)
        z = pd.read_csv(args.stagers / f"{z_pref}_zeroshot_causal.csv.gz").drop(columns=["stage_true"], errors="ignore")
        if night_col != "rid" and "rid" in z.columns:
            z = z.rename(columns={"rid": night_col})
        edf = edf.merge(z, on=[night_col, "epoch_idx"], how="left")
        en3 = edf[(edf["stage"] == 3) & (edf["exit_2min"].isin([0, 1]))].copy()
        en3 = en3[en3["sp_err"].isna() | (en3["sp_err"] <= 0.15)].copy()
        en3 = add_causal_backward_diffs(en3, night_col, phys_diff_cols + tuple(deep_cols))
        en3 = en3.dropna(subset=req_ext).copy().reset_index(drop=True)
        if only_unan and "n_agree_n3" in en3.columns:
            en3 = en3[en3["n_agree_n3"] == 5].copy().reset_index(drop=True)
        pks_e = build_night_index_pack(X_e, spans_e, en3, night_col, hist4_cols)
        ext_data[label] = (en3, X_e, pks_e, subj_col, night_col)

    # Fit matched SHHS-1 baselines (M2h_xgb, M4_4hist_diffs_xgb, N_only_xgb, Phys_single_epoch_xgb, Phys_no_exp_hist_xgb)
    tx0 = time.time()
    n_xjobs = min(8, args.n_jobs)
    oof_m2h = eval_cv_classifier(sub, m2h, "exit_2min", outer_folds, "xgb", n_xjobs)
    oof_m4d = eval_cv_classifier(sub, m4_4hist_diffs, "exit_2min", outer_folds, "xgb", n_xjobs)
    oof_nonly = eval_cv_classifier(sub, deep_cols, "exit_2min", outer_folds, "xgb", n_xjobs)
    phys_se = sw_cols + ae_cols + lin_full_cols + cplx_full_cols
    phys_noh = phys_se + phys_hist_diffs
    oof_pse = eval_cv_classifier(sub, phys_se, "exit_2min", outer_folds, "xgb", n_xjobs)
    oof_pnoh = eval_cv_classifier(sub, phys_noh, "exit_2min", outer_folds, "xgb", n_xjobs)

    # Fit frozen external XGB baselines on full SHHS-1
    clf_m2h_ext = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=n_xjobs, random_state=2026, eval_metric="logloss", tree_method="hist").fit(sub[m2h_ext].to_numpy(dtype=np.float64), y_shhs)
    clf_m4d_ext = xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=n_xjobs, random_state=2026, eval_metric="logloss", tree_method="hist").fit(sub[m4_4hist_diffs].to_numpy(dtype=np.float64), y_shhs)
    print(f"  [XGB] Baseline OOF + full fits complete in {time.time()-tx0:.1f}s", flush=True)

    # Train 5 folds x 2 seeds for both Dedicated_PSG and Dedicated_PSG_4h
    ckpt_dir = args.out.parent / "models" / "dedicated_binary"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shhs_ded_oof = {}
    ext_ded_preds = {lbl: {} for lbl in ext_data}
    meta_models = {}

    for vname, n_hist in [("Ded_PSG_only", 0), ("Ded_PSG_plus_4hist", 4)]:
        oof_p = np.zeros(len(sub), dtype=np.float64)
        oof_cnt = np.zeros(len(sub), dtype=np.float64)
        ext_sum = {lbl: np.zeros(len(ext_data[lbl][0]), dtype=np.float64) for lbl in ext_data}
        n_ext_m = 0
        temps = []
        n_params = None

        for k in range(5):
            tr_all = [pk for fk in range(5) if fk != k for pk in packs_by_fold[fk]]
            te_pks = packs_by_fold[k]
            # Strictly nested 5% inner validation split by subject (deterministic match to exp10b)
            rng_sp = np.random.default_rng(1000 + k)
            perm_tr = rng_sp.permutation(len(tr_all))
            n_val = max(1, int(round(0.05 * len(tr_all))))
            val_pks = [tr_all[i] for i in perm_tr[:n_val]]
            tr_pks = [tr_all[i] for i in perm_tr[n_val:]]

            for s in args.seeds:
                tm = time.time()
                model, h_sc, temp, info = train_one_binary_forecaster(
                    X_shhs_ram, tr_pks, val_pks, n_hist=n_hist,
                    seed=100 * k + s + (500 if n_hist > 0 else 0),
                    device=device, n_passes=args.passes, batch_nights=24,
                )
                n_params = info["n_params"]
                temps.append(temp)
                # Save checkpoint
                torch.save({"state_dict": model.state_dict(), "temp": temp, "n_hist": n_hist, "info": info}, ckpt_dir / f"{vname}_fold{k}_seed{s}.pt")

                _, p_te = predict_packs(model, X_shhs_ram, te_pks, h_sc, device, len(sub), temp=temp, batch_nights=32)
                ok = np.isfinite(p_te)
                oof_p[ok] += p_te[ok]
                oof_cnt[ok] += 1.0
                # External transfer across all 7 subsets
                for lbl, (en3, X_e, pks_e, _, _) in ext_data.items():
                    _, pe = predict_packs(model, X_e, pks_e, h_sc, device, len(en3), temp=temp, batch_nights=32)
                    ext_sum[lbl] += pe
                n_ext_m += 1
                print(f"  [{vname}] fold={k} seed={s} val_auc={info['best_inner_val_auroc']:.4f} T={temp:.3f} ({time.time()-tm:.1f}s)", flush=True)

        shhs_ded_oof[vname] = oof_p / np.maximum(oof_cnt, 1.0)
        for lbl in ext_data:
            ext_ded_preds[lbl][vname] = ext_sum[lbl] / float(n_ext_m)
        meta_models[vname] = {"n_params": n_params, "mean_temp": float(np.mean(temps)), "temps": temps}

    # Save exact OOF & external predictions for full reproducibility
    np.savez_compressed(
        args.out / "dedicated_binary_forecaster_preds.npz",
        shhs_Ded_PSG_only=shhs_ded_oof["Ded_PSG_only"],
        shhs_Ded_PSG_plus_4hist=shhs_ded_oof["Ded_PSG_plus_4hist"],
        **{f"ext_{lbl}_{vn}": ext_ded_preds[lbl][vn] for lbl in ext_data for vn in ("Ded_PSG_only", "Ded_PSG_plus_4hist")},
    )

    # 1. SHHS-1 all clean N3 unified bootstrap (seed=20261216)
    shhs_preds = {
        "N_only_xgb": oof_nonly,
        "Phys_single_epoch_xgb": oof_pse,
        "Phys_no_exp_hist_xgb": oof_pnoh,
        "M4_4hist_diffs_xgb": oof_m4d,
        "M2h_xgb": oof_m2h,
        "Ded_PSG_only": shhs_ded_oof["Ded_PSG_only"],
        "Ded_PSG_plus_4hist": shhs_ded_oof["Ded_PSG_plus_4hist"],
    }
    shhs_pairs = {
        "Ded_PSG_vs_N_only": ("Ded_PSG_only", "N_only_xgb"),
        "Ded_PSG_vs_Phys_single_epoch": ("Ded_PSG_only", "Phys_single_epoch_xgb"),
        "Phys_no_exp_hist_vs_Ded_PSG": ("Phys_no_exp_hist_xgb", "Ded_PSG_only"),
        "Ded_PSG4h_vs_M4_4hist_diffs": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "Ded_PSG4h_vs_M2h": ("Ded_PSG_plus_4hist", "M2h_xgb"),
    }
    shhs_boot = run_unified_bootstrap(y_shhs, rids_shhs, shhs_preds, shhs_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)

    # 2. SHHS-1 Established N3 (>= 5 min elapsed)
    est_mask = sub["elapsed_bout_min"].to_numpy() >= 5.0
    est_preds = {k: v[est_mask] for k, v in shhs_preds.items()}
    est_boot = run_unified_bootstrap(y_shhs[est_mask], rids_shhs[est_mask], est_preds, shhs_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)

    # 3. SHHS-1 OOF operating points for Ded_PSG_plus_4hist
    op_ded = operating_point_oof(y_shhs, shhs_ded_oof["Ded_PSG_plus_4hist"], outer_folds, rids_shhs, ep_idx_shhs)

    # 4. External transfer across ALL 7 subsets (including aligned DOD-H 5/5 n=1,922) under seed=20261216
    ext_out = {}
    ext_rel = {"shhs1_oof": {"Ded_PSG_plus_4hist": reliability_curve_10bin(y_shhs, shhs_ded_oof["Ded_PSG_plus_4hist"])}}
    ext_pairs = {
        "Ded_PSG4h_vs_M4_4hist_diffs": ("Ded_PSG_plus_4hist", "M4_4hist_diffs_xgb"),
        "M2h_ext_vs_Ded_PSG4h": ("M2h_ext_xgb", "Ded_PSG_plus_4hist"),
    }
    for lbl, (en3, _, _, subj_col, night_col) in ext_data.items():
        ye = en3["exit_2min"].to_numpy(dtype=np.int64)
        ge = en3[subj_col].to_numpy()
        p_m2h = clf_m2h_ext.predict_proba(en3[m2h_ext].to_numpy(dtype=np.float64))[:, 1]
        p_m4d = clf_m4d_ext.predict_proba(en3[m4_4hist_diffs].to_numpy(dtype=np.float64))[:, 1]
        pe_dict = {
            "M2h_ext_xgb": p_m2h,
            "M4_4hist_diffs_xgb": p_m4d,
            "Ded_PSG_only": ext_ded_preds[lbl]["Ded_PSG_only"],
            "Ded_PSG_plus_4hist": ext_ded_preds[lbl]["Ded_PSG_plus_4hist"],
        }
        b_e = run_unified_bootstrap(ye, ge, pe_dict, ext_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16)
        ext_out[lbl] = {"n_rows": int(len(en3)), "n_subjects": int(en3[subj_col].nunique()), "event_prevalence": float(ye.mean()), **b_e}
        ext_rel[lbl] = {"Ded_PSG_plus_4hist": reliability_curve_10bin(ye, ext_ded_preds[lbl]["Ded_PSG_plus_4hist"])}
        print(f"  [Ext {lbl:23s}] n={len(en3):5d} | Ded_PSG={b_e['models']['Ded_PSG_only']['auroc']:.4f} | Ded_PSG+4h={b_e['models']['Ded_PSG_plus_4hist']['auroc']:.4f} (int={b_e['models']['Ded_PSG_plus_4hist']['cal_intercept']:+.2f}, slp={b_e['models']['Ded_PSG_plus_4hist']['cal_slope']:.2f}, Br={b_e['models']['Ded_PSG_plus_4hist']['brier']:.4f}) | M2h-Ded={b_e['pairs']['M2h_ext_vs_Ded_PSG4h']['delta_auroc']:+.4f} (p={b_e['pairs']['M2h_ext_vs_Ded_PSG4h']['p_auroc']:.4f})", flush=True)

    # Holm adjustment (Primary 5 all-N3 & Secondary 2 unanimous 5/5)
    prim = ["dodh_all_n3", "dodo_all_n3", "sleep_edf_sc", "sleep_edf_st", "anphy"]
    sec = ["dodh_unanimous_5of5_n3", "dodo_unanimous_5of5_n3"]
    for pk in ext_pairs:
        hp = holm_adjust([ext_out[c]["pairs"][pk]["p_auroc"] for c in prim])
        for i, c in enumerate(prim):
            ext_out[c]["pairs"][pk]["p_auroc_holm_primary5"] = hp[i]
        hs = holm_adjust([ext_out[c]["pairs"][pk]["p_auroc"] for c in sec])
        for i, c in enumerate(sec):
            ext_out[c]["pairs"][pk]["p_auroc_holm_secondary2"] = hs[i]

    out_all = {
        "seed": args.seed,
        "n_boot": args.n_boot,
        "meta_models": meta_models,
        "shhs1_boot2000": shhs_boot,
        "established_n3_ge_5min": {
            "n_epochs": int(est_mask.sum()),
            "n_subjects": int(len(np.unique(rids_shhs[est_mask]))),
            "event_prevalence": float(y_shhs[est_mask].mean()),
            **est_boot,
        },
        "operating_points_ded_psg4h": op_ded,
        "external_transfer_boot2000": ext_out,
        "reliability_curves_10bin": ext_rel,
    }
    out_p = args.out / "dedicated_binary_forecaster_unified.json"
    out_p.write_text(json.dumps(out_all, indent=2))
    print(f"[UnifiedDedForecaster] ALL DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
