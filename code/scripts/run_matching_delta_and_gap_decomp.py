#!/usr/bin/env python3
"""Direct paired bootstrap CIs for matching-induced shifts (Delta_matching) across
all three training seeds (0h and +4h) and bout-start vs. quality-control-gap
decomposition on canonical SHHS-1 N3 epochs.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_conditional_exit_hazard import load_shhs1_merged
from run_dedicated_neural_forecaster_and_probes import build_night_index_pack
from run_nested_cv_and_bootstrap_validation import (
    add_causal_backward_diffs,
    eval_cv_classifier,
)
from run_precision_revision_suite import (
    compute_exact_lag_availability,
    run_reversal_bootstrap,
)
from run_representation_and_verification import (
    build_array_lags,
    extract_same_ckpt_representations,
    run_unified_bootstrap,
)
from train_stagers_shhs1 import CH, SPE


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run 3-seed direct matching-shift bootstrap and bout-start vs. QC-gap decomposition on SHHS-1."
    )
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--n-jobs", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[matching-decomp] Device: {device}", flush=True)

    shhs = load_shhs1_merged(args.features, args.stagers)
    n3 = shhs[(shhs["stage"] == 3) & (shhs["exit_2min"].isin([0, 1]))].copy()
    n3 = n3[n3["sp_err"].isna() | (n3["sp_err"] <= 0.15)].copy()
    n3 = compute_exact_lag_availability(n3, "rid")

    phys_diff_cols = ("ae", "delta_rel", "sw_occupancy", "beta_rel", "lzc")
    deep_cols = ["causal_p_n3", "causal_entropy", "causal_jsd", "causal_n3_n2_logodds"]
    hist4_cols = ["tso_min", "elapsed_bout_min", "cum_n3_min_sofar", "log_cum_swa"]
    n3 = add_causal_backward_diffs(n3, "rid", phys_diff_cols + tuple(deep_cols))

    req_shhs = [
        "delta_rel", "sw_density", "sw_occupancy", "sw_amp_p90", "sw_slope_mean",
        "tso_min", "elapsed_bout_min", "cum_n3_min_sofar", "log_cum_swa",
        "ae", "ao", "so_rel", "theta_rel", "alpha_rel", "sigma_rel", "beta_rel",
        "sef95", "spectral_ratio", "lzc", "pe", "se", "hjorth_mob", "hjorth_comp",
    ] + deep_cols
    req_shhs = [c for c in req_shhs if c in n3.columns]
    sub = n3.dropna(subset=req_shhs).copy().reset_index(drop=True)
    y_shhs = sub["exit_2min"].to_numpy(dtype=np.int64)
    rids_shhs = sub["rid"].to_numpy()
    outer_folds = sub["fold"].to_numpy(dtype=np.int64)

    inner_folds = np.full(len(sub), -1, dtype=np.int64)
    for k in range(5):
        m_k = outer_folds == k
        u_rids = sorted(sub.loc[m_k, "rid"].unique())
        rmap = {r: idx % 5 for idx, r in enumerate(u_rids)}
        inner_folds[m_k] = sub.loc[m_k, "rid"].map(rmap).to_numpy(dtype=np.int64)

    print(
        f"[matching-decomp] Canonical SHHS-1: n={len(sub)}, nights={sub['rid'].nunique()} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    min_el_ok4 = float(sub.loc[sub["ok_lag4"] == 1, "elapsed_bout_min"].min())
    is_unint = (sub["ok_lag4"] == 1).to_numpy()
    is_bout_start = ((sub["ok_lag4"] == 0) & (sub["elapsed_bout_min"] < min_el_ok4)).to_numpy()
    is_qc_gap_only = ((sub["ok_lag4"] == 0) & (sub["elapsed_bout_min"] >= min_el_ok4)).to_numpy()
    assert int(is_unint.sum() + is_bout_start.sum() + is_qc_gap_only.sum()) == len(sub)

    cat_summary = {}
    for cname, mask in [
        ("bout_start_unavailable", is_bout_start),
        ("qc_gap_only_unavailable", is_qc_gap_only),
        ("uninterrupted_4epoch_history", is_unint),
    ]:
        n_c = int(mask.sum())
        r_c = float(y_shhs[mask].mean())
        cat_summary[cname] = {
            "n_epochs": n_c,
            "pct": float(100.0 * n_c / len(sub)),
            "exit_2min_rate": r_c,
        }
        print(
            f"  {cname:30s}: n={n_c:6d} ({100.0*n_c/len(sub):5.2f}%), exit_rate={r_c:.4f}",
            flush=True,
        )

    ind_cols = ["ok_lag1", "ok_lag2", "ok_lag4"]
    non_bout_mask = (sub["elapsed_bout_min"] >= min_el_ok4).to_numpy()
    est_mask = (sub["elapsed_bout_min"] >= 5.0).to_numpy()

    def eval_lag_only_subset(mask: np.ndarray, label: str) -> dict:
        s_df = sub.loc[mask].reset_index(drop=True)
        f_s = s_df["fold"].to_numpy(dtype=np.int64)
        y_s = s_df["exit_2min"].to_numpy(dtype=np.int64)
        g_s = s_df["rid"].to_numpy()
        p_lr = eval_cv_classifier(s_df, ind_cols, "exit_2min", f_s, kind="logreg", n_jobs=args.n_jobs)
        p_xgb = eval_cv_classifier(s_df, ind_cols, "exit_2min", f_s, kind="xgb", n_jobs=args.n_jobs)
        b = run_unified_bootstrap(
            y_s,
            g_s,
            {"LagInd_lr": p_lr, "LagInd_xgb": p_xgb},
            {"xgb_vs_lr": ("LagInd_xgb", "LagInd_lr")},
            n_boot=args.n_boot,
            seed=args.seed,
            n_workers=16,
        )
        pat = s_df[ind_cols].value_counts().sort_index()
        pats = {}
        for k, v in pat.items():
            pm = (s_df["ok_lag1"] == k[0]) & (s_df["ok_lag2"] == k[1]) & (s_df["ok_lag4"] == k[2])
            pats[str(tuple(int(x) for x in k))] = {
                "n_epochs": int(v),
                "pct": float(100.0 * v / len(s_df)),
                "exit_2min_rate": float(s_df.loc[pm, "exit_2min"].mean()),
            }
        print(
            f"  [{label}] n={len(s_df)}, nights={s_df['rid'].nunique()}, prev={y_s.mean():.4f} | "
            f"XGB AUROC={b['models']['LagInd_xgb']['auroc']:.4f} "
            f"[{b['models']['LagInd_xgb']['auroc_ci95'][0]:.4f},{b['models']['LagInd_xgb']['auroc_ci95'][1]:.4f}] "
            f"LR AUROC={b['models']['LagInd_lr']['auroc']:.4f}",
            flush=True,
        )
        return {
            "n_epochs": int(len(s_df)),
            "n_nights": int(s_df["rid"].nunique()),
            "exit_2min_rate": float(y_s.mean()),
            "patterns": pats,
            "models": b["models"],
        }

    non_bout_lag_res = eval_lag_only_subset(non_bout_mask, f"non_bout_start (elapsed>={min_el_ok4}m)")
    est_lag_res = eval_lag_only_subset(est_mask, "established_N3 (elapsed>=5.0m)")

    meta = json.loads((args.cache / "shhs1_meta.json").read_text(encoding="utf-8"))
    X_shhs = np.memmap(
        args.cache / "shhs1_X.f16",
        dtype=np.float16,
        mode="r",
        shape=(meta["total_epochs"], len(CH), SPE),
    )
    rid_to_span = {r: (o, ln, s) for r, o, ln, s in zip(meta["rids"], meta["offs"], meta["lens"], meta["starts"])}
    shhs_packs = build_night_index_pack(X_shhs, rid_to_span, sub, "rid", hist4_cols)
    packs_by_fold = {k: [pk for pk in shhs_packs if pk["fold"] == k] for k in range(5)}

    H4_all = sub[hist4_cols].to_numpy(dtype=np.float64)
    IND_all = sub[ind_cols].to_numpy(dtype=np.float64)

    delta_matching_out = {}
    seed0_nonbout_out = {}

    for seed_idx in (0, 1, 2):
        ts = time.time()
        pr = {
            nm: np.full(len(sub), np.nan, dtype=np.float64)
            for nm in [
                "Z5L_0h", "H128_0h",
                "Z5L_0h_ind", "H128_0h_ind",
                "Z5L_4h", "H128_4h",
                "Z5L_4h_ind", "H128_4h_ind",
            ]
        }
        pr_nb_refit = (
            {
                nm: np.full(int(non_bout_mask.sum()), np.nan, dtype=np.float64)
                for nm in ["Z5L_0h", "H128_0h", "Z5L_0h_ind", "H128_0h_ind"]
            }
            if seed_idx == 0
            else None
        )
        nb_global_to_local = np.full(len(sub), -1, dtype=np.int64)
        nb_global_to_local[non_bout_mask] = np.arange(int(non_bout_mask.sum()), dtype=np.int64)

        for k in range(5):
            ckpt = args.models / "causal" / f"causal_fold{k}_seed{seed_idx}.pt"
            meta_j = args.models / "causal" / f"causal_fold{k}_seed{seed_idx}.json"
            rows_k, H_k, _, Z_k, _ = extract_same_ckpt_representations(
                ckpt, meta_j, X_shhs, packs_by_fold[k], device
            )
            sub_k = sub.iloc[rows_k].reset_index(drop=True)
            Z5L_k = build_array_lags(sub_k, Z_k, "z5")
            in_k = inner_folds[rows_k]
            y_k = y_shhs[rows_k]
            h4_k = H4_all[rows_k]
            ind_k = IND_all[rows_k]

            cfg = [
                ("Z5L_0h", Z5L_k, 0.8),
                ("H128_0h", H_k, 0.5),
                ("Z5L_0h_ind", np.concatenate([Z5L_k, ind_k], axis=1), 0.8),
                ("H128_0h_ind", np.concatenate([H_k, ind_k], axis=1), 0.5),
                ("Z5L_4h", np.concatenate([Z5L_k, h4_k], axis=1), 0.8),
                ("H128_4h", np.concatenate([H_k, h4_k], axis=1), 0.5),
                ("Z5L_4h_ind", np.concatenate([Z5L_k, h4_k, ind_k], axis=1), 0.8),
                ("H128_4h_ind", np.concatenate([H_k, h4_k, ind_k], axis=1), 0.5),
            ]
            for m in range(5):
                tr, te = in_k != m, in_k == m
                te_g = rows_k[te]
                rs = 4026 + seed_idx * 1000 + k * 10 + m
                for nm, Xm, cs in cfg:
                    clf = xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=cs,
                        reg_lambda=2.0,
                        n_jobs=args.n_jobs,
                        random_state=rs,
                        eval_metric="logloss",
                        tree_method="hist",
                    ).fit(Xm[tr], y_k[tr])
                    pr[nm][te_g] = clf.predict_proba(Xm[te])[:, 1]

                if seed_idx == 0 and pr_nb_refit is not None:
                    nb_k = non_bout_mask[rows_k]
                    tr_nb = tr & nb_k
                    te_nb = te & nb_k
                    te_nb_loc = nb_global_to_local[rows_k[te_nb]]
                    for nm, Xm, cs in cfg[:4]:
                        clf_nb = xgb.XGBClassifier(
                            n_estimators=200,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=cs,
                            reg_lambda=2.0,
                            n_jobs=args.n_jobs,
                            random_state=rs,
                            eval_metric="logloss",
                            tree_method="hist",
                        ).fit(Xm[tr_nb], y_k[tr_nb])
                        pr_nb_refit[nm][te_nb_loc] = clf_nb.predict_proba(Xm[te_nb])[:, 1]

        pairs = {
            "unmatched_0h": ("H128_0h", "Z5L_0h"),
            "matched_0h": ("H128_0h_ind", "Z5L_0h_ind"),
            "unmatched_4h": ("H128_4h", "Z5L_4h"),
            "matched_4h": ("H128_4h_ind", "Z5L_4h_ind"),
        }
        sboot = run_unified_bootstrap(
            y_shhs, rids_shhs, pr, pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
        )
        srev = run_reversal_bootstrap(
            y_shhs,
            rids_shhs,
            pr,
            {
                "delta_matching_0h": ("H128_0h_ind", "Z5L_0h_ind", "H128_0h", "Z5L_0h"),
                "delta_matching_4h": ("H128_4h_ind", "Z5L_4h_ind", "H128_4h", "Z5L_4h"),
                "signed_history_int_unmatched": ("H128_4h", "Z5L_4h", "H128_0h", "Z5L_0h"),
                "signed_history_int_matched": ("H128_4h_ind", "Z5L_4h_ind", "H128_0h_ind", "Z5L_0h_ind"),
            },
            n_boot=args.n_boot,
            seed=args.seed,
            n_workers=16,
        )
        delta_matching_out[f"seed{seed_idx}"] = {
            "models": {k: {"auroc": v["auroc"], "auroc_ci95": v["auroc_ci95"]} for k, v in sboot["models"].items()},
            "pairs": {
                k: {"delta_auroc": v["delta_auroc"], "ci95": v["delta_auroc_ci95"], "p": v["p_auroc"]}
                for k, v in sboot["pairs"].items()
            },
            "delta_matching_and_interactions": srev,
        }
        dm0 = srev["delta_matching_0h"]
        dm4 = srev["delta_matching_4h"]
        print(
            f"  [Seed {seed_idx}] 0h Delta_matching={dm0['reversal_magnitude']:+.4f} "
            f"[{dm0['ci95'][0]:+.4f},{dm0['ci95'][1]:+.4f}] p={dm0['p_value']:.4g} | "
            f"+4h Delta_matching={dm4['reversal_magnitude']:+.4f} "
            f"[{dm4['ci95'][0]:+.4f},{dm4['ci95'][1]:+.4f}] p={dm4['p_value']:.4g} ({time.time()-ts:.1f}s)",
            flush=True,
        )

        if seed_idx == 0 and pr_nb_refit is not None:
            y_nb = y_shhs[non_bout_mask]
            g_nb = rids_shhs[non_bout_mask]
            pr_nb_sub = {k: pr[k][non_bout_mask] for k in ["Z5L_0h", "H128_0h", "Z5L_0h_ind", "H128_0h_ind"]}
            nb_pairs = {"unmatched_0h": ("H128_0h", "Z5L_0h"), "matched_0h": ("H128_0h_ind", "Z5L_0h_ind")}
            nb_sub_boot = run_unified_bootstrap(
                y_nb, g_nb, pr_nb_sub, nb_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
            )
            nb_sub_rev = run_reversal_bootstrap(
                y_nb,
                g_nb,
                pr_nb_sub,
                {"delta_matching_0h": ("H128_0h_ind", "Z5L_0h_ind", "H128_0h", "Z5L_0h")},
                n_boot=args.n_boot,
                seed=args.seed,
                n_workers=16,
            )
            nb_ref_boot = run_unified_bootstrap(
                y_nb, g_nb, pr_nb_refit, nb_pairs, n_boot=args.n_boot, seed=args.seed, n_workers=16
            )
            nb_ref_rev = run_reversal_bootstrap(
                y_nb,
                g_nb,
                pr_nb_refit,
                {"delta_matching_0h": ("H128_0h_ind", "Z5L_0h_ind", "H128_0h", "Z5L_0h")},
                n_boot=args.n_boot,
                seed=args.seed,
                n_workers=16,
            )
            seed0_nonbout_out = {
                "n_epochs": int(non_bout_mask.sum()),
                "n_nights": int(pd.Series(g_nb).nunique()),
                "exit_2min_rate": float(y_nb.mean()),
                "subset_of_full_oof": {
                    "models": {
                        k: {"auroc": v["auroc"], "auroc_ci95": v["auroc_ci95"]}
                        for k, v in nb_sub_boot["models"].items()
                    },
                    "pairs": {
                        k: {"delta_auroc": v["delta_auroc"], "ci95": v["delta_auroc_ci95"], "p": v["p_auroc"]}
                        for k, v in nb_sub_boot["pairs"].items()
                    },
                    "delta_matching_0h": nb_sub_rev["delta_matching_0h"],
                },
                "refitted_within_non_bout_start": {
                    "models": {
                        k: {"auroc": v["auroc"], "auroc_ci95": v["auroc_ci95"]}
                        for k, v in nb_ref_boot["models"].items()
                    },
                    "pairs": {
                        k: {"delta_auroc": v["delta_auroc"], "ci95": v["delta_auroc_ci95"], "p": v["p_auroc"]}
                        for k, v in nb_ref_boot["pairs"].items()
                    },
                    "delta_matching_0h": nb_ref_rev["delta_matching_0h"],
                },
            }

    out_obj = {
        "experiment": "matching_delta_and_gap_decomp",
        "cohort": "SHHS-1 canonical complete-case N3",
        "n_epochs": int(len(sub)),
        "n_nights": int(sub["rid"].nunique()),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "min_elapsed_bout_min_for_ok_lag4": min_el_ok4,
        "part_a_bout_start_vs_qc_gap": {
            "category_summary": cat_summary,
            "standalone_lag_non_bout_start": non_bout_lag_res,
            "standalone_lag_established_n3": est_lag_res,
            "seed0_non_bout_start_probing": seed0_nonbout_out,
        },
        "part_b_3seed_delta_matching": delta_matching_out,
    }
    out_path = args.out / "matching_delta_and_gap_decomp.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[matching-decomp] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
