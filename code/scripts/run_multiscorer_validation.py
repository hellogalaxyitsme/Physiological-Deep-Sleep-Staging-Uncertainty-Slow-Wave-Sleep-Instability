#!/usr/bin/env python3
"""Experiment 2: External Multi-Scorer Human Validation on DOD-H (N=25, 5 human scorers).

Tests:
1. Zero-shot SHHS-1 Bidirectional & Strictly Causal deep-ensemble agreement with 5-scorer
   human consensus and calibration against actual human inter-scorer entropy H_human.
2. Detection of non-unanimous / split-N3 epochs (1..4 of 5 scorers vs 5/5 unanimous N3).
3. Monotonic physiological & uncertainty gradient across all 6 human N3 vote strata (0/5..5/5).
4. DECISIVE DECOMPOSITION: Strictly within UNANIMOUS 5/5-agreed N3 epochs, test whether
   causal aperiodic flattening (AE) and strictly causal CNN-CausalGRU ambiguity STILL predict
   near-future 2-min N3 exit (separating true within-N3 physiology from 20%-threshold noise!).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def group_cv_auroc(df: pd.DataFrame, cols: list[str], target: str = "exit_2min", group_col: str = "rid", n_splits: int = 5) -> dict:
    sub = df.dropna(subset=cols + [target]).copy()
    X = sub[cols].to_numpy(dtype=np.float64)
    y = sub[target].to_numpy(dtype=np.int64)
    g = sub[group_col].to_numpy()
    n_u = len(np.unique(g))
    k = min(n_splits, n_u)
    gkf = GroupKFold(n_splits=k)
    oof = np.full(len(sub), np.nan)
    for tr, te in gkf.split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.fit_transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    ok = np.isfinite(oof)
    auroc = float(roc_auc_score(y[ok], oof[ok]))
    auprc = float(average_precision_score(y[ok], oof[ok]))
    # Subject-level bootstrap 95% CI
    rng = np.random.default_rng(20261205)
    uniq, inv = np.unique(g[ok], return_inverse=True)
    y_ok, p_ok = y[ok], oof[ok]
    boots = []
    for _ in range(500):
        w_s = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)))
        w = w_s[inv].astype(np.float64)
        if len(np.unique(y_ok[w > 0])) == 2:
            boots.append(roc_auc_score(y_ok, p_ok, sample_weight=w))
    return {
        "n_rows": int(ok.sum()),
        "n_subjects": int(len(uniq)),
        "event_rate": float(y_ok.mean()),
        "auroc": auroc,
        "auroc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "auprc": auprc,
    }


def run_one_dod_cohort(prefix: str, features_dir: Path, stagers_dir: Path, out_dir: Path) -> dict | None:
    p_sc = features_dir / f"{prefix}_all_epochs_5scorers.csv.gz"
    p_ft = features_dir / f"{prefix}_features_64hz.csv.gz"
    p_bi = stagers_dir / f"{prefix}_zeroshot_bidir.csv.gz"
    p_ca = stagers_dir / f"{prefix}_zeroshot_causal.csv.gz"
    if not (p_sc.exists() and p_ft.exists() and p_bi.exists() and p_ca.exists()):
        print(f"[Exp2-{prefix}] Skipping (missing input files)", flush=True)
        return None
    t0 = time.time()
    sc_all = pd.read_csv(p_sc)
    feat = pd.read_csv(p_ft)
    z_bi = pd.read_csv(p_bi)
    z_ca = pd.read_csv(p_ca)

    # Merge all-epoch 5-scorer table with zero-shot bidir & causal stager outputs
    m_all = sc_all.merge(z_bi.drop(columns=["stage_true"], errors="ignore"), on=["rid", "epoch_idx"], how="inner")
    m_all = m_all.merge(z_ca.drop(columns=["stage_true"], errors="ignore"), on=["rid", "epoch_idx"], how="inner")

    # 1. Full-night 5-scorer human entropy correlation & disagreement detection
    valid = m_all[(m_all["consensus_stage"] >= 0) & (m_all["n_scorers_valid"] == 5)].copy()
    valid["is_disagreed"] = (valid["human_agreement_frac"] < 1.0).astype(int)

    res = {
        "cohort": prefix,
        "n_subjects": int(valid["rid"].nunique()),
        "n_all_epochs_5scorers": int(len(valid)),
        "full_night_disagreement_rate": float(valid["is_disagreed"].mean()),
        "full_night_entropy_corr": {},
        "n3_split_detection": {},
        "vote_strata_profile": [],
        "unanimous_n3_causal_hazard": {},
    }

    for mode in ("bidir", "causal"):
        rho_all, p_all = stats.spearmanr(valid[f"{mode}_entropy"], valid["human_entropy"])
        subj_rhos = [
            stats.spearmanr(g[f"{mode}_entropy"], g["human_entropy"])[0]
            for _, g in valid.groupby("rid") if g["human_entropy"].nunique() > 1
        ]
        auroc_dis = float(roc_auc_score(valid["is_disagreed"], valid[f"{mode}_entropy"]))
        auroc_jsd = float(roc_auc_score(valid["is_disagreed"], valid[f"{mode}_epistemic_jsd"]))
        res["full_night_entropy_corr"][mode] = {
            "spearman_rho_pooled": float(rho_all),
            "spearman_p_pooled": float(p_all),
            "subject_median_rho": float(np.nanmedian(subj_rhos)),
            "subject_iqr_rho": [float(np.nanpercentile(subj_rhos, 25)), float(np.nanpercentile(subj_rhos, 75))],
            "auroc_any_disagreement_entropy": auroc_dis,
            "auroc_any_disagreement_jsd": auroc_jsd,
        }

        cn3 = valid[valid["consensus_stage"] == 3].copy()
        cn3["is_split_n3"] = (cn3["n_agree_n3"] < 5).astype(int)
        if cn3["is_split_n3"].nunique() == 2:
            res["n3_split_detection"][mode] = {
                "n_consensus_n3": int(len(cn3)),
                "split_n3_rate": float(cn3["is_split_n3"].mean()),
                "auroc_split_by_entropy": float(roc_auc_score(cn3["is_split_n3"], cn3[f"{mode}_entropy"])),
                "auroc_split_by_1_minus_pn3": float(roc_auc_score(cn3["is_split_n3"], 1.0 - cn3[f"{mode}_p_n3"])),
                "auroc_split_by_jsd": float(roc_auc_score(cn3["is_split_n3"], cn3[f"{mode}_epistemic_jsd"])),
                "spearman_pn3_vs_phuman_n3": float(stats.spearmanr(cn3[f"{mode}_p_n3"], cn3["p_human_n3"])[0]),
            }

    mf = feat.merge(z_bi.drop(columns=["stage_true"], errors="ignore"), on=["rid", "epoch_idx"], how="inner")
    mf = mf.merge(z_ca.drop(columns=["stage_true"], errors="ignore"), on=["rid", "epoch_idx"], how="inner")
    mf5 = mf[mf["n_scorers_valid"] == 5].copy()

    for votes in range(6):
        g = mf5[mf5["n_agree_n3"] == votes]
        if len(g) == 0:
            continue
        exit_v = g[g["exit_2min"].isin([0, 1])]
        res["vote_strata_profile"].append({
            "n_agree_n3": votes,
            "n_epochs": int(len(g)),
            "n_subjects": int(g["rid"].nunique()),
            "delta_rel_mean": float(g["delta_rel"].mean()),
            "sw_occupancy_mean": float(g["sw_occupancy"].mean()),
            "sw_density_mean": float(g["sw_density"].mean()),
            "ae_mean": float(g["ae"].mean()),
            "lzc_mean": float(g["lzc"].mean()),
            "pe_mean": float(g["pe"].mean()),
            "bidir_p_n3_mean": float(g["bidir_p_n3"].mean()),
            "bidir_entropy_mean": float(g["bidir_entropy"].mean()),
            "causal_p_n3_mean": float(g["causal_p_n3"].mean()),
            "causal_entropy_mean": float(g["causal_entropy"].mean()),
            "exit_2min_rate": float(exit_v["exit_2min"].mean()) if len(exit_v) > 0 else np.nan,
        })

    unan = mf5[(mf5["n_agree_n3"] == 5) & (mf5["exit_2min"].isin([0, 1]))].copy()
    unan = unan[unan["sp_err"].isna() | (unan["sp_err"] <= 0.15)].copy()
    split_cn3 = mf5[(mf5["stage"] == 3) & (mf5["n_agree_n3"] < 5) & (mf5["exit_2min"].isin([0, 1]))].copy()

    depth_cols = ["delta_rel", "sw_density", "sw_occupancy", "tso_min", "elapsed_bout_min", "log_cum_swa"]
    res["unanimous_n3_causal_hazard"] = {
        "n_unanimous_n3": int(len(unan)),
        "unanimous_exit_2min_rate": float(unan["exit_2min"].mean()) if len(unan) else np.nan,
        "split_consensus_n3_exit_2min_rate": float(split_cn3["exit_2min"].mean()) if len(split_cn3) else np.nan,
        "M0_Depth_Causal": group_cv_auroc(unan, depth_cols),
        "M1_Depth_Plus_AE": group_cv_auroc(unan, depth_cols + ["ae", "ao"]),
        "M4_CausalDeep_Only": group_cv_auroc(unan, ["tso_min", "elapsed_bout_min", "causal_p_n3", "causal_entropy", "causal_n3_n2_logodds"]),
        "M5_CausalDeep_Plus_Phys": group_cv_auroc(unan, depth_cols + ["ae", "ao", "causal_p_n3", "causal_entropy", "causal_n3_n2_logodds"]),
    }

    ex_diffs = []
    for rid, g in unan.groupby("rid"):
        g1 = g[g["exit_2min"] == 1]
        g0 = g[g["exit_2min"] == 0]
        if len(g1) >= 3 and len(g0) >= 5:
            ex_diffs.append({
                "rid": rid,
                "ae_diff": float(g1["ae"].mean() - g0["ae"].mean()),
                "delta_diff": float(g1["delta_rel"].mean() - g0["delta_rel"].mean()),
                "causal_pn3_diff": float(g1["causal_p_n3"].mean() - g0["causal_p_n3"].mean()),
                "causal_ent_diff": float(g1["causal_entropy"].mean() - g0["causal_entropy"].mean()),
            })
    if ex_diffs:
        df_ed = pd.DataFrame(ex_diffs)
        paired = {}
        for c in ("ae_diff", "delta_diff", "causal_pn3_diff", "causal_ent_diff"):
            v = df_ed[c].dropna().to_numpy()
            _, p_w = stats.wilcoxon(v) if len(v) >= 5 else (np.nan, np.nan)
            paired[c] = {"n_subj": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "dz": float(v.mean() / max(v.std(ddof=1), 1e-12)), "wilcoxon_p": float(p_w)}
        res["unanimous_n3_paired_exit_vs_stay"] = paired

    out_p = out_dir / f"exp2_{prefix}_5scorer_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    pd.DataFrame(res["vote_strata_profile"]).to_csv(out_dir / f"exp2_{prefix}_vote_strata.csv", index=False)
    print(f"[Exp2-{prefix}] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    print(f"  [{prefix}] Bidir entropy vs human entropy rho={res['full_night_entropy_corr']['bidir']['spearman_rho_pooled']:.3f}, AUROC(any disagree)={res['full_night_entropy_corr']['bidir']['auroc_any_disagreement_entropy']:.3f}", flush=True)
    print(f"  [{prefix}] Split-N3 AUROC (bidir 1-P(N3))={res['n3_split_detection']['bidir']['auroc_split_by_1_minus_pn3']:.3f}", flush=True)
    print(f"  [{prefix}] UNANIMOUS 5/5 N3 causal exit AUROC: M0={res['unanimous_n3_causal_hazard']['M0_Depth_Causal']['auroc']:.3f} | M1(+AE)={res['unanimous_n3_causal_hazard']['M1_Depth_Plus_AE']['auroc']:.3f} | M4(CausalDeep)={res['unanimous_n3_causal_hazard']['M4_CausalDeep_Only']['auroc']:.3f} | M5(Comb)={res['unanimous_n3_causal_hazard']['M5_CausalDeep_Plus_Phys']['auroc']:.3f}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--stagers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    comb = {}
    for pref in ("dodh", "dodo"):
        r = run_one_dod_cohort(pref, args.features, args.stagers, args.out)
        if r is not None:
            comb[pref] = r
    if comb:
        (args.out / "exp2_dod_all_5scorer_summary.json").write_text(json.dumps(comb, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
