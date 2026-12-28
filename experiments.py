"""Extended leakage-safe experiments on creditcard.csv.

Covers:
  (a) Review cost sensitivity at 1, 5, 10, and 25 EUR
  (b) Rolling-origin chronological evaluation (expanding window)
  (c) Kendall's tau rank correlations across protocols and metrics
  (d) Paired bootstrap 95% confidence intervals for pairwise model differences
  (e) Clearly labelled LEAKY baseline (SMOTE before splitting) to measure inflation

Usage: python experiments.py --data creditcard.csv --out results
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import fraud_pipeline as fp

REVIEW_COSTS = [1.0, 5.0, 10.0, 25.0]
MODEL_NAMES = [
    "isolation_forest",
    "logreg_weighted",
    "random_forest",
    "xgb_plain",
    "xgb_smote",
    "xgb_weighted",
]


def evaluate_scores(yv, av, sv, yt, at, st, review_cost, k=100):
    """Threshold on validation data only; score on test data."""
    thresh = fp.best_threshold(yv, av, sv, review_cost)
    alert = st >= thresh
    top = np.argsort(-st, kind="stable")[:k]
    return dict(
        review_cost=review_cost,
        threshold=float(thresh),
        pr_auc=float(average_precision_score(yt, st)),
        precision=float(precision_score(yt, alert, zero_division=0)),
        recall=float(recall_score(yt, alert)),
        f1=float(f1_score(yt, alert, zero_division=0)),
        precision_at_k=float(yt[top].mean()),
        alerts=int(alert.sum()),
        cost=fp.cost(yt, at, alert, review_cost),
        cost_no_model=float(at[yt == 1].sum()),
    )


def fit_protocol_scores(df, protocol, seed):
    train, val, test = fp.split(df, protocol, seed)
    yv, yt = val.Class.to_numpy(), test.Class.to_numpy()
    av, at = val.Amount.to_numpy(), test.Amount.to_numpy()
    scores = {}
    for name, model in fp.build_models(train.Class, seed).items():
        sv, st = fp.fit_and_score(name, model, train, [val, test])
        scores[name] = (sv, st)
    return dict(yv=yv, av=av, yt=yt, at=at, scores=scores)


def run_cost_sensitivity(df, seeds, k, out):
    """(a) Review cost sensitivity using cached model scores per split."""
    rows = []
    cached = {}

    runs = [("chronological", 0)] + [("random", s) for s in range(seeds)]
    for protocol, seed in runs:
        bundle = fit_protocol_scores(df, protocol, seed)
        cached[(protocol, seed)] = bundle
        for name, (sv, st) in bundle["scores"].items():
            for rc in REVIEW_COSTS:
                metrics = evaluate_scores(
                    bundle["yv"], bundle["av"], sv,
                    bundle["yt"], bundle["at"], st,
                    review_cost=rc, k=k,
                )
                rows.append(dict(protocol=protocol, seed=seed, model=name, **metrics))

    cost_df = pd.DataFrame(rows)
    cost_df.to_csv(out / "cost_sensitivity.csv", index=False)
    summary = (
        cost_df.drop(columns="seed")
        .groupby(["protocol", "review_cost", "model"])
        .mean()
        .round(4)
    )
    summary.to_csv(out / "cost_sensitivity_summary.csv")

    # Save chronological scores for Task 5 figures (PR curves, cost curves)
    chrono = cached[("chronological", 0)]
    payload = {
        "y_val": chrono["yv"],
        "a_val": chrono["av"],
        "y_test": chrono["yt"],
        "a_test": chrono["at"],
    }
    for name, (sv, st) in chrono["scores"].items():
        payload[f"sv_{name}"] = sv
        payload[f"st_{name}"] = st
    np.savez_compressed(out / "chronological_preds.npz", **payload)

    return cost_df, cached


def rolling_origin_splits(df, n_folds=5):
    """Expanding-window chronological splits with strict non-overlapping timestamps."""
    df = df.sort_values("Time", kind="stable")
    # 5 folds across the second half of time: cutoffs at 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    qs = np.linspace(0.4, 0.9, n_folds + 1)
    bounds = [float(df["Time"].quantile(q)) for q in qs]
    for i in range(n_folds):
        t_train = bounds[i]
        t_val = bounds[i + 1]
        train = df[df.Time <= t_train]
        val = df[(df.Time > t_train) & (df.Time <= t_val)]
        if i < n_folds - 1:
            t_test = bounds[i + 2]
            test = df[(df.Time > t_val) & (df.Time <= t_test)]
        else:
            test = df[df.Time > t_val]
        yield i, train, val, test


def run_rolling_origin(df, k, out):
    """(b) Rolling-origin evaluation in time order."""
    rows = []
    for fold, train, val, test in rolling_origin_splits(df, n_folds=5):
        if any(p.Class.nunique() < 2 for p in (train, val, test)):
            print(f"Skipping rolling fold {fold}: a split lacks both classes")
            continue
        assert train["Time"].max() < val["Time"].min()
        assert val["Time"].max() < test["Time"].min()
        yv, yt = val.Class.to_numpy(), test.Class.to_numpy()
        av, at = val.Amount.to_numpy(), test.Amount.to_numpy()
        for name, model in fp.build_models(train.Class, seed=0).items():
            sv, st = fp.fit_and_score(name, model, train, [val, test])
            metrics = evaluate_scores(yv, av, sv, yt, at, st, review_cost=5.0, k=k)
            rows.append(dict(
                fold=fold,
                train_rows=len(train),
                val_rows=len(val),
                test_rows=len(test),
                train_frauds=int(train.Class.sum()),
                val_frauds=int(yv.sum()),
                test_frauds=int(yt.sum()),
                model=name,
                **metrics,
            ))

    roll_df = pd.DataFrame(rows)
    roll_df.to_csv(out / "rolling_origin.csv", index=False)
    summary = (
        roll_df.drop(columns=["fold", "review_cost"])
        .groupby("model")
        .mean()
        .round(4)
    )
    summary.to_csv(out / "rolling_origin_summary.csv")
    return roll_df, summary


def run_kendall_tau(cost_df, roll_summary, out):
    """(c) Kendall's tau between model rankings (higher = better)."""
    # Build aligned Series keyed by model name
    c5 = cost_df[cost_df.review_cost == 5.0].drop(columns="seed").groupby(["protocol", "model"]).mean()
    rankings = {
        "chrono_pr_auc": c5.loc["chronological", "pr_auc"],
        "chrono_neg_cost_5": -c5.loc["chronological", "cost"],
        "random_pr_auc": c5.loc["random", "pr_auc"],
        "random_neg_cost_5": -c5.loc["random", "cost"],
        "rolling_pr_auc": roll_summary["pr_auc"],
        "rolling_neg_cost_5": -roll_summary["cost"],
    }
    for rc in REVIEW_COSTS:
        sub = cost_df[(cost_df.protocol == "chronological") & (cost_df.review_cost == rc)]
        rankings[f"chrono_neg_cost_{int(rc)}"] = -sub.groupby("model")["cost"].mean()

    pairs = [
        ("chrono_pr_auc", "random_pr_auc"),
        ("chrono_neg_cost_5", "random_neg_cost_5"),
        ("chrono_pr_auc", "chrono_neg_cost_5"),
        ("random_pr_auc", "random_neg_cost_5"),
        ("chrono_pr_auc", "rolling_pr_auc"),
        ("rolling_pr_auc", "random_pr_auc"),
        ("rolling_pr_auc", "rolling_neg_cost_5"),
        ("chrono_pr_auc", "chrono_neg_cost_1"),
        ("chrono_pr_auc", "chrono_neg_cost_10"),
        ("chrono_pr_auc", "chrono_neg_cost_25"),
    ]

    rows = []
    for subset_name, models in [
        ("all_6_models", MODEL_NAMES),
        ("supervised_5_models", [m for m in MODEL_NAMES if m != "isolation_forest"]),
    ]:
        for a, b in pairs:
            va = [float(rankings[a].loc[m]) for m in models]
            vb = [float(rankings[b].loc[m]) for m in models]
            tau, pval = kendalltau(va, vb)
            rows.append(dict(
                subset=subset_name,
                metric_a=a,
                metric_b=b,
                kendall_tau=round(float(tau), 4),
                p_value=round(float(pval), 4),
                n_models=len(models),
            ))

    tau_df = pd.DataFrame(rows)
    tau_df.to_csv(out / "kendall_tau.csv", index=False)
    return tau_df


def run_paired_bootstrap(cached, n_boot, out, seed=0):
    """(d) Paired bootstrap 95% CIs for pairwise differences (A - B)."""
    rows = []
    rng = np.random.default_rng(seed)

    for protocol in ("chronological", "random"):
        bundle = cached[(protocol, 0)]
        yt = bundle["yt"]
        at = bundle["at"]
        yv = bundle["yv"]
        av = bundle["av"]
        scores = bundle["scores"]

        # Precompute fixed validation thresholds at 5 EUR (test is resampled paired)
        thresholds = {
            m: fp.best_threshold(yv, av, scores[m][0], 5.0)
            for m in MODEL_NAMES
        }
        alerts = {m: scores[m][1] >= thresholds[m] for m in MODEL_NAMES}

        # Observed point differences
        obs_pr = {m: average_precision_score(yt, scores[m][1]) for m in MODEL_NAMES}
        obs_cost = {m: fp.cost(yt, at, alerts[m], 5.0) for m in MODEL_NAMES}

        # Draw shared bootstrap indices once per replicate so comparisons are paired
        n = len(yt)
        pr_boot = {m: np.empty(n_boot) for m in MODEL_NAMES}
        cost_boot = {m: np.empty(n_boot) for m in MODEL_NAMES}
        valid = np.ones(n_boot, dtype=bool)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            yb = yt[idx]
            if yb.sum() == 0:
                valid[b] = False
                continue
            ab = at[idx]
            for m in MODEL_NAMES:
                pr_boot[m][b] = average_precision_score(yb, scores[m][1][idx])
                cost_boot[m][b] = fp.cost(yb, ab, alerts[m][idx], 5.0)

        for ma, mb in combinations(MODEL_NAMES, 2):
            dpr = pr_boot[ma][valid] - pr_boot[mb][valid]
            dcost = cost_boot[ma][valid] - cost_boot[mb][valid]
            pr_lo, pr_hi = np.percentile(dpr, [2.5, 97.5])
            c_lo, c_hi = np.percentile(dcost, [2.5, 97.5])
            rows.append(dict(
                protocol=protocol,
                model_a=ma,
                model_b=mb,
                diff_pr_auc=round(float(obs_pr[ma] - obs_pr[mb]), 4),
                pr_ci_low=round(float(pr_lo), 4),
                pr_ci_high=round(float(pr_hi), 4),
                pr_excludes_zero=bool(pr_lo > 0 or pr_hi < 0),
                diff_cost_eur=round(float(obs_cost[ma] - obs_cost[mb]), 2),
                cost_ci_low=round(float(c_lo), 2),
                cost_ci_high=round(float(c_hi), 2),
                cost_excludes_zero=bool(c_lo > 0 or c_hi < 0),
            ))

    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(out / "paired_bootstrap.csv", index=False)
    return boot_df


def run_leaky_baseline(df, out, seed=0):
    """(e) INTENTIONALLY LEAKY baseline: scale + SMOTE on full dataset before splitting.

    DO NOT use for real evaluation. Exists solely to quantify inflation caused by
    resampling before the train/val/test split.
    """
    X_all = fp.make_features(df).to_numpy()
    y_all = df["Class"].to_numpy()

    # INTENTIONAL LEAKAGE: fit scaler and SMOTE on ALL rows before splitting
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)
    smote = SMOTE(sampling_strategy=0.1, random_state=seed)
    X_res, y_res = smote.fit_resample(X_scaled, y_all)

    # Split the ALREADY-RESAMPLED dataset randomly (60/20/20)
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X_res, y_res, test_size=0.4, stratify=y_res, random_state=seed
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )

    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="aucpr", random_state=seed, n_jobs=-1,
    )
    xgb.fit(X_tr, y_tr)
    st = xgb.predict_proba(X_te)[:, 1]
    sv = xgb.predict_proba(X_va)[:, 1]

    # Fixed 0.5 threshold (standard naive default in many leaky tutorials)
    pred_05 = st >= 0.5
    row_leaky = dict(
        label="LEAKY_smote_before_split_xgb",
        note="INTENTIONALLY LEAKY: StandardScaler + SMOTE fit on full data before 60/20/20 random split; evaluated on resampled test set at threshold=0.5",
        test_rows=int(len(y_te)),
        test_frauds=int(y_te.sum()),
        test_prevalence=round(float(y_te.mean()), 5),
        pr_auc=round(float(average_precision_score(y_te, st)), 4),
        precision=round(float(precision_score(y_te, pred_05, zero_division=0)), 4),
        recall=round(float(recall_score(y_te, pred_05)), 4),
        f1=round(float(f1_score(y_te, pred_05, zero_division=0)), 4),
    )

    # Compare side-by-side with leakage-safe xgb_smote on random & chronological splits
    rows = [row_leaky]
    summary = pd.read_csv(out / "summary.csv")
    for proto in ("random", "chronological"):
        sub = summary[(summary.protocol == proto) & (summary.model == "xgb_smote")].iloc[0]
        rows.append(dict(
            label=f"SAFE_{proto}_xgb_smote",
            note=f"Leakage-safe {proto} split: StandardScaler + SMOTE fit on train only",
            test_rows=int(len(df) * 0.2),
            test_frauds=int(round(sub["test_frauds"])),
            test_prevalence=round(float(sub["test_frauds"] / (len(df) * 0.2)), 5),
            pr_auc=float(sub["pr_auc"]),
            precision=float(sub["precision"]),
            recall=float(sub["recall"]),
            f1=float(sub["f1"]),
        ))

    leaky_df = pd.DataFrame(rows)
    leaky_df.to_csv(out / "leaky_baseline.csv", index=False)
    return leaky_df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="creditcard.csv")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data).drop_duplicates().reset_index(drop=True)
    print(f"Loaded {len(df)} deduplicated rows ({int(df.Class.sum())} frauds)")

    print("[1/5] Cost sensitivity (1, 5, 10, 25 EUR)...")
    cost_df, cached = run_cost_sensitivity(df, args.seeds, args.k, out)

    print("[2/5] Rolling-origin evaluation (5 expanding folds)...")
    _, roll_summary = run_rolling_origin(df, args.k, out)
    print(roll_summary[["test_frauds", "pr_auc", "precision", "recall", "f1", "cost"]].to_string())

    print("[3/5] Kendall's tau rank correlations...")
    tau_df = run_kendall_tau(cost_df, roll_summary, out)
    print(tau_df.to_string(index=False))

    print("[4/5] Paired bootstrap intervals...")
    boot_df = run_paired_bootstrap(cached, args.bootstrap, out, seed=0)
    print(f"Saved {len(boot_df)} pairwise comparisons to {out / 'paired_bootstrap.csv'}")

    print("[5/5] Clearly labelled LEAKY baseline (SMOTE before split)...")
    leaky_df = run_leaky_baseline(df, out, seed=0)
    print(leaky_df[["label", "test_frauds", "test_prevalence", "pr_auc", "precision", "recall", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
