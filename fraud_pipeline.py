"""Leakage-safe fraud detection experiments on the ULB credit card dataset.

Usage: python fraud_pipeline.py --data creditcard.csv --out results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DAY = 86_400


def make_features(df):
    """Row-wise transforms only, so nothing is learned across the split."""
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    # Time is seconds since the first transaction, not clock time.
    angle = 2 * np.pi * (df["Time"] % DAY) / DAY
    X["cycle_sin"], X["cycle_cos"] = np.sin(angle), np.cos(angle)
    return X


def split(df, protocol, seed):
    """Return 60/20/20 train, validation and test frames."""
    if protocol == "chronological":
        df = df.sort_values("Time", kind="stable")
        a, b = df["Time"].quantile([0.6, 0.8])
        return df[df.Time <= a], df[(df.Time > a) & (df.Time <= b)], df[df.Time > b]
    train, rest = train_test_split(df, test_size=0.4, stratify=df.Class, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.Class, random_state=seed)
    return train, val, test


def build_models(y, seed):
    ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    xgb = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
               colsample_bytree=0.8, eval_metric="aucpr", random_state=seed, n_jobs=-1)
    return {
        "logreg_weighted": Pipeline([("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))]),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "xgb_plain": XGBClassifier(**xgb),
        "xgb_weighted": XGBClassifier(**xgb, scale_pos_weight=ratio),
        "xgb_smote": Pipeline([("scale", StandardScaler()),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=seed)),
            ("clf", XGBClassifier(**xgb))]),
        "isolation_forest": IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1),
    }


def fit_and_score(name, model, train, parts):
    X = make_features(train)
    if name == "isolation_forest":  # unsupervised: fit on normal rows only
        model.fit(X[train.Class == 0])
        return [-model.score_samples(make_features(p)) for p in parts]
    model.fit(X, train.Class)
    return [model.predict_proba(make_features(p))[:, 1] for p in parts]


def cost(y, amount, alert, review_cost):
    """Missed fraud loses its amount; every alert costs one review."""
    return float(amount[(y == 1) & ~alert].sum() + review_cost * alert.sum())


def best_threshold(y, amount, score, review_cost):
    """Lowest-cost threshold, chosen on validation data only."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    saved = np.cumsum(np.where(y[order] == 1, amount[order], 0.0))
    total = amount[y == 1].sum()
    costs = total - saved + review_cost * np.arange(1, len(s) + 1)
    last_of_tie = np.append(s[1:] != s[:-1], True)
    costs = np.where(last_of_tie, costs, np.inf)
    i = int(np.argmin(costs))
    return s[i] if costs[i] < total else np.inf


def bootstrap_ci(y, score, n=1000, seed=0):
    """95% interval for PR-AUC on the test set (ignores time dependence)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum():
            values.append(average_precision_score(y[idx], score[idx]))
    return np.percentile(values, [2.5, 97.5])


def run(df, protocol, seed, review_cost, k, n_boot):
    train, val, test = split(df, protocol, seed)
    for part in (train, val, test):
        if part.Class.nunique() < 2:
            raise ValueError(f"{protocol}: a split has only one class")
    yv, yt = val.Class.to_numpy(), test.Class.to_numpy()
    av, at = val.Amount.to_numpy(), test.Amount.to_numpy()
    for name, model in build_models(train.Class, seed).items():
        sv, st = fit_and_score(name, model, train, [val, test])
        alert = st >= best_threshold(yv, av, sv, review_cost)
        low, high = bootstrap_ci(yt, st, n_boot)
        top = np.argsort(-st, kind="stable")[:k]
        yield dict(protocol=protocol, seed=seed, model=name, test_frauds=int(yt.sum()),
                   pr_auc=average_precision_score(yt, st), ci_low=low, ci_high=high,
                   precision=precision_score(yt, alert, zero_division=0),
                   recall=recall_score(yt, alert), f1=f1_score(yt, alert, zero_division=0),
                   mcc=matthews_corrcoef(yt, alert), precision_at_k=yt[top].mean(),
                   alerts=int(alert.sum()), cost=cost(yt, at, alert, review_cost),
                   cost_no_model=float(at[yt == 1].sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="creditcard.csv")
    p.add_argument("--out", default="results")
    p.add_argument("--review-cost", type=float, default=5.0, help="assumed EUR per alert")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    df = pd.read_csv(args.data)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} exact duplicate rows; {int(df.Class.sum())} frauds remain")

    runs = [("chronological", 0)] + [("random", s) for s in range(args.seeds)]
    rows = [r for protocol, seed in runs
            for r in run(df, protocol, seed, args.review_cost, args.k, args.bootstrap)]
    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "all_runs.csv", index=False)
    summary = res.drop(columns="seed").groupby(["protocol", "model"]).mean().round(4)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
