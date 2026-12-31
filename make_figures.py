"""Generate publication figures from result files in results/.

Outputs:
  figures/pr_curves.png             - Precision-recall curves (chronological test)
  figures/cost_vs_review_cost.png   - Total cost vs review cost (1, 5, 10, 25 EUR)
  figures/ranking_changes.png       - Model rank changes across protocols & metrics
  figures/shap_summary.png          - SHAP summary for random_forest (chronological)

Usage: python make_figures.py --data creditcard.csv --results results --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, precision_recall_curve

import fraud_pipeline as fp

MODEL_LABELS = {
    "xgb_plain": "XGBoost (plain)",
    "xgb_weighted": "XGBoost (weighted)",
    "xgb_smote": "XGBoost + SMOTE",
    "random_forest": "Random Forest",
    "logreg_weighted": "LogReg (weighted)",
    "isolation_forest": "Isolation Forest",
}

MODEL_COLORS = {
    "xgb_plain": "#1f77b4",
    "xgb_weighted": "#ff7f0e",
    "xgb_smote": "#2ca02c",
    "random_forest": "#d62728",
    "logreg_weighted": "#9467bd",
    "isolation_forest": "#7f7f7f",
}

ORDER = [
    "random_forest",
    "xgb_plain",
    "xgb_weighted",
    "xgb_smote",
    "logreg_weighted",
    "isolation_forest",
]


def plot_pr_curves(res_dir, out_dir):
    data = np.load(res_dir / "chronological_preds.npz")
    yt = data["y_test"]
    prev = float(yt.mean())

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=180)
    for m in ORDER:
        st = data[f"st_{m}"]
        prec, rec, _ = precision_recall_curve(yt, st)
        ap = average_precision_score(yt, st)
        ax.plot(rec, prec, lw=1.8, color=MODEL_COLORS[m],
                label=f"{MODEL_LABELS[m]} (PR-AUC = {ap:.3f})")

    ax.axhline(prev, color="#333333", ls="--", lw=1.0,
               label=f"No-skill baseline ({prev:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (Chronological Test Set)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png")
    plt.close(fig)


def plot_cost_vs_review_cost(res_dir, out_dir):
    df = pd.read_csv(res_dir / "cost_sensitivity_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180, sharey=False)

    for ax, proto, title in [
        (axes[0], "chronological", "Chronological Split (test frauds = 74)"),
        (axes[1], "random", "Random Splits, 5-seed mean (test frauds = 95)"),
    ]:
        sub = df[df["protocol"] == proto]
        no_model = sub["cost_no_model"].iloc[0]
        for m in ORDER:
            msub = sub[sub["model"] == m].sort_values("review_cost")
            ax.plot(msub["review_cost"], msub["cost"], marker="o", lw=1.8,
                    color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        ax.axhline(no_model, color="#333333", ls="--", lw=1.1,
                   label="No model baseline")
        ax.text(24.7, no_model, f" {no_model:,.0f} EUR", va="bottom", ha="right",
                fontsize=7.8, color="#333333")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Assumed Review Cost per Alert (EUR)")
        ax.set_ylabel("Total Cost (EUR)")
        ax.set_xticks([1, 5, 10, 25])
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Total Monetary Cost vs. Alert Review Cost", fontsize=12, y=1.01)
    fig.tight_layout(rect=[0, 0.08, 1, 0.99])
    fig.savefig(out_dir / "cost_vs_review_cost.png", bbox_inches="tight")
    plt.close(fig)


def plot_ranking_changes(res_dir, out_dir):
    summary = pd.read_csv(res_dir / "summary.csv")
    roll = pd.read_csv(res_dir / "rolling_origin_summary.csv")

    c_pr = summary[summary["protocol"] == "chronological"].set_index("model")["pr_auc"]
    r_pr = summary[summary["protocol"] == "random"].set_index("model")["pr_auc"]
    l_pr = roll.set_index("model")["pr_auc"]
    c_cost = summary[summary["protocol"] == "chronological"].set_index("model")["cost"]
    r_cost = summary[summary["protocol"] == "random"].set_index("model")["cost"]
    l_cost = roll.set_index("model")["cost"]

    cols = [
        ("Random\nPR-AUC", r_pr, False),
        ("Chrono\nPR-AUC", c_pr, False),
        ("Rolling\nPR-AUC", l_pr, False),
        ("Random\nCost (5 EUR)", r_cost, True),
        ("Chrono\nCost (5 EUR)", c_cost, True),
        ("Rolling\nCost (5 EUR)", l_cost, True),
    ]

    ranks = {}
    for label, series, ascending in cols:
        ranks[label] = series.rank(ascending=ascending, method="min")

    x = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=180)
    for m in ORDER:
        y = [ranks[label].loc[m] for label, _, _ in cols]
        ax.plot(x, y, marker="o", ms=7, lw=2.2, color=MODEL_COLORS[m],
                label=MODEL_LABELS[m])
        # Direct end-label on the right side
        ax.text(x[-1] + 0.12, y[-1], MODEL_LABELS[m], va="center",
                fontsize=8.2, color=MODEL_COLORS[m], fontweight="bold")

    ax.axvline(2.5, color="#999999", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cols], fontsize=9)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["1 (Best)", "2", "3", "4", "5", "6 (Worst)"])
    ax.invert_yaxis()
    ax.set_xlim(-0.2, len(cols) + 1.0)
    ax.set_ylim(6.4, 0.6)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("Model Ranking Shifts Across Evaluation Protocols and Metrics", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_dir / "ranking_changes.png")
    plt.close(fig)


def plot_shap_summary(data_path, out_dir):
    """SHAP summary for random_forest (best tree model on chronological PR-AUC)."""
    df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    train, _, test = fp.split(df, "chronological", seed=0)

    X_train = fp.make_features(train)
    model = fp.build_models(train["Class"], seed=0)["random_forest"]
    model.fit(X_train, train["Class"])

    # Explain all test frauds + 1,000 normal test rows for speed and clear signal
    fraud_test = test[test["Class"] == 1]
    normal_test = test[test["Class"] == 0].sample(n=1000, random_state=0)
    sample = pd.concat([fraud_test, normal_test], axis=0)
    X_sample = fp.make_features(sample)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    # Handle shap output formats: list [class0, class1] or 3D array (n, p, 2)
    if isinstance(sv, list):
        sv_pos = sv[1]
    elif sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = sv

    plt.figure(figsize=(8.0, 5.5), dpi=180)
    shap.summary_plot(sv_pos, X_sample, max_display=15, show=False)
    plt.title("SHAP Summary: Random Forest (Chronological Test: 74 Frauds + 1,000 Normal)",
              fontsize=10.5, pad=12)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", bbox_inches="tight", dpi=180)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="creditcard.csv")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()

    res_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Precision-recall curves...")
    plot_pr_curves(res_dir, out_dir)
    print("[2/4] Cost vs review cost...")
    plot_cost_vs_review_cost(res_dir, out_dir)
    print("[3/4] Ranking changes across protocols...")
    plot_ranking_changes(res_dir, out_dir)
    print("[4/4] SHAP summary for random_forest (chronological)...")
    plot_shap_summary(args.data, out_dir)
    print(f"All figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
