#!/usr/bin/env python3
"""
Tables and plots for the poisoning experiment (output of fl_poison.py).

For each run it averages the LAST k rounds (default 5), which is less noisy than
the single final round, then reports mean +- std over seeds. Error bars come from
only a few seeds, so treat them as rough.

Usage:
  pip install matplotlib
  python plot_poison.py --dir outputs/poison_shallow

Writes poison_table.csv and poison_summary.png into the same folder.

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AGG_ORDER = ["fedavg", "median", "trimmed", "krum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--last", type=int, default=5, help="average the last k rounds of each run")
    args = ap.parse_args()

    rounds = pd.read_csv(os.path.join(args.dir, "rounds.csv"))
    keys = ["seed", "malicious", "attack", "aggregator"]
    tail = rounds[rounds["round"] > rounds["round"].max() - args.last]
    run = tail.groupby(keys)[["acc", "recall", "fpr"]].mean().reset_index()

    summary = run.groupby(["attack", "malicious", "aggregator"]).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        recall_mean=("recall", "mean"), recall_std=("recall", "std"),
        fpr_mean=("fpr", "mean"), fpr_std=("fpr", "std"),
        n_seeds=("acc", "count")).reset_index()
    summary["agg_rank"] = summary["aggregator"].map({a: i for i, a in enumerate(AGG_ORDER)})
    summary = summary.sort_values(["attack", "malicious", "agg_rank"]).drop(columns="agg_rank")
    summary.to_csv(os.path.join(args.dir, "poison_table.csv"), index=False)
    print(f"(average of the last {args.last} rounds; mean and std over seeds)")
    print(summary.round(4).to_string(index=False))

    attacks = [a for a in ["labelflip", "scale"] if a in set(run["attack"])]
    fig, axes = plt.subplots(2, len(attacks), figsize=(6 * len(attacks), 8), squeeze=False)
    for j, atk in enumerate(attacks):
        sub = summary[(summary["attack"] == atk) | (summary["attack"] == "none")]
        for i, (metric, label) in enumerate([("acc", "Accuracy"),
                                             ("recall", "Recall (attacks caught)")]):
            ax = axes[i][j]
            for agg in AGG_ORDER:
                s = sub[sub["aggregator"] == agg].sort_values("malicious")
                if s.empty:
                    continue
                ax.errorbar(s["malicious"], s[f"{metric}_mean"],
                            yerr=s[f"{metric}_std"].fillna(0), marker="o", capsize=3, label=agg)
            ax.set_title(f"Attack: {atk}")
            ax.set_xlabel("malicious gateways (of 10)")
            ax.set_ylabel(label)
            ax.set_xticks(sorted(sub["malicious"].unique()))
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend()
    fig.tight_layout()
    out = os.path.join(args.dir, "poison_summary.png")
    fig.savefig(out, dpi=150)
    print(f"\nWrote {os.path.join(args.dir, 'poison_table.csv')} and {out}")


if __name__ == "__main__":
    main()
