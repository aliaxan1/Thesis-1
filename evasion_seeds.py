#!/usr/bin/env python3
"""
Evasion results over several seeds (centralized training).

For each seed it trains, from scratch with the authors' architecture:
  std : a normal model (early stopping on clean validation loss)
  adv : an adversarially trained model (adv_training_v2.py recipe: PGD on 50% of
        the rows of BOTH classes, eps_train 0.1, all features)
and assesses both with the same attacks as adv_training_v2.py (20-step PGD,
strong PGD = 50 steps x 5 restarts, provoked false alarms, random-noise check).
Then it prints mean +- std over seeds.

Run from the project folder (needs run_experiment.py, train_centralized_v2.py,
evasion_experiment.py, adv_training_v2.py):
  python evasion_seeds.py --data-dir prior_repo/data --out outputs/evasion_seeds

Quick test (a few minutes):
  python evasion_seeds.py --data-dir prior_repo/data --out outputs/evasion_seeds_test \
      --seeds 1 --epochs 3

Full run: about 25 to 40 minutes for 3 seeds with the shallow model.

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from adv_training_v2 import adv_train, assess
from evasion_experiment import SOURCE_FEATURES
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, make_model_from_spec,
                                  read_authors_arch, train_one)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--kinds", nargs="+", default=["shallow"], choices=["shallow", "deep"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-train", type=float, default=0.1)
    ap.add_argument("--adv-frac", type=float, default=0.5)
    ap.add_argument("--train-pgd-steps", type=int, default=5)
    ap.add_argument("--eval-eps", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_split(args.data_dir, "training")
    val = read_split(args.data_dir, "validation")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    d = len(feats)
    scaler = StandardScaler().fit(train[feats].values)
    T = lambda df: torch.tensor(scaler.transform(df[feats].values), dtype=torch.float32)
    L = lambda df: torch.tensor(df["label"].values, dtype=torch.float32)
    Xtr, ytr, Xva, yva, Xte, yte = T(train), L(train), T(val), L(val), T(test), L(test)
    lo, hi = Xtr.min(0).values, Xtr.max(0).values
    masks = {"all": torch.ones(d),
             "source": torch.tensor([1.0 if f in SOURCE_FEATURES else 0.0 for f in feats])}

    rows = []
    for kind in args.kinds:
        spec = read_authors_arch(os.path.join(args.authors_models_dir,
                                              f"{kind}_{ARCH_SOURCE[args.feature_set]}.h5"))
        for seed in range(1, args.seeds + 1):
            print(f"== {kind} seed {seed}: training standard model", flush=True)
            std, _, _ = train_one(lambda: make_model_from_spec(spec, d), Xtr, ytr, Xva, yva,
                                  args, seed)
            std.eval()
            print(f"== {kind} seed {seed}: adversarial training", flush=True)
            adv = adv_train(spec, d, Xtr, ytr, Xva, yva, masks["all"], lo, hi, args, seed)
            for name, model in [("std", std), ("adv", adv)]:
                res = assess(model, Xte, yte, masks, lo, hi, args.eval_eps, lo, hi)
                row = dict(kind=kind, seed=seed, model=name, acc=res["acc"],
                           recall=res["recall"], false_alarm=res["false_alarm"])
                for (scope, eps), v in res["rows"].items():
                    for k, val in v.items():
                        row[f"{scope}_{eps}_{k}"] = val
                rows.append(row)
                print(f"   {name}: clean acc={res['acc']:.4f} recall={res['recall']:.4f} "
                      f"false_alarm={res['false_alarm']:.4f}", flush=True)
            with open(os.path.join(args.out, "evasion_seeds.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    cols = [("acc", "clean acc"), ("recall", "clean recall"), ("false_alarm", "clean FA")]
    cols += [(f"all_{e}_recall_strong", f"all@{e}") for e in args.eval_eps]
    cols += [(f"source_{e}_recall_strong", f"src@{e}") for e in args.eval_eps]
    cols += [(f"all_{args.eval_eps[1]}_provoked_false_alarm", f"provFA all@{args.eval_eps[1]}")]
    print("\nSummary: mean (std) over seeds; 'all@e'/'src@e' = recall under strong PGD")
    for kind in args.kinds:
        print(f"\n{kind}")
        print(f"{'model':5s} " + " ".join(f"{n:>16s}" for _, n in cols))
        for name in ["std", "adv"]:
            sel = [r for r in rows if r["kind"] == kind and r["model"] == name]
            cells = []
            for k, _ in cols:
                v = np.array([r[k] for r in sel], dtype=float)
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                cells.append(f"{v.mean():.3f} ({sd:.3f})")
            print(f"{name:5s} " + " ".join(f"{c:>16s}" for c in cells))
    print(f"\nWrote {os.path.join(args.out, 'evasion_seeds.csv')}")


if __name__ == "__main__":
    main()
