#!/usr/bin/env python3
"""
Federated adversarial training (RQ3 defence in the federated setting).

Same federated setup as fl_experiment.py (10 gateways, uneven Dirichlet split,
authors' architecture, 39 features without 'id', FedAvg). Two modes are compared:

  fedavg : normal local training (reference)
  fat    : each gateway trains on a mix of clean and PGD-perturbed rows of BOTH
           classes (adv_frac of the rows, strength eps_train, all features),
           then the server averages as usual

The final global model of each mode is tested on the shared test set: clean
accuracy / recall / false alarms, and recall under white-box PGD (strong attack:
50 steps, 5 restarts), provoked false alarms and a random-noise check, using the
same assessment code as adv_training_v2.py.

Run from the project folder (needs run_experiment.py, train_centralized_v2.py,
fl_experiment.py, evasion_experiment.py, adv_training_v2.py).

Quick test (a few minutes):
  python fl_adv.py --data-dir prior_repo/data --out outputs/fat_test --seeds 1 --rounds 3

Real run (roughly 25 to 40 minutes for 3 seeds; results saved after every run):
  python fl_adv.py --data-dir prior_repo/data --out outputs/fat_shallow --seeds 3

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import copy
import csv
import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from adv_training_v2 import assess, pgd
from evasion_experiment import SOURCE_FEATURES
from fl_experiment import average, dirichlet_partition, iid_partition, local_train
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, evaluate, make_model_from_spec,
                                  read_authors_arch)


def local_adv_train(model, X, y, epochs, args, gen, mask, lo, hi):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = X[idx].clone(), y[idx]
            sel = torch.rand(len(yb), generator=gen) < args.adv_frac
            if sel.any():
                model.eval()
                xb[sel] = pgd(model, xb[sel], yb[sel], args.eps_train, mask, lo, hi,
                              args.train_pgd_steps)
            model.train()
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()


def run(mode, init_model, parts, Xtr, ytr, Xte, yte, mask, lo, hi, args, seed):
    gen = torch.Generator().manual_seed(seed)
    model = copy.deepcopy(init_model)
    sizes = [len(p) for p in parts]
    for r in range(1, args.rounds + 1):
        states = []
        for idx in parts:
            local = copy.deepcopy(model)
            if mode == "fat":
                local_adv_train(local, Xtr[idx], ytr[idx], args.local_epochs, args, gen,
                                mask, lo, hi)
            else:
                local_train(local, Xtr[idx], ytr[idx], args.local_epochs, args, gen)
            states.append({k: v.detach().clone() for k, v in local.state_dict().items()})
        model.load_state_dict(average(states, sizes))
        if r == 1 or r % 10 == 0 or r == args.rounds:
            e = evaluate(model, Xte, yte)
            print(f"      {mode} round {r:3d}: clean acc={e['accuracy']:.4f} "
                  f"recall={e['recall']:.4f}", flush=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--kind", choices=["shallow", "deep"], default="shallow")
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--iid", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-train", type=float, default=0.1)
    ap.add_argument("--adv-frac", type=float, default=0.5)
    ap.add_argument("--train-pgd-steps", type=int, default=5)
    ap.add_argument("--eval-eps", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--modes", nargs="+", default=["fedavg", "fat"], choices=["fedavg", "fat"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_split(args.data_dir, "training")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    d = len(feats)
    scaler = StandardScaler().fit(train[feats].values)
    Xtr = torch.tensor(scaler.transform(train[feats].values), dtype=torch.float32)
    ytr = torch.tensor(train["label"].values, dtype=torch.float32)
    Xte = torch.tensor(scaler.transform(test[feats].values), dtype=torch.float32)
    yte = torch.tensor(test["label"].values, dtype=torch.float32)
    lo, hi = Xtr.min(0).values, Xtr.max(0).values
    masks = {"all": torch.ones(d),
             "source": torch.tensor([1.0 if f in SOURCE_FEATURES else 0.0 for f in feats])}
    y_np = train["label"].values
    spec = read_authors_arch(os.path.join(args.authors_models_dir,
                                          f"{args.kind}_{ARCH_SOURCE[args.feature_set]}.h5"))

    rows = []
    for seed in range(1, args.seeds + 1):
        rng = np.random.default_rng(seed)
        parts = (iid_partition(len(y_np), args.clients, rng) if args.iid
                 else dirichlet_partition(y_np, args.clients, args.alpha, rng))
        torch.manual_seed(seed)
        init_model = make_model_from_spec(spec, d)
        print(f"== seed {seed}: gateway rows {[len(p) for p in parts]}")
        for mode in args.modes:
            print(f"  mode={mode}", flush=True)
            model = run(mode, init_model, parts, Xtr, ytr, Xte, yte, masks["all"], lo, hi,
                        args, seed)
            res = assess(model, Xte, yte, masks, lo, hi, args.eval_eps, lo, hi)
            print(f"  -> {mode} seed {seed}: clean acc={res['acc']:.4f} recall={res['recall']:.4f} "
                  f"false_alarm={res['false_alarm']:.4f}", flush=True)
            row = dict(seed=seed, mode=mode, acc=res["acc"], recall=res["recall"],
                       false_alarm=res["false_alarm"])
            for (scope, eps), v in res["rows"].items():
                for k, val in v.items():
                    row[f"{scope}_{eps}_{k}"] = val
            rows.append(row)
            with open(os.path.join(args.out, "fat_results.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    cols = [("acc", "clean acc"), ("recall", "clean recall"), ("false_alarm", "clean FA")]
    cols += [(f"all_{e}_recall_strong", f"all@{e}") for e in args.eval_eps]
    cols += [(f"source_{e}_recall_strong", f"src@{e}") for e in args.eval_eps]
    cols += [(f"all_{args.eval_eps[1]}_provoked_false_alarm", f"provFA all@{args.eval_eps[1]}")]
    print("\nSummary (mean over seeds; 'all@e' and 'src@e' = recall under strong PGD)")
    print(f"{'mode':7s} " + " ".join(f"{n:>13s}" for _, n in cols))
    for mode in args.modes:
        sel = [r for r in rows if r["mode"] == mode]
        vals = [np.mean([r[k] for r in sel]) for k, _ in cols]
        print(f"{mode:7s} " + " ".join(f"{v:13.4f}" for v in vals))
    print(f"\nWrote {os.path.join(args.out, 'fat_results.csv')}")


if __name__ == "__main__":
    main()
