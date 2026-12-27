#!/usr/bin/env python3
"""
Adversarial training (centralized first step of RQ3's defence).

Trains the authors' architecture from scratch, but during training a random share
(--adv-frac) of the ATTACK rows in each batch is replaced by a PGD-perturbed
version (made against the current model, strength --eps-train, scope --scope).
Early stopping uses a validation set whose attack rows are perturbed the same way.

Then it compares the STANDARD model (from train_centralized_v2.py --save-models)
with the adversarially trained one: clean accuracy, recall, false-alarm rate, and
recall under white-box PGD for several eps and both feature scopes (same attack
code as evasion_experiment.py).

Run from the project folder (needs run_experiment.py, train_centralized_v2.py and
evasion_experiment.py next to it):
  python adv_training.py --data-dir prior_repo/data --models-dir outputs/central_v2/models \
      --out outputs/adv_shallow --kinds shallow

Other settings to try later: --eps-train 0.25, --scope source, --kinds deep.

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from evasion_experiment import SOURCE_FEATURES, craft, load_model, prob
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, make_model_from_spec,
                                  read_authors_arch)


def adv_train(spec, d, Xtr, ytr, Xva, yva, mask, lo, hi, args, seed):
    torch.manual_seed(seed)
    model = make_model_from_spec(spec, d)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(args.epochs):
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = Xtr[idx].clone(), ytr[idx]
            sel = (yb == 1) & (torch.rand(len(yb), generator=gen) < args.adv_frac)
            if sel.any():
                model.eval()
                xb[sel] = craft(model, xb[sel], args.eps_train, "pgd", mask, lo, hi,
                                args.train_pgd_steps)
            model.train()
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()
        model.eval()
        xv = Xva.clone()
        sv = yva == 1
        xv[sv] = craft(model, Xva[sv], args.eps_train, "pgd", mask, lo, hi, args.train_pgd_steps)
        with torch.no_grad():
            vloss = loss_fn(model(xv).squeeze(1), yva).item()
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
        print(f"    epoch {epoch + 1:3d} adversarial val loss {vloss:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model


def assess(model, Xte, yte, masks, lo, hi, eps_list, steps):
    atk = yte == 1
    p = prob(model, Xte)
    pred = p >= 0.5
    out = dict(acc=float((pred.float() == yte).float().mean()),
               recall=float(pred[atk].float().mean()),
               false_alarm=float(pred[~atk].float().mean()), adv={})
    Xatk = Xte[atk]
    for scope, mask in masks.items():
        for eps in eps_list:
            xa = craft(model, Xatk, eps, "pgd", mask, lo, hi, steps)
            out["adv"][(scope, eps)] = float((prob(model, xa) >= 0.5).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--kinds", nargs="+", default=["shallow"], choices=["shallow", "deep"])
    ap.add_argument("--scope", choices=["all", "source"], default="all", help="scope used in training")
    ap.add_argument("--eps-train", type=float, default=0.1)
    ap.add_argument("--adv-frac", type=float, default=0.5)
    ap.add_argument("--train-pgd-steps", type=int, default=5)
    ap.add_argument("--eval-pgd-steps", type=int, default=20)
    ap.add_argument("--eval-eps", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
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
        print(f"\n== {kind}: adversarial training (scope={args.scope}, eps_train={args.eps_train}, "
              f"adv_frac={args.adv_frac})")
        spec = read_authors_arch(os.path.join(args.authors_models_dir,
                                              f"{kind}_{ARCH_SOURCE[args.feature_set]}.h5"))
        std = load_model(kind, args.feature_set, args.models_dir, args.authors_models_dir, d)
        at = adv_train(spec, d, Xtr, ytr, Xva, yva, masks[args.scope], lo, hi, args, args.seed)
        torch.save(at.state_dict(), os.path.join(args.out, f"{args.feature_set}_{kind}_advtrained.pt"))

        res = {"standard": assess(std, Xte, yte, masks, lo, hi, args.eval_eps, args.eval_pgd_steps),
               "adv-trained": assess(at, Xte, yte, masks, lo, hi, args.eval_eps,
                                     args.eval_pgd_steps)}
        print(f"\n{kind}: clean test set")
        for name, r in res.items():
            print(f"  {name:12s} accuracy={r['acc']:.4f} recall={r['recall']:.4f} "
                  f"false_alarm={r['false_alarm']:.4f}")
        print(f"\n{kind}: attack recall under white-box PGD (higher is better)")
        print(f"  {'scope':7s} {'eps':>5s} {'standard':>9s} {'adv-trained':>12s}")
        for scope in masks:
            for eps in args.eval_eps:
                a, b = res["standard"]["adv"][(scope, eps)], res["adv-trained"]["adv"][(scope, eps)]
                print(f"  {scope:7s} {eps:5.2f} {a:9.4f} {b:12.4f}")
                rows.append(dict(kind=kind, scope=scope, eps=eps, standard_recall=a,
                                 advtrained_recall=b, std_clean_acc=res["standard"]["acc"],
                                 at_clean_acc=res["adv-trained"]["acc"],
                                 std_false_alarm=res["standard"]["false_alarm"],
                                 at_false_alarm=res["adv-trained"]["false_alarm"],
                                 train_scope=args.scope, eps_train=args.eps_train))

    with open(os.path.join(args.out, "adv_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {os.path.join(args.out, 'adv_results.csv')}")


if __name__ == "__main__":
    main()
