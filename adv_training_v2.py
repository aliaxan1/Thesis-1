#!/usr/bin/env python3
"""
Adversarial training, version 2 (fixes the suspected shortcut in version 1).

Changes from adv_training.py
  1. Training perturbs rows of BOTH classes (attack rows are pushed toward
     "normal", normal rows toward "attack"), so "this row was perturbed" no longer
     tells the model which class it is.
  2. Stronger attack at test time: 50 PGD steps with 5 random restarts ("strong"),
     next to the 20-step single-start attack ("pgd20").
  3. Provoked false alarms: the attacker perturbs NORMAL rows to make the firewall
     raise alarms.
  4. Random-noise sanity check: same-size random noise (no gradient). If the
     adversarially trained model reacts to noise (more false alarms or recall
     jumping up), it has learned a shortcut.

Run from the project folder (needs run_experiment.py, train_centralized_v2.py,
evasion_experiment.py):
  python adv_training_v2.py --data-dir prior_repo/data --models-dir outputs/central_v2/models \
      --out outputs/adv2_shallow --kinds shallow

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os

import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn

from evasion_experiment import SOURCE_FEATURES, load_model, prob
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, make_model_from_spec,
                                  read_authors_arch)


def pgd(model, X, y, eps, mask, lo, hi, steps, restarts=1):
    """Perturb X to INCREASE the loss of the true labels y; keep the strongest restart."""
    best_x = X.clone()
    best_loss = torch.full((len(X),), -1.0)
    for r in range(restarts):
        if r == 0:
            x_adv = X.clone()
        else:
            x_adv = X + (torch.rand_like(X) * 2 - 1) * eps * mask
            x_adv = torch.min(torch.max(x_adv, lo), hi)
        alpha = 2.5 * eps / steps
        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(model(x_adv).squeeze(1), y, reduction="sum")
            g, = torch.autograd.grad(loss, x_adv)
            x_adv = x_adv.detach() + alpha * g.sign() * mask
            x_adv = X + torch.clamp(x_adv - X, -eps, eps)
            x_adv = torch.min(torch.max(x_adv, lo), hi)
        with torch.no_grad():
            l = F.binary_cross_entropy_with_logits(model(x_adv).squeeze(1), y, reduction="none")
        better = l > best_loss
        best_x[better], best_loss[better] = x_adv[better], l[better]
    return best_x.detach()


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
            sel = torch.rand(len(yb), generator=gen) < args.adv_frac  # BOTH classes
            if sel.any():
                model.eval()
                xb[sel] = pgd(model, xb[sel], yb[sel], args.eps_train, mask, lo, hi,
                              args.train_pgd_steps)
            model.train()
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()
        model.eval()
        xv = pgd(model, Xva, yva, args.eps_train, mask, lo, hi, args.train_pgd_steps)
        with torch.no_grad():
            vloss = loss_fn(model(xv).squeeze(1), yva).item()
        print(f"    epoch {epoch + 1:3d} adversarial val loss {vloss:.4f}", flush=True)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def assess(model, Xte, yte, masks, lo, hi, eps_list, lo_b, hi_b):
    atk = yte == 1
    Xa, Xn = Xte[atk], Xte[~atk]
    ya, yn = torch.ones(len(Xa)), torch.zeros(len(Xn))
    pred = prob(model, Xte) >= 0.5
    out = dict(acc=float((pred.float() == yte).float().mean()),
               recall=float(pred[atk].float().mean()),
               false_alarm=float(pred[~atk].float().mean()), rows={})
    for scope, mask in masks.items():
        for eps in eps_list:
            r20 = float((prob(model, pgd(model, Xa, ya, eps, mask, lo, hi, 20)) >= 0.5).float().mean())
            rst = float((prob(model, pgd(model, Xa, ya, eps, mask, lo, hi, 50, 5)) >= 0.5).float().mean())
            fap = float((prob(model, pgd(model, Xn, yn, eps, mask, lo, hi, 20)) >= 0.5).float().mean())
            noise = lambda X: torch.min(torch.max(X + (torch.rand_like(X) * 2 - 1) * eps * mask,
                                                  lo), hi)
            torch.manual_seed(0)
            rn = float((prob(model, noise(Xa)) >= 0.5).float().mean())
            fn = float((prob(model, noise(Xn)) >= 0.5).float().mean())
            out["rows"][(scope, eps)] = dict(recall_pgd20=r20, recall_strong=rst,
                                             provoked_false_alarm=fap, noise_recall=rn,
                                             noise_false_alarm=fn)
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
    ap.add_argument("--scope", choices=["all", "source"], default="all")
    ap.add_argument("--eps-train", type=float, default=0.1)
    ap.add_argument("--adv-frac", type=float, default=0.5)
    ap.add_argument("--train-pgd-steps", type=int, default=5)
    ap.add_argument("--eval-eps", type=float, nargs="+", default=[0.1, 0.25, 0.5])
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

    csv_rows = []
    for kind in args.kinds:
        print(f"\n== {kind}: adversarial training v2 (scope={args.scope}, "
              f"eps_train={args.eps_train}, adv_frac={args.adv_frac}, both classes)")
        spec = read_authors_arch(os.path.join(args.authors_models_dir,
                                              f"{kind}_{ARCH_SOURCE[args.feature_set]}.h5"))
        std = load_model(kind, args.feature_set, args.models_dir, args.authors_models_dir, d)
        at = adv_train(spec, d, Xtr, ytr, Xva, yva, masks[args.scope], lo, hi, args, args.seed)
        torch.save(at.state_dict(), os.path.join(args.out, f"{args.feature_set}_{kind}_adv2.pt"))
        res = {"std": assess(std, Xte, yte, masks, lo, hi, args.eval_eps, lo, hi),
               "adv": assess(at, Xte, yte, masks, lo, hi, args.eval_eps, lo, hi)}

        print(f"\n{kind}: clean test set")
        for n, r in res.items():
            print(f"  {n:4s} accuracy={r['acc']:.4f} recall={r['recall']:.4f} "
                  f"false_alarm={r['false_alarm']:.4f}")
        print(f"\n{kind}: (std = standard model, adv = adversarially trained)")
        print(f"{'scope':6s} {'eps':>5s} | {'recall pgd20':>14s} | {'recall strong':>14s} | "
              f"{'provoked FA':>14s} | {'noise recall':>14s} | {'noise FA':>14s}")
        print(f"{'':6s} {'':>5s} | {'std':>6s} {'adv':>7s} | {'std':>6s} {'adv':>7s} | "
              f"{'std':>6s} {'adv':>7s} | {'std':>6s} {'adv':>7s} | {'std':>6s} {'adv':>7s}")
        for scope in masks:
            for eps in args.eval_eps:
                a, b = res["std"]["rows"][(scope, eps)], res["adv"]["rows"][(scope, eps)]
                ks = ["recall_pgd20", "recall_strong", "provoked_false_alarm", "noise_recall",
                      "noise_false_alarm"]
                print(f"{scope:6s} {eps:5.2f} | " + " | ".join(f"{a[k]:6.3f} {b[k]:7.3f}" for k in ks))
                csv_rows.append(dict(kind=kind, scope=scope, eps=eps, train_scope=args.scope,
                                     eps_train=args.eps_train,
                                     **{f"std_{k}": a[k] for k in ks},
                                     **{f"adv_{k}": b[k] for k in ks},
                                     std_clean_acc=res["std"]["acc"], adv_clean_acc=res["adv"]["acc"],
                                     std_clean_recall=res["std"]["recall"],
                                     adv_clean_recall=res["adv"]["recall"]))

    with open(os.path.join(args.out, "adv2_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nWrote {os.path.join(args.out, 'adv2_results.csv')}")


if __name__ == "__main__":
    main()
