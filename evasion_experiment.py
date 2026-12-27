#!/usr/bin/env python3
"""
Evasion experiment (RO3 / RQ3), first version.

Question: how easily can an attacker alter attack traffic so that the firewall
calls it "normal", and does a confidence gate (send uncertain traffic from the
shallow model to the deep model) help?

Setup
  - Models: the trained shallow and deep networks (39 features, no 'id') saved by
    train_centralized_v2.py --save-models (seed-1 weights). No retraining here.
  - Attacker: white-box. Starts from real ATTACK rows of the test set and nudges
    their features to push the model toward "normal".
      fgsm : one step of size eps
      pgd  : several smaller steps, projected back into the eps-ball
    eps is measured in STANDARDIZED feature units (1.0 = one standard deviation).
    Values are clipped to the range seen in training data.
  - Feature scope:
      all    : every feature may change (strongest, least realistic)
      source : only features an attacker's own traffic can plausibly influence
               (dur, spkts, sbytes, rate, sttl, sload, sinpkt, sjit, swin, smean).
               ASSUMPTION; it ignores consistency between features (for example
               rate = bytes / duration), so even this is more generous to the
               attacker than real traffic.
  - Confidence gate: the shallow model decides; if its probability lies in
    [--low, --high] (default 0.2 to 0.8) the deep model decides instead.
  - Examples are crafted against ONE model (shallow or deep) and then tested on
    the shallow model, the deep model and the gate. The gate itself is NOT
    attacked directly (no adaptive attack yet): report that limitation.

Columns in the summary
  shallow / deep / gate recall : share of the perturbed attack rows still caught
  escalated                    : share of perturbed rows sent to the deep model
  confident_evasion            : share the shallow model calls normal with
                                 probability below --low (the gate cannot help here)

Run it from the same folder as run_experiment.py and train_centralized_v2.py:
  python evasion_experiment.py --data-dir prior_repo/data \
      --models-dir outputs/central_v2/models --out outputs/evasion

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, make_model_from_spec,
                                  read_authors_arch)

SOURCE_FEATURES = ["dur", "spkts", "sbytes", "rate", "sttl", "sload", "sinpkt", "sjit",
                   "swin", "smean"]


def load_model(kind, feature_set, models_dir, authors_dir, d):
    spec = read_authors_arch(os.path.join(authors_dir, f"{kind}_{ARCH_SOURCE[feature_set]}.h5"))
    model = make_model_from_spec(spec, d)
    model.load_state_dict(torch.load(os.path.join(models_dir, f"{feature_set}_{kind}.pt")))
    model.eval()
    return model


def prob(model, X):
    with torch.no_grad():
        return torch.sigmoid(model(X).squeeze(1))


def craft(model, X, eps, attack, mask, lo, hi, steps):
    """Push attack rows (true label 1) toward 'normal'. Returns perturbed rows."""
    ones = torch.ones(len(X))
    if attack == "fgsm":
        x = X.clone().requires_grad_(True)
        loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1), ones, reduction="sum")
        g, = torch.autograd.grad(loss, x)
        x_adv = X + eps * g.sign() * mask
    else:
        alpha = 2.5 * eps / steps
        x_adv = X.clone()
        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(model(x_adv).squeeze(1), ones,
                                                      reduction="sum")
            g, = torch.autograd.grad(loss, x_adv)
            x_adv = x_adv.detach() + alpha * g.sign() * mask
            x_adv = X + torch.clamp(x_adv - X, -eps, eps)
            x_adv = torch.min(torch.max(x_adv, lo), hi)
    return torch.min(torch.max(x_adv, lo), hi).detach()


def gate(shallow, deep, X, low, high):
    ps = prob(shallow, X)
    esc = (ps >= low) & (ps <= high)
    pf = ps.clone()
    if esc.any():
        pf[esc] = prob(deep, X[esc])
    return pf >= 0.5, esc, ps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models-dir", required=True, help="folder with 39_no_id_shallow.pt etc.")
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--pgd-steps", type=int, default=20)
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--high", type=float, default=0.8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_split(args.data_dir, "training")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    scaler = StandardScaler().fit(train[feats].values)
    Xtr = torch.tensor(scaler.transform(train[feats].values), dtype=torch.float32)
    Xte = torch.tensor(scaler.transform(test[feats].values), dtype=torch.float32)
    yte = torch.tensor(test["label"].values, dtype=torch.float32)
    lo, hi = Xtr.min(0).values, Xtr.max(0).values
    d = len(feats)

    masks = {"all": torch.ones(d),
             "source": torch.tensor([1.0 if f in SOURCE_FEATURES else 0.0 for f in feats])}
    print(f"features: {args.feature_set} ({d}); source-side features changed in 'source' scope: "
          f"{int(masks['source'].sum())}")

    shallow = load_model("shallow", args.feature_set, args.models_dir, args.authors_models_dir, d)
    deep = load_model("deep", args.feature_set, args.models_dir, args.authors_models_dir, d)

    # ---- clean reference ----
    gate_pred, esc, ps = gate(shallow, deep, Xte, args.low, args.high)
    acc = lambda pred: float((pred.float() == yte).float().mean())
    atk = yte == 1
    print("\nClean test set (no attack)")
    print(f"  accuracy: shallow={acc(prob(shallow, Xte) >= 0.5):.4f} "
          f"deep={acc(prob(deep, Xte) >= 0.5):.4f} gate={acc(gate_pred):.4f}")
    print(f"  attack recall: shallow={float((prob(shallow, Xte)[atk] >= 0.5).float().mean()):.4f} "
          f"deep={float((prob(deep, Xte)[atk] >= 0.5).float().mean()):.4f} "
          f"gate={float(gate_pred[atk].float().mean()):.4f}")
    print(f"  gate escalation rate (all clean rows): {float(esc.float().mean()):.4f}")

    Xatk = Xte[atk]
    models = {"shallow": shallow, "deep": deep}
    rows = []
    print(f"\n{'attack':5s} {'scope':6s} {'eps':>5s} {'crafted on':10s} {'shallow':>8s} "
          f"{'deep':>8s} {'gate':>8s} {'escalated':>10s} {'confident_evasion':>18s}")
    for attack in ["fgsm", "pgd"]:
        for scope in ["all", "source"]:
            for eps in args.eps:
                for target in ["shallow", "deep"]:
                    Xadv = craft(models[target], Xatk, eps, attack, masks[scope], lo, hi,
                                 args.pgd_steps)
                    gp, e, ps_adv = gate(shallow, deep, Xadv, args.low, args.high)
                    r = dict(attack=attack, scope=scope, eps=eps, crafted_on=target,
                             shallow_recall=float((prob(shallow, Xadv) >= 0.5).float().mean()),
                             deep_recall=float((prob(deep, Xadv) >= 0.5).float().mean()),
                             gate_recall=float(gp.float().mean()),
                             escalated=float(e.float().mean()),
                             confident_evasion=float((ps_adv < args.low).float().mean()))
                    rows.append(r)
                    print(f"{attack:5s} {scope:6s} {eps:5.2f} {target:10s} "
                          f"{r['shallow_recall']:8.4f} {r['deep_recall']:8.4f} "
                          f"{r['gate_recall']:8.4f} {r['escalated']:10.4f} "
                          f"{r['confident_evasion']:18.4f}", flush=True)

    with open(os.path.join(args.out, "evasion.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {os.path.join(args.out, 'evasion.csv')}")


if __name__ == "__main__":
    main()
