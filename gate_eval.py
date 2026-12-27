#!/usr/bin/env python3
"""
Confidence gate under attack (RQ3), with and without adversarial training.

Gate = the shallow model decides; if its probability is in [low, high] the deep
model decides instead.

Variants
  G0 : standard shallow  -> standard deep
  G1 : adversarially trained shallow (adv_training_v2.py) -> standard deep

Attacks (white-box PGD on attack rows, 20 steps; eps in standardized units)
  primary-only : crafted against the shallow model that sits in front of the gate
  gate-aware   : crafted against a SMOOTH copy of the whole gate (the hard band
                 is replaced by a sigmoid so gradients exist), then tested on the
                 real hard gate

Columns
  primary    : recall of the shallow model alone under the primary-only attack
  gate/prim  : recall of the real gate under the primary-only attack
  gate/aware : recall of the real gate under the gate-aware attack
  esc/aware  : share of gate-aware examples that were escalated to the deep model

Run from the project folder (needs run_experiment.py, train_centralized_v2.py,
evasion_experiment.py, adv_training_v2.py):
  python gate_eval.py --data-dir prior_repo/data --models-dir outputs/central_v2/models \
      --adv-model outputs/adv2_shallow/39_no_id_shallow_adv2.pt --out outputs/gate

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os

import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from adv_training_v2 import pgd
from evasion_experiment import SOURCE_FEATURES, gate, load_model, prob
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, make_model_from_spec,
                                  read_authors_arch)


class SoftGate(nn.Module):
    """Differentiable version of the gate; returns a logit of shape (n, 1)."""

    def __init__(self, shallow, deep, low, high, k=20.0):
        super().__init__()
        self.shallow, self.deep, self.low, self.high, self.k = shallow, deep, low, high, k

    def forward(self, x):
        ps = torch.sigmoid(self.shallow(x).squeeze(1))
        pd = torch.sigmoid(self.deep(x).squeeze(1))
        w = torch.sigmoid(self.k * (ps - self.low)) * torch.sigmoid(self.k * (self.high - ps))
        p = (w * pd + (1 - w) * ps).clamp(1e-6, 1 - 1e-6)
        return torch.log(p / (1 - p)).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--adv-model", required=True, help="adversarially trained shallow .pt")
    ap.add_argument("--adv-deep", default=None,
                    help="optional adversarially trained deep .pt (adds variant G2: adv shallow -> adv deep)")
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--high", type=float, default=0.8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_split(args.data_dir, "training")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    d = len(feats)
    scaler = StandardScaler().fit(train[feats].values)
    Xtr = torch.tensor(scaler.transform(train[feats].values), dtype=torch.float32)
    Xte = torch.tensor(scaler.transform(test[feats].values), dtype=torch.float32)
    yte = torch.tensor(test["label"].values, dtype=torch.float32)
    lo, hi = Xtr.min(0).values, Xtr.max(0).values
    masks = {"all": torch.ones(d),
             "source": torch.tensor([1.0 if f in SOURCE_FEATURES else 0.0 for f in feats])}

    std_shallow = load_model("shallow", args.feature_set, args.models_dir,
                             args.authors_models_dir, d)
    deep = load_model("deep", args.feature_set, args.models_dir, args.authors_models_dir, d)
    spec = read_authors_arch(os.path.join(args.authors_models_dir,
                                          f"shallow_{ARCH_SOURCE[args.feature_set]}.h5"))
    adv_shallow = make_model_from_spec(spec, d)
    adv_shallow.load_state_dict(torch.load(args.adv_model))
    adv_shallow.eval()
    variants = {"G0 (std shallow)": (std_shallow, deep), "G1 (adv shallow)": (adv_shallow, deep)}
    if args.adv_deep:
        spec_d = read_authors_arch(os.path.join(args.authors_models_dir,
                                                f"deep_{ARCH_SOURCE[args.feature_set]}.h5"))
        adv_deep = make_model_from_spec(spec_d, d)
        adv_deep.load_state_dict(torch.load(args.adv_deep))
        adv_deep.eval()
        variants["G2 (adv both)"] = (adv_shallow, adv_deep)

    atk = yte == 1
    Xa = Xte[atk]
    ya = torch.ones(len(Xa))

    print("Clean test set")
    for name, (sh, dp) in variants.items():
        gp, esc, _ = gate(sh, dp, Xte, args.low, args.high)
        print(f"  {name:18s} accuracy={float((gp.float() == yte).float().mean()):.4f} "
              f"recall={float(gp[atk].float().mean()):.4f} "
              f"false_alarm={float(gp[~atk].float().mean()):.4f} "
              f"escalation={float(esc.float().mean()):.4f}")

    rows = []
    print(f"\n{'variant':18s} {'scope':6s} {'eps':>5s} {'primary':>8s} {'gate/prim':>10s} "
          f"{'gate/aware':>11s} {'esc/aware':>10s}")
    for name, (sh, dp) in variants.items():
        soft = SoftGate(sh, dp, args.low, args.high)
        for scope, mask in masks.items():
            for eps in args.eps:
                xp = pgd(sh, Xa, ya, eps, mask, lo, hi, args.steps)
                prim = float((prob(sh, xp) >= 0.5).float().mean())
                gprim = float(gate(sh, dp, xp, args.low, args.high)[0].float().mean())
                xg = pgd(soft, Xa, ya, eps, mask, lo, hi, args.steps)
                gp, esc, _ = gate(sh, dp, xg, args.low, args.high)
                gaware, escr = float(gp.float().mean()), float(esc.float().mean())
                print(f"{name:18s} {scope:6s} {eps:5.2f} {prim:8.3f} {gprim:10.3f} "
                      f"{gaware:11.3f} {escr:10.3f}", flush=True)
                rows.append(dict(variant=name, scope=scope, eps=eps, primary_recall=prim,
                                 gate_recall_primary_attack=gprim, gate_recall_aware_attack=gaware,
                                 escalated_aware=escr))

    with open(os.path.join(args.out, "gate_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {os.path.join(args.out, 'gate_eval.csv')}")


if __name__ == "__main__":
    main()
