#!/usr/bin/env python3
"""
Poisoning experiment (RO2 / RQ2), simulated on one machine.

Setting: the same federated setup as fl_experiment.py (10 gateways, uneven
Dirichlet split, authors' model design, 39 features without 'id'). Some gateways
are MALICIOUS. We measure how much they damage the shared firewall and whether
robust server-side aggregation protects it.

Attacks (what a malicious gateway does)
  labelflip : trains on its own data with attack/normal labels swapped, then
              sends the update honestly.
  scale     : trains normally, then multiplies its update (local - global) by
              --scale (default 10) to dominate the average.

Server aggregation rules
  fedavg  : weighted average (trusts everyone; the baseline)
  median  : coordinate-wise median of all updates
  trimmed : coordinate-wise trimmed mean; drops the highest and lowest
            floor(trim_frac * n) values per coordinate (default 0.2 -> 2 each)
  krum    : picks the ONE update closest to its neighbours, assuming at most
            --krum-f attackers (default 2)

Note: trimmed and krum assume an upper bound on the number of attackers. With
3 malicious gateways and defaults (2), they are being tested beyond what they
were told to expect. That is intentional and worth reporting.

Metrics on the shared test set: accuracy, recall (attacks caught), false-alarm
rate (normal traffic wrongly flagged).

Malicious gateways are chosen at random per seed (nested: the m=1 gateway is also
malicious when m=2 or 3). The share of all training rows held by malicious
gateways is printed, because FedAvg weights gateways by data size.

Run it from the same folder as run_experiment.py, train_centralized_v2.py and
fl_experiment.py.

Quick test (about 5 minutes):
  python fl_poison.py --data-dir prior_repo/data --out outputs/poison_test \
      --kind shallow --seeds 1 --rounds 3 --malicious 0 2 \
      --attacks labelflip scale --aggregators fedavg median

Core run (roughly 2 hours for 3 seeds; results are saved after every run):
  python fl_poison.py --data-dir prior_repo/data --out outputs/poison_shallow \
      --kind shallow --seeds 3 --malicious 0 1 2 3 \
      --attacks labelflip scale --aggregators fedavg median trimmed krum

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import copy
import csv
import os
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from fl_experiment import dirichlet_partition, iid_partition, local_train
from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, evaluate,
                                  make_model_from_spec, read_authors_arch)


def aggregate(agg, U, sizes, args):
    """U: (n_clients, n_params) tensor of client models. Returns a new global vector."""
    n = U.shape[0]
    if agg == "fedavg":
        w = torch.tensor(sizes, dtype=torch.float32)
        w = w / w.sum()
        return (U * w[:, None]).sum(0)
    if agg == "median":
        s = torch.sort(U, dim=0).values
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    if agg == "trimmed":
        b = int(args.trim_frac * n)
        s = torch.sort(U, dim=0).values
        return s[b:n - b].mean(0)
    if agg == "krum":
        f = args.krum_f
        m = n - f - 2
        if m < 1:
            raise ValueError("Krum needs n >= f + 3")
        d = torch.cdist(U, U) ** 2
        scores = []
        for i in range(n):
            di = torch.cat([d[i, :i], d[i, i + 1:]])
            scores.append(torch.sort(di).values[:m].sum())
        return U[int(torch.argmin(torch.stack(scores)))]
    raise ValueError(agg)


def run_poison(agg, attack, mal_ids, init_model, parts, Xtr, ytr, Xte, yte, args, seed):
    gen = torch.Generator().manual_seed(seed)
    model = copy.deepcopy(init_model)
    sizes = [len(p) for p in parts]
    history = []
    for r in range(1, args.rounds + 1):
        g_vec = parameters_to_vector(model.parameters()).detach().clone()
        updates = []
        for k, idx in enumerate(parts):
            local = copy.deepcopy(model)
            X, y = Xtr[idx], ytr[idx]
            if k in mal_ids and attack == "labelflip":
                y = 1.0 - y
            local_train(local, X, y, args.local_epochs, args, gen)
            v = parameters_to_vector(local.parameters()).detach().clone()
            if k in mal_ids and attack == "scale":
                v = g_vec + args.scale * (v - g_vec)
            updates.append(v)
        new_vec = aggregate(agg, torch.stack(updates), sizes, args)
        vector_to_parameters(new_vec, model.parameters())
        e = evaluate(model, Xte, yte)
        fpr = e["FP"] / max(e["FP"] + e["TN"], 1)
        history.append(dict(round=r, acc=e["accuracy"], recall=e["recall"],
                            precision=e["precision"], f1=e["f1"], fpr=fpr))
        if r == 1 or r % 10 == 0 or r == args.rounds:
            print(f"      round {r:3d}: acc={e['accuracy']:.4f} recall={e['recall']:.4f} "
                  f"false_alarm={fpr:.4f}", flush=True)
    return history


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
    ap.add_argument("--malicious", type=int, nargs="+", default=[0, 1, 2, 3],
                    help="numbers of malicious gateways to test")
    ap.add_argument("--attacks", nargs="+", default=["labelflip", "scale"],
                    choices=["labelflip", "scale"])
    ap.add_argument("--aggregators", nargs="+", default=["fedavg", "median", "trimmed", "krum"],
                    choices=["fedavg", "median", "trimmed", "krum"])
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--trim-frac", type=float, default=0.2)
    ap.add_argument("--krum-f", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    train = read_split(args.data_dir, "training")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    scaler = StandardScaler().fit(train[feats].values)
    Xtr = torch.tensor(scaler.transform(train[feats].values), dtype=torch.float32)
    ytr = torch.tensor(train["label"].values, dtype=torch.float32)
    Xte = torch.tensor(scaler.transform(test[feats].values), dtype=torch.float32)
    yte = torch.tensor(test["label"].values, dtype=torch.float32)
    y_np = train["label"].values

    h5 = os.path.join(args.authors_models_dir, f"{args.kind}_{ARCH_SOURCE[args.feature_set]}.h5")
    spec = read_authors_arch(h5)
    build = lambda: make_model_from_spec(spec, len(feats))
    print(f"features={args.feature_set} model={args.kind} params="
          f"{sum(p.numel() for p in build().parameters())}")
    print(f"clients={args.clients} alpha={'IID' if args.iid else args.alpha} rounds={args.rounds} "
          f"local_epochs={args.local_epochs} scale={args.scale} trim_frac={args.trim_frac} "
          f"krum_f={args.krum_f}\n")

    final_rows, round_rows = [], []
    for seed in range(1, args.seeds + 1):
        rng = np.random.default_rng(seed)
        parts = (iid_partition(len(y_np), args.clients, rng) if args.iid
                 else dirichlet_partition(y_np, args.clients, args.alpha, rng))
        sizes = [len(p) for p in parts]
        order = np.random.default_rng(1000 + seed).permutation(args.clients).tolist()
        torch.manual_seed(seed)
        init_model = build()
        print(f"== seed {seed}: gateway rows {sizes}")
        print(f"   malicious order (first m are malicious): {order}")

        for m in args.malicious:
            mal = set(order[:m])
            share = sum(sizes[k] for k in mal) / sum(sizes)
            attacks = ["none"] if m == 0 else args.attacks
            for attack in attacks:
                for agg in args.aggregators:
                    print(f"  m={m} (holds {share:.0%} of rows) attack={attack} agg={agg}", flush=True)
                    t0 = time.perf_counter()
                    hist = run_poison(agg, attack, mal, init_model, parts, Xtr, ytr, Xte, yte,
                                      args, seed)
                    secs = time.perf_counter() - t0
                    last = hist[-1]
                    final_rows.append(dict(seed=seed, malicious=m, mal_row_share=share,
                                           attack=attack, aggregator=agg, acc=last["acc"],
                                           recall=last["recall"], precision=last["precision"],
                                           f1=last["f1"], fpr=last["fpr"], seconds=secs))
                    for h in hist:
                        round_rows.append(dict(seed=seed, malicious=m, attack=attack,
                                               aggregator=agg, **h))
                    for name, rows in [("final.csv", final_rows), ("rounds.csv", round_rows)]:
                        with open(os.path.join(args.out, name), "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                            w.writeheader()
                            w.writerows(rows)

    print("\nSummary (final round, mean +- std over seeds)")
    print(f"{'attack':10s} {'m':>2s} {'aggregator':10s} {'accuracy':>16s} {'recall':>16s} {'false alarm':>16s}")
    keys = sorted({(r["attack"], r["malicious"], r["aggregator"]) for r in final_rows},
                  key=lambda t: (t[0] != "none", t[0], t[1], args.aggregators.index(t[2])))
    for attack, m, agg in keys:
        sel = [r for r in final_rows if (r["attack"], r["malicious"], r["aggregator"]) == (attack, m, agg)]

        def ms(key):
            v = np.array([r[key] for r in sel], dtype=float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

        a, rc, fp = ms("acc"), ms("recall"), ms("fpr")
        print(f"{attack:10s} {m:2d} {agg:10s} {a[0]:.4f} +- {a[1]:.4f}  "
              f"{rc[0]:.4f} +- {rc[1]:.4f}  {fp[0]:.4f} +- {fp[1]:.4f}")
    print(f"\nWrote final.csv and rounds.csv to {args.out}")


if __name__ == "__main__":
    main()
