#!/usr/bin/env python3
"""
Federated learning experiment (RO1 / RQ1), simulated on one machine.

What it does
  1. Splits the TRAINING data across K pretend gateways (default 10).
     Non-IID split: for each class, a Dirichlet(alpha) draw decides what share of
     that class each gateway gets. Small alpha = very uneven gateways.
  2. Trains the paper's model (authors' layer design, read from their released
     files) in four ways and tests each on the shared TEST set:
       central : one model trained on ALL data (reference, same number of epochs)
       local   : each gateway trains alone; we report the average over gateways
       fedavg  : gateways train locally, the server averages the models, repeat
       fedprox : like fedavg, plus a penalty that keeps local models close to
                 the global one (strength mu)
  3. Repeats for several seeds and prints mean +- std.

Still OUR choices (not in the paper): Adam, learning rate, batch size, number of
rounds, local epochs, mu, and a fresh Adam optimizer at the start of every round.

Run it from the same folder as run_experiment.py and train_centralized_v2.py.

Quick test (a few minutes):
  python fl_experiment.py --data-dir prior_repo/data --out outputs/fl_test \
      --kind shallow --seeds 1 --rounds 3 --alpha 0.5

First real experiment:
  python fl_experiment.py --data-dir prior_repo/data --out outputs/fl_a05_deep \
      --kind deep --seeds 3 --rounds 30 --alpha 0.5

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
from torch import nn

from run_experiment import read_split
from train_centralized_v2 import (ARCH_SOURCE, FEATURE_SETS, evaluate,
                                  make_model_from_spec, read_authors_arch)


def dirichlet_partition(y, k, alpha, rng, min_size=50, tries=300):
    """Label-skew split. Returns a list of k index tensors."""
    for _ in range(tries):
        parts = [[] for _ in range(k)]
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            p = rng.dirichlet([alpha] * k)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for client, chunk in enumerate(np.split(idx, cuts)):
                parts[client] += chunk.tolist()
        if min(len(p) for p in parts) >= min_size:
            return [torch.as_tensor(np.array(p), dtype=torch.long) for p in parts]
    raise RuntimeError("Could not make a split where every gateway has at least "
                       f"{min_size} rows. Try a larger --alpha (for example 0.5).")


def iid_partition(n, k, rng):
    return [torch.as_tensor(p, dtype=torch.long) for p in np.array_split(rng.permutation(n), k)]


def local_train(model, X, y, epochs, args, gen, global_params=None, mu=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]).squeeze(1), y[idx])
            if mu > 0 and global_params is not None:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            opt.step()


def average(states, sizes):
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


def run_central(init_model, Xtr, ytr, Xte, yte, args, gen):
    m = copy.deepcopy(init_model)
    local_train(m, Xtr, ytr, args.rounds * args.local_epochs, args, gen)
    e = evaluate(m, Xte, yte)
    return e, e, []


def run_local(init_model, parts, Xtr, ytr, Xte, yte, args, gen):
    evals = []
    for idx in parts:
        m = copy.deepcopy(init_model)
        local_train(m, Xtr[idx], ytr[idx], args.rounds * args.local_epochs, args, gen)
        evals.append(evaluate(m, Xte, yte))
    keys = ["accuracy", "precision", "recall", "f1"]
    mean = {k: float(np.mean([e[k] for e in evals])) for k in keys}
    mean["acc_min"] = float(min(e["accuracy"] for e in evals))
    mean["acc_max"] = float(max(e["accuracy"] for e in evals))
    return mean, mean, []


def run_fl(mode, init_model, parts, Xtr, ytr, Xva, yva, Xte, yte, args, gen):
    model = copy.deepcopy(init_model)
    history = []
    for r in range(1, args.rounds + 1):
        gparams = [p.detach().clone() for p in model.parameters()]
        states, sizes = [], []
        for idx in parts:
            local = copy.deepcopy(model)
            local_train(local, Xtr[idx], ytr[idx], args.local_epochs, args, gen,
                        gparams if mode == "fedprox" else None,
                        args.mu if mode == "fedprox" else 0.0)
            states.append({k: v.detach().clone() for k, v in local.state_dict().items()})
            sizes.append(len(idx))
        model.load_state_dict(average(states, sizes))
        ev_va = evaluate(model, Xva, yva)
        ev_te = evaluate(model, Xte, yte)
        history.append(dict(round=r, val_acc=ev_va["accuracy"], test_acc=ev_te["accuracy"],
                            test_f1=ev_te["f1"], test_recall=ev_te["recall"],
                            test_precision=ev_te["precision"]))
        if r == 1 or r % 5 == 0 or r == args.rounds:
            print(f"    {mode} round {r:3d}: val_acc={ev_va['accuracy']:.4f} "
                  f"test_acc={ev_te['accuracy']:.4f} test_recall={ev_te['recall']:.4f}", flush=True)
    best = max(range(len(history)), key=lambda i: history[i]["val_acc"])
    final, chosen = history[-1], history[best]
    as_eval = lambda h: dict(accuracy=h["test_acc"], precision=h["test_precision"],
                             recall=h["test_recall"], f1=h["test_f1"], best_round=h["round"])
    return as_eval(final), as_eval(chosen), history


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5")
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="39_no_id")
    ap.add_argument("--kind", choices=["shallow", "deep"], default="shallow")
    ap.add_argument("--modes", nargs="+", default=["central", "local", "fedavg", "fedprox"],
                    choices=["central", "local", "fedavg", "fedprox"])
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha (small = more uneven)")
    ap.add_argument("--iid", action="store_true", help="even random split instead of Dirichlet")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx strength")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    train = read_split(args.data_dir, "training")
    val = read_split(args.data_dir, "validation")
    test = read_split(args.data_dir, "testing")
    feats = FEATURE_SETS[args.feature_set]
    scaler = StandardScaler().fit(train[feats].values)

    def prep(df):
        return (torch.tensor(scaler.transform(df[feats].values), dtype=torch.float32),
                torch.tensor(df["label"].values, dtype=torch.float32))

    Xtr, ytr = prep(train)
    Xva, yva = prep(val)
    Xte, yte = prep(test)
    y_np = train["label"].values

    h5 = os.path.join(args.authors_models_dir, f"{args.kind}_{ARCH_SOURCE[args.feature_set]}.h5")
    spec = read_authors_arch(h5)

    def build():
        return make_model_from_spec(spec, len(feats))

    n_params = sum(p.numel() for p in build().parameters())
    print(f"features={args.feature_set} ({len(feats)})  model={args.kind}  params={n_params}")
    print(f"clients={args.clients}  split={'IID' if args.iid else f'Dirichlet alpha={args.alpha}'}  "
          f"rounds={args.rounds}  local_epochs={args.local_epochs}  mu={args.mu}")
    print(f"communication per round: {n_params * 4 / 1024:.1f} KiB per gateway upload, "
          f"{n_params * 4 * args.clients / 1024:.1f} KiB for all {args.clients} gateways "
          f"(float32 weights)\n")

    partition_rows, round_rows, final_rows = [], [], []
    for seed in range(1, args.seeds + 1):
        rng = np.random.default_rng(seed)
        parts = (iid_partition(len(y_np), args.clients, rng) if args.iid
                 else dirichlet_partition(y_np, args.clients, args.alpha, rng))
        for c, idx in enumerate(parts):
            share = float(y_np[idx.numpy()].mean())
            partition_rows.append(dict(seed=seed, client=c, rows=len(idx), attack_share=share))
        print(f"== seed {seed}: gateway sizes and attack share")
        for r in partition_rows[-args.clients:]:
            print(f"   gateway {r['client']}: rows={r['rows']:6d}  attack share={r['attack_share']:.2f}")

        torch.manual_seed(seed)
        init_model = build()
        gen = torch.Generator().manual_seed(seed)

        for mode in args.modes:
            t0 = time.perf_counter()
            if mode == "central":
                final, chosen, hist = run_central(init_model, Xtr, ytr, Xte, yte, args, gen)
            elif mode == "local":
                final, chosen, hist = run_local(init_model, parts, Xtr, ytr, Xte, yte, args, gen)
            else:
                final, chosen, hist = run_fl(mode, init_model, parts, Xtr, ytr, Xva, yva,
                                             Xte, yte, args, gen)
            secs = time.perf_counter() - t0
            print(f"  {mode:8s} seed={seed}  acc={final['accuracy']:.4f}  f1={final['f1']:.4f}  "
                  f"recall={final['recall']:.4f}  ({secs:.0f}s)", flush=True)
            for h in hist:
                round_rows.append(dict(seed=seed, mode=mode, **h))
            final_rows.append(dict(seed=seed, mode=mode, acc=final["accuracy"], f1=final["f1"],
                                   recall=final["recall"], precision=final["precision"],
                                   acc_bestval_round=chosen["accuracy"],
                                   bestval_round=chosen.get("best_round", args.rounds),
                                   acc_min_client=final.get("acc_min", ""),
                                   acc_max_client=final.get("acc_max", ""), seconds=secs))

            # write after every run so nothing is lost
            for name, rows in [("partition.csv", partition_rows), ("rounds.csv", round_rows),
                               ("final.csv", final_rows)]:
                if rows:
                    with open(os.path.join(args.out, name), "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)

    print("\nSummary (test set, mean +- std over seeds, final round)")
    print(f"{'mode':8s} {'accuracy':>16s} {'f1':>16s} {'recall':>16s} {'acc@best-val round':>20s}")
    for mode in args.modes:
        sel = [r for r in final_rows if r["mode"] == mode]

        def ms(key):
            v = np.array([r[key] for r in sel], dtype=float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

        a, f, rc, ab = ms("acc"), ms("f1"), ms("recall"), ms("acc_bestval_round")
        print(f"{mode:8s} {a[0]:.4f} +- {a[1]:.4f}  {f[0]:.4f} +- {f[1]:.4f}  "
              f"{rc[0]:.4f} +- {rc[1]:.4f}  {ab[0]:.4f} +- {ab[1]:.4f}")
    print("\n(local = average over the gateways; each gateway tested on the same shared test set)")
    print(f"Wrote partition.csv, rounds.csv, final.csv to {args.out}")


if __name__ == "__main__":
    main()
