#!/usr/bin/env python3
"""
Centralized baselines, version 2.

Same as train_centralized.py, with one important addition: --arch authors
(the default) copies the layer sizes, ACTIVATION FUNCTIONS and DROPOUT RATES
from the authors' released Keras model files, so that our PyTorch models have
the same design as theirs. --arch ours keeps the settings of version 1
(ReLU everywhere, dropout 0.1).

Feature sets:
  20          the authors' 20-feature list (no 'id')  -> uses the authors' *_20 architecture
  40_with_id  the authors' 40-feature list (has 'id') -> uses the authors' *_40 architecture
  39_no_id    the 40-feature list without 'id'        -> uses the authors' *_40 architecture

Still OUR choices (not in the released model files): optimizer (Adam), learning
rate, batch size, number of epochs, early stopping rule, and the negative slope
of leaky ReLU (we use 0.2, the Keras default; not confirmed for the authors).

Run it from the same folder as run_experiment.py.

Quick check against the paper (about 10 minutes):
  python train_centralized_v2.py --data-dir prior_repo/data --out outputs/central_v2_test \
      --feature-sets 40_with_id --seeds 2 --epochs 60

Full run:
  python train_centralized_v2.py --data-dir prior_repo/data --out outputs/central_v2 \
      --epochs 100 --save-models

NOTE: written without access to your data and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from run_experiment import FEATURES20, FEATURES40, read_split

FEATURES39 = [f for f in FEATURES40 if f != "id"]
FEATURE_SETS = {"20": FEATURES20, "40_with_id": FEATURES40, "39_no_id": FEATURES39}
ARCH_SOURCE = {"20": "20", "40_with_id": "40", "39_no_id": "40"}
KINDS = ["shallow", "deep"]

LEAKY_SLOPE = 0.2  # Keras default for 'leaky_relu'; assumption for the authors' models


def activation_module(name):
    table = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "leaky_relu": nn.LeakyReLU(LEAKY_SLOPE),
        "elu": nn.ELU(),
        "selu": nn.SELU(),
        "sigmoid": nn.Sigmoid(),
        "swish": nn.SiLU(),
        "silu": nn.SiLU(),
        "gelu": nn.GELU(),
        "linear": nn.Identity(),
        None: nn.Identity(),
    }
    if name not in table:
        raise ValueError(f"Unknown activation in authors' model: {name}")
    return table[name]


def read_authors_arch(h5_path):
    """Return a list of hidden-layer specs [{'units','act','drop'}, ...] from a Keras .h5 file."""
    import tensorflow as tf  # imported here so the rest of the script does not need it
    model = tf.keras.models.load_model(h5_path, compile=False)
    spec = []
    for layer in model.layers:
        cfg = layer.get_config()
        cls = layer.__class__.__name__
        if cls == "Dense":
            spec.append({"units": cfg["units"], "act": cfg.get("activation"), "drop": 0.0})
        elif cls == "Dropout" and spec:
            spec[-1]["drop"] = float(cfg.get("rate", 0.0))
    # last Dense is the 1-unit sigmoid output; the sigmoid is applied inside the loss
    assert spec[-1]["units"] == 1, "expected a single-unit output layer"
    return spec[:-1]


def describe(spec):
    return " | ".join(f"{s['units']}:{s['act']}:drop{s['drop']}" for s in spec)


def make_model_from_spec(spec, d):
    layers, prev = [], d
    for s in spec:
        layers += [nn.Linear(prev, s["units"]), activation_module(s["act"])]
        if s["drop"] > 0:
            layers.append(nn.Dropout(s["drop"]))
        prev = s["units"]
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def make_model_ours(kind, d, dropout):
    if kind == "shallow":
        layers = [nn.Linear(d, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 1)]
    else:
        layers, prev = [], d
        for s in [256, 128, 64, 32, 16, 8, 4]:
            layers += [nn.Linear(prev, s), nn.ReLU()]
            if s >= 16:
                layers.append(nn.Dropout(dropout))
            prev = s
        layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_one(build_model, Xtr, ytr, Xva, yva, args, seed):
    torch.manual_seed(seed)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    best, best_state, bad, epochs_run = float("inf"), None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]).squeeze(1), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva).squeeze(1), yva).item()
        epochs_run = epoch + 1
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, epochs_run, best


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(X).squeeze(1)).numpy()
    yt = y.numpy().astype(int)
    pred = (p >= 0.5).astype(int)
    TP = int(((pred == 1) & (yt == 1)).sum())
    TN = int(((pred == 0) & (yt == 0)).sum())
    FP = int(((pred == 1) & (yt == 0)).sum())
    FN = int(((pred == 0) & (yt == 1)).sum())
    acc = (TP + TN) / len(yt)
    prec = TP / (TP + FP) if (TP + FP) else 0.0
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1,
                roc_auc=float(roc_auc_score(yt, p)), TN=TN, FP=FP, FN=FN, TP=TP)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["authors", "ours"], default="authors")
    ap.add_argument("--authors-models-dir", default="outputs/id_check/models_h5",
                    help="folder with deep_40.h5, shallow_40.h5, deep_20.h5, shallow_20.h5")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (1..N)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1, help="only used with --arch ours")
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS),
                    choices=list(FEATURE_SETS))
    ap.add_argument("--save-models", action="store_true",
                    help="save the seed-1 weights of each model (needed later for federated work)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    train = read_split(args.data_dir, "training")
    val = read_split(args.data_dir, "validation")
    test = read_split(args.data_dir, "testing")
    print(f"rows: train={len(train)} val={len(val)} test={len(test)}")
    print(f"architecture source: {args.arch}")

    rows = []
    for fs in args.feature_sets:
        feats = FEATURE_SETS[fs]
        scaler = StandardScaler().fit(train[feats].values)

        def prep(df):
            X = torch.tensor(scaler.transform(df[feats].values), dtype=torch.float32)
            y = torch.tensor(df["label"].values, dtype=torch.float32)
            return X, y

        Xtr, ytr = prep(train)
        Xva, yva = prep(val)
        Xte, yte = prep(test)

        for kind in KINDS:
            if args.arch == "authors":
                h5 = os.path.join(args.authors_models_dir, f"{kind}_{ARCH_SOURCE[fs]}.h5")
                spec = read_authors_arch(h5)
                print(f"\n[{fs} / {kind}] authors' design from {h5}:\n   {describe(spec)}")

                def build(spec=spec, d=len(feats)):
                    return make_model_from_spec(spec, d)
            else:
                def build(kind=kind, d=len(feats)):
                    return make_model_ours(kind, d, args.dropout)

            for seed in range(1, args.seeds + 1):
                t0 = time.perf_counter()
                model, epochs_run, best_val = train_one(build, Xtr, ytr, Xva, yva, args, seed)
                secs = time.perf_counter() - t0
                m = evaluate(model, Xte, yte)
                n_params = sum(p.numel() for p in model.parameters())
                row = dict(arch=args.arch, feature_set=fs, kind=kind, seed=seed,
                           n_features=len(feats), n_params=n_params, epochs=epochs_run,
                           val_loss=best_val, train_seconds=secs, **m)
                rows.append(row)
                print(f"{fs:11s} {kind:8s} seed={seed} params={n_params} epochs={epochs_run} "
                      f"acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} "
                      f"({secs:.0f}s)", flush=True)
                if args.save_models and seed == 1:
                    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
                    torch.save(model.state_dict(),
                               os.path.join(args.out, "models", f"{fs}_{kind}.pt"))

                with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    print("\nSummary (test set, mean +- std over seeds)")
    print(f"{'features':11s} {'model':8s} {'params':>7s} {'accuracy':>16s} {'f1':>16s} {'recall':>16s}")
    summary = []
    for fs in args.feature_sets:
        for kind in KINDS:
            sel = [r for r in rows if r["feature_set"] == fs and r["kind"] == kind]
            if not sel:
                continue

            def ms(key):
                v = np.array([r[key] for r in sel])
                return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

            a, f, rc = ms("accuracy"), ms("f1"), ms("recall")
            print(f"{fs:11s} {kind:8s} {sel[0]['n_params']:7d} "
                  f"{a[0]:.4f} +- {a[1]:.4f}  {f[0]:.4f} +- {f[1]:.4f}  {rc[0]:.4f} +- {rc[1]:.4f}")
            summary.append(dict(arch=args.arch, feature_set=fs, kind=kind,
                                n_params=sel[0]["n_params"],
                                acc_mean=a[0], acc_std=a[1], f1_mean=f[0], f1_std=f[1],
                                recall_mean=rc[0], recall_std=rc[1], n_seeds=len(sel)))
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nWrote {args.out}/runs.csv and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
