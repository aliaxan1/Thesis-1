#!/usr/bin/env python3
"""
Centralized baselines: train the shallow and deep networks FROM SCRATCH in
PyTorch on the authors' released UNSW-NB15 splits (90/5/5 of the balanced
186,000-row subset), for three feature sets:

  20          the authors' 20-feature list (no 'id')
  40_with_id  the authors' 40-feature list (includes 'id')
  39_no_id    the 40-feature list with 'id' removed

Architectures follow the paper:
  shallow = one hidden layer of 512 neurons
  deep    = seven hidden layers: 256, 128, 64, 32, 16, 8, 4
Everything else (ReLU, dropout, Adam, learning rate) is OUR choice, because the
authors' tuned settings are not documented in the paper. State that in the report.

Scaler: StandardScaler fit on the training split only.
Early stopping: on validation loss. The test split is used once, at the end.

Run it from the same folder as run_experiment.py (it imports helpers from it).

Quick test (about a minute):
  python train_centralized.py --data-dir prior_repo/data --out outputs/central_test \
      --seeds 1 --epochs 3

Full run (5 seeds, all feature sets; can take 15 to 40 minutes on a laptop CPU):
  python train_centralized.py --data-dir prior_repo/data --out outputs/central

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
KINDS = ["shallow", "deep"]


def make_model(kind, d, dropout):
    if kind == "shallow":
        layers = [nn.Linear(d, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 1)]
    else:
        layers, prev = [], d
        for s in [256, 128, 64, 32, 16, 8, 4]:
            layers += [nn.Linear(prev, s), nn.ReLU()]
            if s >= 16:  # no dropout on the very narrow layers
                layers.append(nn.Dropout(dropout))
            prev = s
        layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_one(kind, Xtr, ytr, Xva, yva, args, seed):
    torch.manual_seed(seed)
    model = make_model(kind, Xtr.shape[1], args.dropout)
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
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (1..N)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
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
            for seed in range(1, args.seeds + 1):
                t0 = time.perf_counter()
                model, epochs_run, best_val = train_one(kind, Xtr, ytr, Xva, yva, args, seed)
                secs = time.perf_counter() - t0
                m = evaluate(model, Xte, yte)
                n_params = sum(p.numel() for p in model.parameters())
                row = dict(feature_set=fs, kind=kind, seed=seed, n_features=len(feats),
                           n_params=n_params, epochs=epochs_run, val_loss=best_val,
                           train_seconds=secs, **m)
                rows.append(row)
                print(f"{fs:11s} {kind:8s} seed={seed} params={n_params} epochs={epochs_run} "
                      f"acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} "
                      f"({secs:.0f}s)", flush=True)
                if args.save_models and seed == 1:
                    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
                    torch.save(model.state_dict(),
                               os.path.join(args.out, "models", f"{fs}_{kind}.pt"))

                # write after every run so nothing is lost if you stop early
                with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    # ---- summary table (mean and sample std over seeds) ----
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
            summary.append(dict(feature_set=fs, kind=kind, n_params=sel[0]["n_params"],
                                acc_mean=a[0], acc_std=a[1], f1_mean=f[0], f1_std=f[1],
                                recall_mean=rc[0], recall_std=rc[1], n_seeds=len(sel)))
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nWrote {args.out}/runs.csv and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
