#!/usr/bin/env python3
"""
Leakage check for the 'id' feature used by the authors' 40-feature models.

Idea: if the model has learned something from the row index ('id'), then
scoring the test set with 'id' replaced by a constant or shuffled across rows
should lower accuracy noticeably. If accuracy barely moves, 'id' is not
driving the result.

Run it from the same folder as run_experiment.py (it imports helpers from it).

Example:
  python id_check.py --data-dir prior_repo/data --models-dir paper_repo/models \
      --out outputs/id_check

NOTE: written without access to your data, so it has not been run. If it
fails, send me the full error message.
"""
import argparse
import csv
import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from run_experiment import FEATURES40, load_one, prepare_model_files, read_split

MODELS = ["deep_40", "shallow_40"]


def accuracy(model, X, y):
    p = model.predict(X.astype(np.float32), batch_size=1024, verbose=0).flatten()
    return float(((p >= 0.5).astype(int) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=10, help="number of random shuffles of id")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_split(args.data_dir, "training")
    test = read_split(args.data_dir, "testing")
    y_test = test["label"].values.astype(int)

    # 1) What does 'id' look like, and how does it relate to the label?
    for name, df in [("train", train), ("test", test)]:
        ids = df["id"].values.astype(float)
        corr = np.corrcoef(ids, df["label"].values.astype(float))[0, 1]
        print(f"{name}: id min={ids.min():.0f} max={ids.max():.0f} "
              f"corr(id, label)={corr:.3f}")

    scaler = StandardScaler().fit(train[FEATURES40].values)
    paths = prepare_model_files(args.models_dir, args.out)

    rows = []  # model, variant, repeat, accuracy
    for name in MODELS:
        model = load_one(paths[name])
        X = test[FEATURES40].copy()

        rows.append([name, "original", 0, accuracy(model, scaler.transform(X.values), y_test)])

        X_mean = X.copy()
        X_mean["id"] = train["id"].mean()  # becomes about 0 after scaling
        rows.append([name, "id_set_to_train_mean", 0,
                     accuracy(model, scaler.transform(X_mean.values), y_test)])

        for r in range(args.repeats):
            rng = np.random.default_rng(r)
            X_shuf = X.copy()
            X_shuf["id"] = rng.permutation(X["id"].values)
            rows.append([name, "id_shuffled", r,
                         accuracy(model, scaler.transform(X_shuf.values), y_test)])

    with open(os.path.join(args.out, "id_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "repeat", "accuracy"])
        w.writerows(rows)

    print()
    for name in MODELS:
        orig = [r[3] for r in rows if r[0] == name and r[1] == "original"][0]
        mean_id = [r[3] for r in rows if r[0] == name and r[1] == "id_set_to_train_mean"][0]
        shuf = np.array([r[3] for r in rows if r[0] == name and r[1] == "id_shuffled"])
        print(f"{name}: original={orig:.4f}  id=train mean={mean_id:.4f}  "
              f"id shuffled={shuf.mean():.4f} (std {shuf.std():.4f}, n={len(shuf)})")
    print(f"\nWrote {os.path.join(args.out, 'id_check.csv')}")


if __name__ == "__main__":
    main()
