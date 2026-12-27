#!/usr/bin/env python3
"""
Paired reimplementation of the shallow/deep model-switching experiment
(Meegammana & Fernando 2025, DOI 10.1155/dsn/5973480).

NOT the authors' original code. It uses their four pretrained models and the
released 90/5/5 UNSW-NB15 splits, fits StandardScalers on TRAINING data only,
and runs the same switching schedule in two strategies:
  - preloaded : all four models loaded up front, a switch is an assignment
  - on-demand : a model is loaded from disk when selected, previous one dropped

Each test row is classified exactly once per run. Attack (label 1) is positive.
Timing units: seconds. RSS: process resident memory in MB.

Usage example:
  python run_experiment.py --data-dir prior_repo/data --models-dir paper_repo/models \
      --mode preloaded --seed 42 --out outputs/preloaded
"""
import argparse
import csv
import gc
import glob
import io
import json
import os
import random
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import psutil

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FEATURES20 = ['ct_state_ttl', 'sload', 'rate', 'sttl', 'smean', 'dload', 'sbytes',
              'ct_srv_dst', 'ct_dst_src_ltm', 'dbytes', 'ackdat', 'dttl',
              'ct_dst_sport_ltm', 'dmean', 'ct_srv_src', 'dinpkt', 'tcprtt', 'dur',
              'synack', 'sinpkt']

# Authors' 40-feature list (includes 'id', see guide: possible ordering leakage)
FEATURES40 = ['id', 'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl',
              'sload', 'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit', 'djit',
              'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat', 'smean',
              'dmean', 'trans_depth', 'response_body_len', 'ct_srv_src', 'ct_state_ttl',
              'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
              'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm',
              'ct_srv_dst', 'is_sm_ips_ports']

# Paper ordering: 1 deep40, 2 shallow40, 3 deep20, 4 shallow20
MODEL_ORDER = ["deep_40", "shallow_40", "deep_20", "shallow_20"]
FEATURES = {"20": FEATURES20, "40": FEATURES40}


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def read_split(data_dir, name):
    pattern = os.path.join(data_dir, f"unsw-nb15_{name}_90_5_5b_*.zip")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No ZIP matching {pattern}")
    with zipfile.ZipFile(matches[0]) as z:
        member = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return pd.read_csv(io.BytesIO(z.read(member)))


def prepare_model_files(models_dir, out_dir):
    """Copy the authors' files to .h5 (they are legacy HDF5 despite the .keras name)."""
    dst = os.path.join(out_dir, "models_h5")
    os.makedirs(dst, exist_ok=True)
    paths = {}
    for m in MODEL_ORDER:
        src = os.path.join(models_dir, f"{m}_model_ANN5_hp.keras")
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        target = os.path.join(dst, f"{m}.h5")
        shutil.copyfile(src, target)
        paths[m] = target
    return paths


def load_one(path):
    from tensorflow.keras.models import load_model
    return load_model(path, compile=False)


def build_schedule(n_batches, seed, fixed_model):
    """Model used for each batch. Same RNG stream regardless of strategy."""
    if fixed_model:
        return [fixed_model] * n_batches
    rng = random.Random(seed)
    current = "deep_40"
    sched = []
    for b in range(n_batches):
        if b > 0 and b % 4 == 0:
            if rng.random() < 0.5:
                current = MODEL_ORDER[rng.randint(0, 3)]
        sched.append(current)
    return sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--mode", choices=["preloaded", "on-demand"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--max-batches", type=int, default=None, help="diagnostic only")
    ap.add_argument("--fixed-model", choices=MODEL_ORDER, default=None,
                    help="static baseline: use one model for every batch")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ---- data and scalers (fit on training data only) ----
    df_train = read_split(args.data_dir, "training")
    df_test = read_split(args.data_dir, "testing")
    scalers, X_test = {}, {}
    for k, feats in FEATURES.items():
        sc = StandardScaler().fit(df_train[feats].values)
        scalers[k] = sc
        X_test[k] = sc.transform(df_test[feats].values).astype(np.float32)
    y_test = df_test["label"].values.astype(int)
    del df_train

    n_rows = len(y_test)
    bs = args.batch_size
    n_batches = (n_rows + bs - 1) // bs
    if args.max_batches is not None:
        n_batches = min(n_batches, args.max_batches)
    schedule = build_schedule(n_batches, args.seed, args.fixed_model)

    paths = prepare_model_files(args.models_dir, args.out)

    # ---- initial model setup ----
    models = {}
    active_name = schedule[0]
    t0 = time.perf_counter()
    if args.mode == "preloaded":
        for m in MODEL_ORDER:
            models[m] = load_one(paths[m])
        preload_time = time.perf_counter() - t0
        initial_load_time = preload_time
    else:
        models[active_name] = load_one(paths[active_name])
        preload_time = 0.0
        initial_load_time = time.perf_counter() - t0
    active = models[active_name]
    rss_after_init = rss_mb()

    # ---- run ----
    batch_rows, pred_rows = [], []
    probs_list, idx_list = [], []
    n_switches = 0
    t_loop = time.perf_counter()

    for b in range(n_batches):
        want = schedule[b]
        switched, switch_time = 0, 0.0
        if want != active_name:
            ts = time.perf_counter()
            if args.mode == "preloaded":
                active = models[want]
            else:
                models.pop(active_name, None)
                del active
                gc.collect()
                models[want] = load_one(paths[want])
                active = models[want]
            switch_time = time.perf_counter() - ts
            active_name = want
            switched = 1
            n_switches += 1

        lo, hi = b * bs, min((b + 1) * bs, n_rows)
        feat_key = active_name[-2:]
        xb = X_test[feat_key][lo:hi]
        ti = time.perf_counter()
        p = active.predict(xb, verbose=0).flatten()
        infer_time = time.perf_counter() - ti

        probs_list.append(p)
        idx_list.append(np.arange(lo, hi))
        for j, i in enumerate(range(lo, hi)):
            pred_rows.append([i, active_name, int(y_test[i]), float(p[j]), int(p[j] >= 0.5)])
        batch_rows.append([b, hi - lo, active_name, switched, switch_time, infer_time, rss_mb()])

    loop_elapsed = time.perf_counter() - t_loop

    # ---- metrics ----
    idx = np.concatenate(idx_list)
    probs = np.concatenate(probs_list)
    y = y_test[idx]
    pred = (probs >= 0.5).astype(int)
    TP = int(((pred == 1) & (y == 1)).sum())
    TN = int(((pred == 0) & (y == 0)).sum())
    FP = int(((pred == 1) & (y == 0)).sum())
    FN = int(((pred == 0) & (y == 1)).sum())
    acc = (TP + TN) / max(TP + TN + FP + FN, 1)
    prec = TP / (TP + FP) if (TP + FP) else 0.0
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    try:
        auc = float(roc_auc_score(y, probs))
    except ValueError:
        auc = None

    inf_times = np.array([r[5] for r in batch_rows])
    sw_times = np.array([r[4] for r in batch_rows if r[3] == 1])
    summary = {
        "mode": args.mode,
        "seed": args.seed,
        "batch_size": bs,
        "fixed_model": args.fixed_model,
        "n": int(len(y)),
        "batches": n_batches,
        "n_switches": n_switches,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc,
        "TN": TN, "FP": FP, "FN": FN, "TP": TP,
        "mean_predict_time_per_batch_s": float(inf_times.mean()),
        "p95_predict_time_per_batch_s": float(np.percentile(inf_times, 95)),
        "p99_predict_time_per_batch_s": float(np.percentile(inf_times, 99)),
        "mean_switch_time_s": float(sw_times.mean()) if len(sw_times) else 0.0,
        "initial_load_time_s": initial_load_time,
        "preload_time_s": preload_time,
        "loop_elapsed_s": loop_elapsed,
        "rss_after_init_mb": rss_after_init,
        "rss_final_mb": rss_mb(),
        "rss_max_of_batch_snapshots_mb": float(max(r[6] for r in batch_rows)),
        "models_used": sorted(set(schedule)),
        "notes": "Modified paired reimplementation; scalers = StandardScaler fit on training data; "
                 "timings are not equivalent to the authors' asynchronous scripts.",
    }

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "batches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "rows", "model", "switched", "switch_time_s", "inference_time_s", "rss_mb"])
        w.writerows(batch_rows)
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "model", "true_class", "probability", "predicted"])
        w.writerows(pred_rows)

    print(f"n: {summary['n']}")
    print(f"batches: {summary['batches']}")
    print(f"switches: {n_switches}")
    print(f"TN={TN} FP={FP} FN={FN} TP={TP}")
    print(f"accuracy={acc:.4f} precision={prec:.4f} recall={rec:.4f} f1={f1:.4f} roc_auc={auc}")
    print(f"mean predict time/batch={summary['mean_predict_time_per_batch_s']:.4f}s "
          f"p95={summary['p95_predict_time_per_batch_s']:.4f}s  RSS final={summary['rss_final_mb']:.0f} MB")
    print(f"outputs written to {args.out}")


if __name__ == "__main__":
    main()
