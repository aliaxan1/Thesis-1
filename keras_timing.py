#!/usr/bin/env python3
"""
Keras timing check: is the paper's "inference latency" mostly framework overhead?

Your replication timed model.predict() on batches of 50 rows: about 0.05 s per call
for ALL four models. Direct PyTorch timing of the same-size networks gave 0.09 ms
(shallow) and 0.33 ms (deep). This script times the authors' own Keras models three
ways, to see how much of the gap is the way predict() is called:

  predict    : model.predict(x, verbose=0)            (what the replication used)
  direct     : model(x, training=False)               (plain call)
  tf.function: a compiled call                        (what a deployment would use)

It uses random input (speed does not depend on the values) and the .h5 copies of
the authors' models that your earlier scripts saved.

Usage (from the project folder):
  python keras_timing.py --models-dir outputs/id_check/models_h5 --out outputs/keras_timing

NOTE: written without access to your machine and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

MODELS = ["shallow_20", "deep_20", "shallow_40", "deep_40"]


def timeit(fn, iters, warm=10):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1000.0
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 50, 500])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    rows = []
    print(f"tensorflow {tf.__version__}, threads={args.threads}")
    print(f"{'model':11s} {'batch':>5s} {'method':12s} {'p50 ms':>9s} {'p95 ms':>9s}")
    for name in MODELS:
        model = tf.keras.models.load_model(os.path.join(args.models_dir, f"{name}.h5"),
                                           compile=False)
        d = int(model.input_shape[1])
        compiled = tf.function(lambda x, m=model: m(x, training=False))
        for batch in args.batches:
            x = np.random.randn(batch, d).astype(np.float32)
            xt = tf.constant(x)
            methods = [
                ("predict", lambda: model.predict(x, verbose=0), 100),
                ("direct", lambda: model(xt, training=False).numpy(), 300),
                ("tf.function", lambda: compiled(xt).numpy(), 300),
            ]
            for label, fn, iters in methods:
                p50, p95 = timeit(fn, iters)
                rows.append(dict(model=name, batch=batch, method=label,
                                 p50_ms=round(p50, 4), p95_ms=round(p95, 4)))
                print(f"{name:11s} {batch:5d} {label:12s} {p50:9.3f} {p95:9.3f}", flush=True)

    with open(os.path.join(args.out, "keras_timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {os.path.join(args.out, 'keras_timing.csv')}")


if __name__ == "__main__":
    main()
