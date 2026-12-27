#!/usr/bin/env python3
"""
Cost measurements for RO1 / RQ1 (resource-constrained gateways).

Measures, for the shallow and deep models (39 input features):
  - parameters, float32 size, size of the saved PyTorch file
  - process memory (RSS): after importing torch, after building the model,
    after inference and training, and the peak
  - inference latency for batches of 1, 50, 500 and 5000 rows (p50, p95, mean)
  - time of ONE local training round (default 3 epochs over 16,740 rows, batch 256)
  - time the server needs to aggregate 10 client models with fedavg, median,
    trimmed mean and Krum

It uses random numbers as input (speed and memory do not depend on the values), so
it needs no data files and imports only torch, numpy and psutil. That matters:
importing TensorFlow or pandas would inflate the memory numbers.

Run each model in a SEPARATE process, because the peak memory only grows:
  python cost_measure.py --out outputs/cost_t1_shallow --threads 1 --kinds shallow
  python cost_measure.py --out outputs/cost_t1_deep    --threads 1 --kinds deep
  python cost_measure.py --out outputs/cost_t4_shallow --threads 4 --kinds shallow
  python cost_measure.py --out outputs/cost_t4_deep    --threads 4 --kinds deep

--threads 1 roughly mimics a single-core gateway. It does NOT reproduce the speed
of a Raspberry Pi: a Pi core is slower than your laptop core. Laptop numbers are a
best case. If you can borrow a real Pi, run the same commands there and compare.

Optional memory cap on Linux with systemd (skip if it errors):
  systemd-run --user --scope -p MemoryMax=512M -p CPUQuota=100% \
      python cost_measure.py --out outputs/cost_cap512 --threads 1 --kinds shallow

NOTE: written without access to your machine and not yet run. If it fails, send me
the full error message.
"""
import argparse
import csv
import io
import os
import resource
import time

import numpy as np
import psutil
import torch
from torch import nn

SPECS = {
    "shallow": [(512, "relu")],
    "deep": [(256, "tanh"), (128, "tanh"), (64, "relu"), (32, "relu"),
             (16, "relu"), (8, "relu"), (4, "leaky_relu")],
}
ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "leaky_relu": lambda: nn.LeakyReLU(0.2)}


def build(kind, d):
    layers, prev = [], d
    for units, act in SPECS[kind]:
        layers += [nn.Linear(prev, units), ACT[act]()]
        prev = units
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB -> MiB on Linux


def latency(model, batch, d, iters, warm=20):
    x = torch.randn(batch, d)
    model.eval()
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1000.0
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95)), float(ts.mean())


def train_round(model, n, d, epochs, batch=256):
    X = torch.randn(n, d)
    y = (torch.rand(n) > 0.5).float()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(X[idx]).squeeze(1), y[idx]).backward()
            opt.step()
    return time.perf_counter() - t0


def aggregation_times(n_clients, n_params, reps=20):
    U = torch.randn(n_clients, n_params)
    w = torch.rand(n_clients) + 0.1
    w = w / w.sum()

    def fedavg():
        return (U * w[:, None]).sum(0)

    def median():
        s = torch.sort(U, dim=0).values
        n = n_clients
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    def trimmed():
        b = int(0.2 * n_clients)
        return torch.sort(U, dim=0).values[b:n_clients - b].mean(0)

    def krum():
        f = 2
        m = n_clients - f - 2
        d = torch.cdist(U, U) ** 2
        scores = [torch.sort(torch.cat([d[i, :i], d[i, i + 1:]])).values[:m].sum()
                  for i in range(n_clients)]
        return U[int(torch.argmin(torch.stack(scores)))]

    out = {}
    for name, fn in [("fedavg", fedavg), ("median", median), ("trimmed", trimmed), ("krum", krum)]:
        fn()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        out[name] = float(np.median(ts)) * 1000.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--kinds", nargs="+", default=["shallow"], choices=["shallow", "deep"])
    ap.add_argument("--features", type=int, default=39)
    ap.add_argument("--train-rows", type=int, default=16740, help="rows on one gateway")
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--clients", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    rows = []

    def add(kind, item, value, unit):
        rows.append(dict(kind=kind, threads=args.threads, item=item, value=round(value, 4), unit=unit))
        print(f"{kind:8s} {item:38s} {value:12.4f} {unit}", flush=True)

    print(f"torch {torch.__version__}, threads={args.threads}, cpu_count={os.cpu_count()}")
    base = rss_mb()
    add("-", "rss after importing torch", base, "MiB")

    for kind in args.kinds:
        d = args.features
        model = build(kind, d)
        n_params = sum(p.numel() for p in model.parameters())
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        add(kind, "parameters", n_params, "count")
        add(kind, "weights as float32 (update size)", n_params * 4 / 1024, "KiB")
        add(kind, "saved state_dict file", len(buf.getvalue()) / 1024, "KiB")
        add(kind, "rss after building model", rss_mb(), "MiB")

        for batch, iters in [(1, 500), (50, 300), (500, 100), (5000, 30)]:
            p50, p95, mean = latency(model, batch, d, iters)
            add(kind, f"inference batch={batch} p50", p50, "ms")
            add(kind, f"inference batch={batch} p95", p95, "ms")
            add(kind, f"inference batch={batch} per row (mean)", mean / batch * 1000.0, "us")
        add(kind, "rss after inference", rss_mb(), "MiB")

        secs = train_round(model, args.train_rows, d, args.local_epochs)
        add(kind, f"local training: {args.local_epochs} epochs x {args.train_rows} rows", secs, "s")
        add(kind, "rss after training", rss_mb(), "MiB")
        add(kind, "peak rss so far", peak_mb(), "MiB")

        agg = aggregation_times(args.clients, n_params)
        for name, ms in agg.items():
            add(kind, f"server aggregation {name} ({args.clients} clients)", ms, "ms")

    with open(os.path.join(args.out, "cost.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {os.path.join(args.out, 'cost.csv')}")


if __name__ == "__main__":
    main()
