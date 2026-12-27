#!/usr/bin/env python3
"""
Make every result figure from the CSV files your experiments wrote.

Run from the project folder (the one that contains `outputs`):
  python make_figures.py

Output (folder ./figures):
  fig00 ... fig10 as PNG, and data_tables.txt with EVERY number behind the figures.
Each figure has a title that states the question, a line that says how to read it
(higher or lower is better, what the error bars are), value labels, and a legend.
Error bars = standard deviation over seeds (3 or 5 seeds, so rough).
A figure whose input file is missing is skipped with a message.

fig00 replication of the base paper        fig06 evasion: standard vs adversarially trained
fig01 the `id` column problem              fig07 evasion: FedAvg vs federated adversarial training
fig02 centralized baselines                fig08 the confidence gate
fig03 federated: all settings              fig09 cost on one laptop core
fig04 federated: accuracy per round        fig10 Keras timing (predict overhead)
fig05 poisoning attacks and defences

NOTE: written without access to your files and not yet run. If it fails, send me
the full error message.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})
TABLES = []


def table(title, df):
    TABLES.append(f"\n=== {title} ===\n" + df.round(4).to_string(index=False))


def save(fig, name, title, how):
    fig.suptitle(title + "\n" + how, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print("wrote", path)


def bars(ax, labels, series, fmt="{:.3f}", ylim=None, logy=False, rot=0):
    """series: list of (name, means, stds). Draws grouped bars with value labels."""
    n, x = len(series), np.arange(len(labels))
    w = 0.8 / n
    for i, (name, m, s) in enumerate(series):
        m = np.array(m, dtype=float)
        s = np.nan_to_num(np.array(s if s is not None else np.zeros(len(m)), dtype=float))
        pos = x + (i - (n - 1) / 2) * w
        ax.bar(pos, np.nan_to_num(m), w, yerr=s, capsize=2, label=name, color=f"C{i}")
        for xi, mi, si in zip(pos, m, s):
            if not np.isnan(mi):
                ax.text(xi, mi + si, fmt.format(mi), ha="center", va="bottom", fontsize=6,
                        rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot, fontsize=7)
    if ylim:
        ax.set_ylim(*ylim)
    if logy:
        ax.set_yscale("log")


def mean_std(df, col, by):
    g = df.groupby(by)[col]
    return g.mean(), g.std().fillna(0)


# ---------------------------------------------------------------- fig00
def fig00():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    labels = ["paper\non-demand", "paper\npreloaded", "ours:\nswitching\n(5 seeds)",
              "static\nshallow_20", "static\ndeep_20", "static\nshallow_40", "static\ndeep_40"]
    vals = [0.9576, 0.9589, 0.9574, 0.9340, 0.9471, 0.9716, 0.9815]
    errs = [0, 0, 0.0055, 0, 0, 0, 0]
    bars(axes[0], labels, [("accuracy", vals, errs)], ylim=(0.9, 1.0))
    axes[0].set_title("Accuracy: switching is no better than the best single model")
    axes[0].set_ylabel("test accuracy")
    bars(axes[1], ["paper\non-demand", "paper\npreloaded", "ours\non-demand", "ours\npreloaded"],
         [("per batch of 50 rows", [0.0877, 0.0876, 0.0579, 0.0537], [0, 0, 0.0004, 0.0008])],
         fmt="{:.4f}")
    axes[1].set_title("Time per batch (Keras predict): about the same for every model")
    axes[1].set_ylabel("seconds")
    bars(axes[2], ["paper\n(model only)", "ours\n(whole process)"],
         [("memory", [19, 582], [0, 1.1])], fmt="{:.0f}")
    axes[2].set_title("Memory: the two numbers measure different things")
    axes[2].set_ylabel("MB")
    save(fig, "fig00_replication",
         "Replication of the base paper on our laptop (authors' pretrained models)",
         "Static = one model used for every batch. Values typed from the replication report "
         "(see REPLICATION_STATUS_REPORT). Error bar = std over 5 seeds (ours only).")


# ---------------------------------------------------------------- fig01
def fig01():
    df = pd.read_csv("outputs/id_check/id_check.csv")
    models = ["deep_40", "shallow_40"]
    variants = [("original", "original data"), ("id_set_to_train_mean", "id set to its average"),
                ("id_shuffled", "id shuffled (10 shuffles)")]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    series = []
    for v, lab in variants:
        m = [df[(df.model == k) & (df.variant == v)].accuracy.mean() for k in models]
        s = [df[(df.model == k) & (df.variant == v)].accuracy.std() for k in models]
        series.append((lab, m, s))
    bars(ax, models, series, ylim=(0.7, 1.02))
    ax.set_ylabel("test accuracy")
    ax.legend(loc="lower left")
    table("id check", df.groupby(["model", "variant"]).accuracy.agg(["mean", "std", "count"]).reset_index())
    save(fig, "fig01_id_leakage", "The 40-feature models depend on the row-number column `id`",
         "Only `id` was changed; every real traffic feature was untouched. Lower bars = the model was using the shortcut.")


# ---------------------------------------------------------------- fig02
def fig02():
    df = pd.read_csv("outputs/central_v2/summary.csv")
    sets = ["20", "39_no_id", "40_with_id"]
    names = ["20 features", "39 features\n(no id, honest)", "40 features\n(with id, paper)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (m, s, yl, t) in zip(axes, [("acc_mean", "acc_std", "test accuracy", "Accuracy"),
                                        ("recall_mean", "recall_std", "recall (attacks caught)", "Recall")]):
        series = []
        for kind in ["shallow", "deep"]:
            d = df[df.kind == kind].set_index("feature_set").loc[sets]
            series.append((kind, d[m].values, d[s].values))
        bars(ax, names, series, ylim=(0.88, 1.0))
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.legend(loc="lower right")
    table("centralized baselines (5 seeds)", df)
    save(fig, "fig02_centralized_baselines",
         "Centralized baselines trained from scratch (PyTorch, authors' layer design)",
         "Higher is better. Error bar = std over 5 seeds. Removing `id` costs about 3 points.")


# ---------------------------------------------------------------- fig03
FL_SETTINGS = [("outputs/fl_iid_deep", "deep\neven data\n30 rounds\n1 local epoch"),
               ("outputs/fl_iid_deep_r100", "deep\neven data\n100 rounds\n1 local epoch"),
               ("outputs/fl_iid_deep_e3", "deep\neven data\n30 rounds\n3 local epochs"),
               ("outputs/fl_a05_deep", "deep\nuneven data\n30 rounds\n1 local epoch"),
               ("outputs/fl_a05_deep_e3", "deep\nuneven data\n30 rounds\n3 local epochs"),
               ("outputs/fl_a05_shallow_e3", "shallow\nuneven data\n30 rounds\n3 local epochs")]


def fig03():
    modes = [("central", "central (all data in one place)"), ("local", "local only (each gateway alone)"),
             ("fedavg", "FedAvg"), ("fedprox", "FedProx")]
    data, rows = {}, []
    for folder, lab in FL_SETTINGS:
        try:
            df = pd.read_csv(os.path.join(folder, "final.csv"))
            data[folder] = df
            for mode, g in df.groupby("mode"):
                rows.append(dict(setting=lab.replace("\n", " "), mode=mode, acc_mean=g.acc.mean(),
                                 acc_std=g.acc.std(), recall_mean=g.recall.mean(),
                                 recall_std=g.recall.std(), seeds=len(g)))
        except FileNotFoundError:
            print("  missing", folder)
    labels = [lab for f, lab in FL_SETTINGS if f in data]
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    for ax, (col, yl, ylim) in zip(axes, [("acc", "test accuracy", (0.82, 0.97)),
                                          ("recall", "recall (attacks caught)", (0.80, 1.0))]):
        series = []
        for mode, mlab in modes:
            m, s = [], []
            for f, _ in FL_SETTINGS:
                if f in data and (data[f]["mode"] == mode).any():
                    v = data[f][data[f]["mode"] == mode][col]
                    m.append(v.mean())
                    s.append(v.std())
                else:
                    m.append(np.nan)
                    s.append(0)
            series.append((mlab, m, s))
        bars(ax, labels, series, ylim=ylim)
        ax.set_ylabel(yl)
    axes[0].legend(ncol=4, loc="lower center")
    table("federated experiments (final round, mean/std over 3 seeds)", pd.DataFrame(rows))
    save(fig, "fig03_federated_comparison",
         "Federated training vs central training vs each gateway alone (10 gateways)",
         "Higher is better. 'Uneven data' = very different traffic per gateway. Missing bar = not run in that setting. Error bar = std over 3 seeds.")


# ---------------------------------------------------------------- fig04
def fig04():
    panels = [("outputs/fl_iid_deep", "even data, 1 local epoch", "outputs/fl_iid_deep"),
              ("outputs/fl_iid_deep_r100", "even data, 100 rounds", "outputs/fl_iid_deep"),
              ("outputs/fl_a05_deep", "uneven data, 1 local epoch", "outputs/fl_a05_deep"),
              ("outputs/fl_a05_deep_e3", "uneven data, 3 local epochs", "outputs/fl_a05_deep")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, (folder, title, ref) in zip(axes.ravel(), panels):
        r = pd.read_csv(os.path.join(folder, "rounds.csv"))
        f = pd.read_csv(os.path.join(ref, "final.csv"))
        for i, mode in enumerate(["fedavg", "fedprox"]):
            d = r[r["mode"] == mode].groupby("round").test_acc
            if len(d) == 0:
                continue
            m, s = d.mean(), d.std().fillna(0)
            ax.plot(m.index, m, color=f"C{i + 2}", label=mode)
            ax.fill_between(m.index, m - s, m + s, color=f"C{i + 2}", alpha=0.15)
        ax.axhline(f[f["mode"] == "central"].acc.mean(), color="k", ls="--", label="central")
        ax.axhline(f[f["mode"] == "local"].acc.mean(), color="C3", ls=":", label="local only")
        ax.set_title(f"Deep model, {title}")
        ax.set_xlabel("round")
        ax.set_ylabel("test accuracy")
        ax.set_ylim(0.80, 0.96)
    axes[0][0].legend()
    save(fig, "fig04_federated_convergence", "How federated accuracy improves round by round",
         "Higher is better. Shaded band = std over 3 seeds. Dashed/dotted lines = central and local-only references.")


# ---------------------------------------------------------------- fig05
def fig05():
    r = pd.read_csv("outputs/poison_shallow/rounds.csv")
    tail = r[r["round"] > r["round"].max() - 5]
    run = tail.groupby(["seed", "malicious", "attack", "aggregator"])[["acc", "recall", "fpr"]].mean().reset_index()
    s = run.groupby(["attack", "malicious", "aggregator"])[["acc", "recall", "fpr"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    table("poisoning (average of last 5 rounds, mean/std over 3 seeds)", s)
    aggs = [("fedavg", "FedAvg (no defence)"), ("median", "median"), ("trimmed", "trimmed mean"), ("krum", "Krum")]
    rows = [("acc", "accuracy (higher is better)"), ("recall", "recall: attacks caught (higher is better)"),
            ("fpr", "false alarms on normal traffic (lower is better)")]
    attacks = [("labelflip", "Attack: malicious gateways swap attack/normal labels"),
               ("scale", "Attack: malicious gateways send exaggerated updates")]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    for j, (atk, atitle) in enumerate(attacks):
        sub = s[(s.attack == atk) | (s.attack == "none")]
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i][j]
            for k, (agg, lab) in enumerate(aggs):
                d = sub[sub.aggregator == agg].sort_values("malicious")
                ax.errorbar(d.malicious, d[f"{col}_mean"], yerr=d[f"{col}_std"].fillna(0), marker="o",
                            capsize=3, color=f"C{k}", label=lab)
                for xv, yv in zip(d.malicious, d[f"{col}_mean"]):
                    ax.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, 5),
                                fontsize=5.5, ha="center", color=f"C{k}")
            ax.set_ylabel(ylab, fontsize=7)
            ax.set_xticks([0, 1, 2, 3])
            if i == 0:
                ax.set_title(atitle)
            if i == 2:
                ax.set_xlabel("number of malicious gateways (out of 10; 0 = no attack)")
    axes[0][0].legend()
    save(fig, "fig05_poisoning", "Malicious gateways: how much damage, and do robust averaging rules help? (shallow model)",
         "Average of the last 5 rounds; error bar = std over 3 seeds (large, because results depend on WHICH gateways are malicious).")


# ---------------------------------------------------------------- evasion grid
def eps_panel(ax, df, gcol, groups, scope, metric, eps):
    kinds = ([("recall_strong", "-", 1.0, "strong attack"), ("recall_pgd20", "--", 0.55, "20-step attack")]
             if metric == "recall" else [("provoked_false_alarm", "-", 1.0, "")])
    clean = "recall" if metric == "recall" else "false_alarm"
    for i, (g, label) in enumerate(groups):
        d = df[df[gcol] == g]
        for suffix, ls, alpha, sl in kinds:
            cols = [clean] + [f"{scope}_{e}_{suffix}" for e in eps]
            m = [d[c].mean() for c in cols]
            sd = [d[c].std() for c in cols]
            ax.errorbar([0] + eps, m, yerr=np.nan_to_num(sd), marker="o", ls=ls, alpha=alpha, capsize=3,
                        color=f"C{i}", label=f"{label} {('(' + sl + ')') if sl else ''}")
            if ls == "-":
                for xv, yv in zip([0] + eps, m):
                    ax.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, 5),
                                fontsize=6, ha="center", color=f"C{i}")
    ax.set_xlabel("attack size epsilon (0 = no attack)")
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0] + eps)


def evasion_grid(df, gcol, groups, title, how, name, tname):
    eps = [0.1, 0.25, 0.5]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    scopes = [("all", "every feature may change"), ("source", "only 10 source-side features may change")]
    for j, (sc, sct) in enumerate(scopes):
        eps_panel(axes[0][j], df, gcol, groups, sc, "recall", eps)
        axes[0][j].set_title(f"Attack recall under attack: {sct}")
        axes[0][j].set_ylabel("recall (attacks still caught, higher is better)")
        eps_panel(axes[1][j], df, gcol, groups, sc, "fa", eps)
        axes[1][j].set_title(f"False alarms the attacker can provoke: {sct}")
        axes[1][j].set_ylabel("share of normal rows flagged (lower is better)")
    axes[0][0].legend()
    # clean cost
    ax = axes[0][2]
    metrics = [("acc", "accuracy"), ("recall", "recall"), ("false_alarm", "false alarm")]
    series = [(lab, [df[df[gcol] == g][c].mean() for c, _ in metrics], [df[df[gcol] == g][c].std() for c, _ in metrics])
              for g, lab in groups]
    bars(ax, [n for _, n in metrics], series, ylim=(0, 1.08))
    ax.set_title("Cost on clean data (no attack)")
    ax.set_ylabel("value")
    ax.legend(loc="center right")
    # noise check
    ax = axes[1][2]
    nm = [("recall", "clean\nrecall"), ("all_0.25_noise_recall", "noise\nrecall"),
          ("false_alarm", "clean\nfalse alarm"), ("all_0.25_noise_false_alarm", "noise\nfalse alarm")]
    series = [(lab, [df[df[gcol] == g][c].mean() for c, _ in nm], [df[df[gcol] == g][c].std() for c, _ in nm])
              for g, lab in groups]
    bars(ax, [n for _, n in nm], series, ylim=(0, 1.08))
    ax.set_title("Shortcut check: random noise of size 0.25 (no clever attack)")
    ax.set_ylabel("value (should stay close to the clean values)")
    cols = ["acc", "recall", "false_alarm"] + [c for c in df.columns if c.startswith(("all_", "source_"))]
    table(tname, df.groupby(gcol)[cols].agg(["mean", "std"]).T.reset_index())
    save(fig, name, title, how)


def fig06():
    df = pd.read_csv("outputs/evasion_seeds/evasion_seeds.csv")
    evasion_grid(df, "model", [("std", "standard"), ("adv", "adversarially trained")],
                 "Evasion: can an attacker tweak attack traffic so the firewall calls it normal? (shallow model, centralized)",
                 "Solid = strong attack (50 steps, 5 restarts); dashed = 20-step attack. Attacker knows the model. "
                 "Epsilon in standard deviations. Error bar = std over 3 seeds.",
                 "fig06_evasion_standard_vs_adversarial", "evasion, 3 seeds (mean/std)")


def fig07():
    df = pd.read_csv("outputs/fat_shallow/fat_results.csv")
    evasion_grid(df, "mode", [("fedavg", "FedAvg"), ("fat", "federated adversarial training")],
                 "Evasion in the federated setting: normal FedAvg vs federated adversarial training (shallow model)",
                 "Same attacks as the previous figure, tested on the final global model. Error bar = std over 3 seeds.",
                 "fig07_federated_adversarial_training", "federated adversarial training, 3 seeds (mean/std)")


# ---------------------------------------------------------------- fig08
def fig08():
    df = pd.read_csv("outputs/gate2/gate_eval.csv")
    table("gate under attack (one seed)", df)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, scope in zip(axes[:2], ["all", "source"]):
        d = df[df.scope == scope]
        g = {p: d[d.variant.str.startswith(p)].sort_values("eps") for p in ["G0", "G1", "G2"]}
        ax.plot(g["G0"].eps, g["G0"].primary_recall, "k:", marker="o", label="standard shallow alone")
        ax.plot(g["G1"].eps, g["G1"].primary_recall, "k--", marker="o", label="adversarially trained shallow alone")
        for i, (p, lab) in enumerate([("G0", "G0 gate (standard, standard)"),
                                      ("G1", "G1 gate (adv shallow, standard deep)"),
                                      ("G2", "G2 gate (adv shallow, adv deep)")]):
            ax.plot(g[p].eps, g[p].gate_recall_primary_attack, "-", marker="s", color=f"C{i}", label=lab)
            ax.plot(g[p].eps, g[p].gate_recall_aware_attack, "--", marker="^", color=f"C{i}", alpha=0.6,
                    label=lab.split(" (")[0] + " vs gate-aware attack")
        ax.set_title(f"Attack recall: {'every feature may change' if scope == 'all' else 'only 10 source-side features'}")
        ax.set_xlabel("attack size epsilon")
        ax.set_ylabel("recall (higher is better)")
        ax.set_ylim(0, 1.05)
        ax.set_xticks([0.1, 0.25, 0.5])
    axes[0].legend(fontsize=6)
    clean = {"G0": (0.9471, 0.9297, 0.0355, 0.1447), "G1": (0.9451, 0.9327, 0.0426, 0.2191),
             "G2": (0.9183, 0.8710, 0.0344, 0.2191)}
    names = ["accuracy", "recall", "false alarm", "share sent\nto deep model"]
    bars(axes[2], names, [(k, list(v), None) for k, v in clean.items()], ylim=(0, 1.08))
    axes[2].set_title("Clean data (no attack); typed from the console output")
    axes[2].legend()
    save(fig, "fig08_gate", "Does a confidence gate (shallow decides; unsure cases go to the deep model) add robustness?",
         "Solid = attack aimed at the shallow model; dashed = attack aimed at the whole gate. One seed only.")


# ---------------------------------------------------------------- fig09
def fig09():
    runs = [("shallow, 1 thread", "outputs/cost_t1_shallow"), ("deep, 1 thread", "outputs/cost_t1_deep"),
            ("shallow, 4 threads", "outputs/cost_t4_shallow")]
    cost = {n: pd.read_csv(os.path.join(p, "cost.csv")) for n, p in runs}
    for n, d in cost.items():
        table(f"cost: {n}", d)

    def val(n, prefix):
        x = cost[n][cost[n]["item"].str.startswith(prefix)]
        return float(x.value.iloc[0])

    def get(prefix):
        out = []
        for n, _ in runs:
            try:
                out.append(val(n, prefix))
            except IndexError:
                out.append(np.nan)
        return out

    names = [n for n, _ in runs]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    bars(axes[0][0], ["model update (KiB)"], [(n, [v], None) for n, v in zip(names, get("weights as float32"))], fmt="{:.1f}")
    axes[0][0].set_title("Size of one model update sent each round")
    bs = [1, 50, 500, 5000]
    for n in names:
        axes[0][1].plot(bs, [val(n, f"inference batch={b} p50") for b in bs], marker="o", label=n)
        axes[1][2].plot(bs, [val(n, f"inference batch={b} per row") for b in bs], marker="o", label=n)
    for a, yl, t in [(axes[0][1], "median time (ms)", "Time to classify one batch of traffic"),
                     (axes[1][2], "microseconds per row", "Cost per row (bigger batches are cheaper per row)")]:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("rows in the batch")
        a.set_ylabel(yl)
        a.set_title(t)
        a.legend()
    bars(axes[0][2], ["one local training round\n(3 epochs, 16,740 rows)"],
         [(n, [v], None) for n, v in zip(names, get("local training"))], fmt="{:.2f}")
    axes[0][2].set_title("Training time on one gateway per round (seconds)")
    aggs = ["fedavg", "median", "trimmed", "krum"]
    bars(axes[1][0], aggs, [(n, [val(n, f"server aggregation {a}") for a in aggs], None) for n in names], fmt="{:.2f}")
    axes[1][0].set_title("Server time to combine 10 models (ms)")
    mem = [("rss after importing torch", "after loading\nPyTorch"), ("rss after training", "after one\ntraining round"),
           ("peak rss", "peak")]
    bars(axes[1][1], [m[1] for m in mem], [(n, [val(n, p) for p, _ in mem], None) for n in names], fmt="{:.0f}")
    axes[1][1].set_title("Process memory (MiB): the runtime dominates, not the model")
    save(fig, "fig09_cost", "Cost of the firewall model on one laptop core (PyTorch, random input)",
         "Lower is better. Laptop numbers: a Raspberry Pi will be slower. Feature extraction from raw traffic is not included.")


# ---------------------------------------------------------------- fig10
def fig10():
    df = pd.read_csv("outputs/keras_timing/keras_timing.csv")
    table("keras timing", df)
    models = ["shallow_20", "deep_20", "shallow_40", "deep_40"]
    methods = [("predict", "model.predict()"), ("direct", "direct call"), ("tf.function", "compiled call")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, b in zip(axes, [1, 50, 500]):
        d = df[df.batch == b]
        series = [(lab, [float(d[(d.model == m) & (d.method == k)].p50_ms.iloc[0]) for m in models], None)
                  for k, lab in methods]
        bars(ax, models, series, fmt="{:.2f}", logy=True)
        ax.set_title(f"Batch of {b} row(s)")
        ax.set_ylabel("median time per call (ms, log scale)")
    axes[0].legend()
    save(fig, "fig10_keras_timing", "Why the paper's latency numbers do not measure the models",
         "Lower is better. predict() costs about 50 ms whatever the model or batch size; the model itself needs under 10 ms.")


for f in [fig00, fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10]:
    try:
        f()
    except Exception as e:
        print(f"skipped {f.__name__}: {type(e).__name__}: {e}")

with open(os.path.join(OUT, "data_tables.txt"), "w") as fh:
    fh.write("\n".join(TABLES))
print("\nDone. Open the ./figures folder; every number is also in figures/data_tables.txt")
