#!/usr/bin/env python
"""
plot_results.py — figures and the results table for the report.

Reads, for every run in --runs:
    results/<run>/summary.csv, results/<run>/samples.jsonl, runs/<run>/train_log.jsonl
Writes to figures/ (150 dpi):
    1_accuracy_vs_budget.png   2_tokens_vs_budget.png   3_within_budget.png
    4_pareto.png               5_tokens_vs_difficulty.png   6_training_curves.png
    7_training_correctness_clipping.png
    results_table.md

Example:
    python plot_results.py --runs base,lam0,lamA,lamA_exact
"""

import argparse
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Fixed colour + marker per run (in --runs order), so colour is never the only cue.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DIFFICULTY_CAP = 7

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
    "font.size": 10, "legend.fontsize": 9, "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="base,lam0,lamA,lamB", help="comma-separated run names")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default="figures")
    p.add_argument("--difficulty_budget", type=int, default=400, help="budget used for figure 5")
    p.add_argument("--size_runs", default="",
                   help="figure 8 (effect of model size): 'base_small,trained_small,base_large,trained_large'; "
                        "these runs are also added to results_table.md")
    p.add_argument("--smooth", type=int, default=10, help="moving-average window for training curves")
    return p.parse_args(argv)


def style(i):
    return dict(color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)])


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def _num(v):
    return float(v) if v not in ("", None) else None


def load_summary(path):
    """-> (no_budget_row or None, [budgeted rows sorted by budget]); numeric fields as floats."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nobudget, budgeted = None, []
    for r in rows:
        parsed = {k: (r[k] if k == "budget" else _num(r[k])) for k in r}
        if r["budget"] == "none":
            nobudget = parsed
        else:
            parsed["B"] = int(r["budget"])
            budgeted.append(parsed)
    return nobudget, sorted(budgeted, key=lambda r: r["B"])


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_train_log(path):
    """Training-step log entries, deduplicated by step (a resumed run may re-log a step;
    the latest entry wins). Final summary entries without a reward are skipped."""
    by_step = {}
    for rec in load_jsonl(path):
        if "reward" in rec:
            by_step[rec["step"]] = rec
    return [by_step[s] for s in sorted(by_step)]


def moving_average(ys, w):
    out = []
    for i in range(len(ys)):
        window = [y for y in ys[max(0, i - w + 1):i + 1] if y is not None]
        out.append(sum(window) / len(window) if window else None)
    return out


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
def budget_line_figure(runs, data, key, ylabel, title, fname, out, scale=1.0, ylim=None,
                       identity=False):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    all_b = sorted({r["B"] for name in runs if name in data for r in data[name]["budgeted"]})
    for i, name in enumerate(runs):
        if name not in data or not data[name]["budgeted"]:
            continue
        rows = data[name]["budgeted"]
        ax.plot([r["B"] for r in rows], [r[key] * scale for r in rows], label=name,
                linewidth=1.8, markersize=6, clip_on=False, **style(i))
    if identity and all_b:
        ax.plot([all_b[0], all_b[-1]], [all_b[0], all_b[-1]], linestyle="--", color="grey",
                linewidth=1.2, label="budget")
    ax.set_xticks(all_b)
    ax.set_xlabel("Budget B written in the prompt (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="best")
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)
    print(f"  wrote {fname}")


def pareto_figure(runs, data, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, name in enumerate(runs):
        if name not in data:
            continue
        st = style(i)
        rows = data[name]["budgeted"]
        if rows:
            ax.plot([r["mean_tokens"] for r in rows], [r["accuracy"] * 100 for r in rows],
                    label=name, linewidth=1.8, markersize=6, **st)
        nb = data[name]["nobudget"]
        if nb:
            ax.plot([nb["mean_tokens"]], [nb["accuracy"] * 100], linestyle="none",
                    markersize=8, markerfacecolor="none", markeredgewidth=1.6,
                    label=None if rows else name, **st)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="grey", marker="o", linestyle="none",
                          markerfacecolor="none", markeredgewidth=1.4))
    labels.append("hollow = no-budget prompt")
    ax.legend(handles, labels, loc="best")
    ax.set_xlabel("Mean tokens spent per answer")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. cost (Pareto view)")
    fig.savefig(os.path.join(out, "4_pareto.png"))
    plt.close(fig)
    print("  wrote 4_pareto.png")


def difficulty_figure(runs, results_dir, budget, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    levels_seen, plotted = set(), 0
    for i, name in enumerate(runs):
        path = os.path.join(results_dir, name, "samples.jsonl")
        if not os.path.exists(path):
            continue
        groups = {}
        for r in load_jsonl(path):
            if r.get("budget") == budget:
                d = min(int(r["difficulty"]), DIFFICULTY_CAP)
                groups.setdefault(d, []).append(r["tokens"])
        if not groups:
            print(f"  [skip] {name}: no samples at budget {budget}")
            continue
        xs = sorted(groups)
        means = [sum(groups[d]) / len(groups[d]) for d in xs]
        sems = []
        for d in xs:
            v, k = groups[d], len(groups[d])
            if k > 1:
                m = sum(v) / k
                sems.append(math.sqrt(sum((x - m) ** 2 for x in v) / (k - 1)) / math.sqrt(k))
            else:
                sems.append(0.0)
        st = style(i)
        # Small horizontal offset per run so error bars of different runs do not overlap.
        dodge = (i - (len(runs) - 1) / 2) * 0.07
        ax.errorbar([x + dodge for x in xs], means, yerr=sems, label=name, linewidth=1.8,
                    markersize=6, capsize=3, color=st["color"], marker=st["marker"])
        levels_seen.update(xs)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        print("  [skip] 5_tokens_vs_difficulty.png (no data)")
        return
    ticks = sorted(levels_seen)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}+" if t == DIFFICULTY_CAP else str(t) for t in ticks])
    ax.set_xlabel("Difficulty (# calculator steps in the GSM8K reference solution)")
    ax.set_ylabel("Mean tokens spent (± s.e.)")
    ax.set_title(f"Tokens vs. difficulty at budget {budget}")
    ax.legend(loc="upper center", ncol=2)   # "best" overlapped the base error bar at difficulty 1
    fig.savefig(os.path.join(out, "5_tokens_vs_difficulty.png"))
    plt.close(fig)
    print("  wrote 5_tokens_vs_difficulty.png")


def _length_of(r):
    return r.get("completions/mean_length", r.get("completion_length"))


# Panels of the training figures: (title, y label, value getter, y limits).
TRAIN_PANELS_6 = [("Total reward", "Reward", lambda r: r.get("reward"), None),
                  ("Mean answer length during training", "Tokens", _length_of, None)]
# Figure 7 (for RQ4): the correctness reward is comparable across runs
# (the total reward is not: λ > 0 runs include a negative budget term), and the clipped ratio
# shows how often rollouts hit max_completion_length (320 for lite), which shortens answers
# even without a budget reward.
TRAIN_PANELS_7 = [("Correctness reward during training", "Fraction correct (strict)",
                   lambda r: r.get("rewards/correctness/mean"), (0, 1)),
                  ("Rollouts cut at max_completion_length", "Clipped ratio (%)",
                   lambda r: None if r.get("completions/clipped_ratio") is None
                   else 100 * r["completions/clipped_ratio"], (0, 100))]


def training_figure(runs, runs_dir, out, smooth, panels=TRAIN_PANELS_6, fname="6_training_curves.png"):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4))
    plotted = 0
    for i, name in enumerate(runs):
        path = os.path.join(runs_dir, name, "train_log.jsonl")
        if not os.path.exists(path):
            continue
        log = load_train_log(path)
        if not log:
            continue
        steps = [r["step"] for r in log]
        color = style(i)["color"]
        marker = style(i)["marker"]
        every = max(1, len(steps) // 10)
        for ax, (_, _, getter, _) in zip(axes, panels):
            ys = [getter(r) for r in log]
            if all(y is None for y in ys):
                continue
            ax.plot(steps, ys, color=color, alpha=0.25, linewidth=0.8)
            ax.plot(steps, moving_average(ys, smooth), color=color, linewidth=1.8,
                    marker=marker, markevery=every, markersize=5, label=name)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        print(f"  [skip] {fname} (no training logs)")
        return
    for ax, (title, ylabel, _, ylim) in zip(axes, panels):
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_ylabel(f"{ylabel} (faint: raw, solid: {smooth}-step mean)")
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)
    print(f"  wrote {fname}")


def size_figure(size_runs, data, out):
    """Figure 8: two model sizes. First half of size_runs = 0.5B (dashed), second half = 1.5B (solid), in the
    same role order, e.g. base,lam0,lamA_exact_nocap,base15,q15_lam0,q15_exact_nocap
    (blue = base, green = λ=0 control, orange = budget reward) or, without controls, 4 runs."""
    if len(size_runs) not in (4, 6) or any(r not in data for r in size_runs):
        print(f"  [skip] 8_model_size.png needs 4 or 6 runs with results, got {size_runs}")
        return
    half = len(size_runs) // 2
    role_colors = [COLORS[0], COLORS[2], COLORS[1]] if half == 3 else [COLORS[0], COLORS[1]]
    role_markers = ["o", "^", "s"] if half == 3 else ["o", "s"]
    styles = ([dict(color=c, linestyle="--", marker=m, alpha=0.7) for c, m in zip(role_colors, role_markers)] +
              [dict(color=c, linestyle="-", marker=m) for c, m in zip(role_colors, role_markers)])
    panels = [("mean_tokens", 1, "Mean tokens spent", "Tokens spent vs. budget", None),
              ("within_budget", 100, "Answers within budget (%)", "Budget adherence (tokens <= B)", (0, 100)),
              ("accuracy", 100, "Accuracy (%)", "Accuracy vs. budget", None)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    all_b = sorted({r["B"] for name in size_runs for r in data[name]["budgeted"]})
    for ax, (key, scale, ylabel, title, ylim) in zip(axes, panels):
        for i, (name, st) in enumerate(zip(size_runs, styles)):
            rows = data[name]["budgeted"]
            ax.plot([r["B"] for r in rows], [r[key] * scale for r in rows],
                    label=f"{name} ({'0.5B' if i < half else '1.5B'})", linewidth=1.8,
                    markersize=6, clip_on=False, **st)
        if key == "mean_tokens":
            ax.plot([all_b[0], all_b[-1]], [all_b[0], all_b[-1]], linestyle=":", color="grey",
                    linewidth=1.2, label="budget (y = B)")
        ax.set_xticks(all_b)
        ax.set_xlabel("Budget B written in the prompt (tokens)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.suptitle("Effect of model size (dashed: 0.5B, solid: 1.5B"
                 + ("; green: λ = 0 control" if half == 3 else "") + "; orange: target reward, λ = 0.5, no cap)")
    fig.savefig(os.path.join(out, "8_model_size.png"))
    plt.close(fig)
    print("  wrote 8_model_size.png")


def results_table(runs, data, out):
    lines = ["| Run | Budget | Accuracy % | Mean tokens | Within budget % | Format % |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in runs:
        if name not in data:
            continue
        rows = ([data[name]["nobudget"]] if data[name]["nobudget"] else []) + data[name]["budgeted"]
        for r in rows:
            within = "—" if r.get("within_budget") is None else f"{r['within_budget'] * 100:.1f}"
            lines.append(f"| {name} | {r['budget']} | {r['accuracy'] * 100:.1f} | "
                         f"{r['mean_tokens']:.1f} | {within} | {r['format_rate'] * 100:.1f} |")
    lines.append("")
    lines.append("Source: results/<run>/summary.csv (greedy decoding, GSM8K test). "
                 "Within budget = share of answers with tokens <= B.")
    with open(os.path.join(out, "results_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("  wrote results_table.md")


def main(argv=None):
    args = parse_args(argv)
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    size_runs = [r.strip() for r in args.size_runs.split(",") if r.strip()]
    os.makedirs(args.out, exist_ok=True)

    data = {}
    for name in runs + [r for r in size_runs if r not in runs]:
        path = os.path.join(args.results_dir, name, "summary.csv")
        if not os.path.exists(path):
            print(f"[warn] {path} not found - {name} is left out of the summary figures")
            continue
        nobudget, budgeted = load_summary(path)
        data[name] = {"nobudget": nobudget, "budgeted": budgeted}

    print(f"[plots] runs: {runs}")
    budget_line_figure(runs, data, "accuracy", "Accuracy (%)", "Accuracy vs. budget",
                       "1_accuracy_vs_budget.png", args.out, scale=100)
    budget_line_figure(runs, data, "mean_tokens", "Mean tokens spent", "Tokens spent vs. budget",
                       "2_tokens_vs_budget.png", args.out, identity=True)
    budget_line_figure(runs, data, "within_budget", "Answers within budget (%)",
                       "Budget adherence (tokens <= B)", "3_within_budget.png", args.out,
                       scale=100, ylim=(0, 100))
    pareto_figure(runs, data, args.out)
    difficulty_figure(runs, args.results_dir, args.difficulty_budget, args.out)
    training_figure(runs, args.runs_dir, args.out, args.smooth)
    training_figure(runs, args.runs_dir, args.out, args.smooth, TRAIN_PANELS_7,
                    "7_training_correctness_clipping.png")
    if size_runs:
        size_figure(size_runs, data, args.out)
    results_table(runs + [r for r in size_runs if r not in runs], data, args.out)


if __name__ == "__main__":
    main()
