"""Make figures and summary tables from logged raw runs in results/raw/.

    python scripts/make_figures.py

Reads every completed run in results/raw/ (metadata.json status == "completed"),
separates Acrobot-v1 2x2 study conditions from CartPole-v1 reproduction runs, and writes:
  figures/learning_curves.{pdf,png}  Acrobot-v1 train_return and greedy eval_return (95% bootstrap CI)
  figures/diagnostics.{pdf,png}      Acrobot-v1 q_mean and td_loss (95% bootstrap CI)
  figures/cartpole_reproduction.{pdf,png}  CartPole-v1 baseline reproduction (if present)
  results/summary.csv and results/summary.tex  Summary table across all completed conditions
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

X = "env_steps"
MAIN_METRICS = ["train_return", "eval_return"]
DIAG_METRICS = ["q_mean", "td_loss"]
SMOOTH = {"train_return": 5, "eval_return": 1, "q_mean": 5, "td_loss": 5}
FINAL = 3  # final performance of a run = mean of its last FINAL logged values
LABELS = {
    "train_return": "Training return",
    "eval_return": "Greedy eval return",
    "q_mean": "Mean Q-value",
    "td_loss": "TD MSE loss",
    "env_steps": "Environment steps",
}
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

ROOT = Path(__file__).resolve().parents[1]


def read_runs(raw: Path):
    runs, other = [], []
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        meta_file = folder / "metadata.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {"status": "unknown"}
        if meta.get("status") != "completed":
            other.append(f"{folder.name} ({meta.get('status')})")
            continue
        with open(folder / "progress.csv", newline="", encoding="utf-8") as f:
            runs.append((meta, list(csv.DictReader(f))))
    return runs, other


def series(rows, metric):
    points = [(float(r[X]), float(r[metric])) for r in rows if r.get(metric, "") != ""]
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def smooth(values, window):
    if window <= 1 or len(values) < 2:
        return values
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def bootstrap_ci(samples, rng, n_boot=10_000, level=0.95):
    samples = np.asarray(samples, dtype=float)
    means = samples[rng.integers(0, len(samples), size=(n_boot, len(samples)))].mean(axis=1)
    return np.percentile(means, [50 * (1 - level), 50 * (1 + level)], axis=0)


def latex(text):
    return str(text).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


def plot_group(conditions, metrics, out_stem, rng, summary, add_to_summary=True):
    if not conditions:
        return
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(len(metrics), 1, figsize=(3.6, 2.0 * len(metrics) + 0.4), squeeze=False)
    for k, (name, cond) in enumerate(sorted(conditions.items())):
        colour = COLOURS[k % len(COLOURS)]
        for m, metric in enumerate(metrics):
            curves = [series(rows, metric) for _, rows in sorted(cond["runs"])]
            curves = [c for c in curves if len(c[1]) > 0]
            if not curves:
                continue
            window = SMOOTH.get(metric, 1)
            length = min(len(c[1]) for c in curves)
            xs = curves[0][0][:length]
            if all(np.allclose(c[0][:length], xs) for c in curves):
                ys = np.array([smooth(c[1][:length], window) for c in curves])
            else:
                xs = np.linspace(max(c[0][0] for c in curves), min(c[0][-1] for c in curves), 200)
                ys = np.array([np.interp(xs, c[0], smooth(c[1], window)) for c in curves])
            ax = axes[m][0]
            ax.plot(xs, ys.mean(axis=0), color=colour, lw=1.2, label=f"{cond['label']} (n={len(ys)})")
            if len(ys) > 1:
                lo, hi = bootstrap_ci(ys, rng)
                ax.fill_between(xs, lo, hi, color=colour, alpha=0.20, lw=0)
            if add_to_summary:
                final = np.array([c[1][-min(FINAL, len(c[1])) :].mean() for c in curves])
                lo, hi = bootstrap_ci(final, rng) if len(final) > 1 else (np.nan, np.nan)
                summary.append({
                    "condition": name,
                    "label": cond["label"],
                    "metric": metric,
                    "seeds": len(final),
                    "mean": final.mean(),
                    "sd": final.std(ddof=1) if len(final) > 1 else np.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                })

    for m, metric in enumerate(metrics):
        ax = axes[m][0]
        window = SMOOTH.get(metric, 1)
        suffix = f"\n(MA-{window})" if window > 1 else ""
        ax.set_ylabel(LABELS.get(metric, metric) + suffix)
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1][0].set_xlabel(LABELS.get(X, X))
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{out_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    runs, other = read_runs(ROOT / "results" / "raw")
    if not runs:
        raise SystemExit("No completed runs in results/raw/. Run scripts/run_all.py first.")

    acrobot_conds = {}
    cartpole_conds = {}
    other_conds = {}
    for meta, rows in runs:
        name = meta["name"]
        target = acrobot_conds if name.startswith("acrobot") else (cartpole_conds if name.startswith("cartpole") else other_conds)
        target.setdefault(name, {"label": meta.get("label", name), "runs": []})["runs"].append((meta["seed"], rows))

    rng = np.random.default_rng(0)
    summary = []

    if acrobot_conds:
        plot_group(acrobot_conds, MAIN_METRICS, "learning_curves", rng, summary, add_to_summary=True)
        plot_group(acrobot_conds, DIAG_METRICS, "diagnostics", rng, summary, add_to_summary=True)
    if cartpole_conds:
        plot_group(cartpole_conds, MAIN_METRICS, "cartpole_reproduction", rng, summary, add_to_summary=True)
    if other_conds:
        plot_group(other_conds, MAIN_METRICS, "other_learning_curves", rng, summary, add_to_summary=True)

    out = ROOT / "results"
    if summary:
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        tex = ["\\begin{tabular}{llrrrr}", "\\toprule", "Condition & Metric & Seeds & Mean & SD & 95\\% CI \\\\", "\\midrule"]
        for s in summary:
            sd_str = f"{s['sd']:.2f}" if not np.isnan(s["sd"]) else "--"
            ci_str = f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}]" if not np.isnan(s["ci_low"]) else "--"
            tex.append(
                f"{latex(s['label'])} & {latex(LABELS.get(s['metric'], s['metric']))} & {s['seeds']} & "
                f"${s['mean']:.2f}$ & ${sd_str}$ & ${ci_str}$ \\\\"
            )
        tex += ["\\bottomrule", "\\end{tabular}"]
        (out / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"{len(runs)} completed runs across {len(acrobot_conds) + len(cartpole_conds) + len(other_conds)} conditions.")
    for s in summary:
        print(
            f"  {s['label']:<24} {s['metric']:<14} n={s['seeds']}  "
            f"mean {s['mean']:8.2f}  sd {s['sd']:6.2f}  95% CI [{s['ci_low']:.2f}, {s['ci_high']:.2f}]"
        )
    if other:
        print(f"Not included (report these in the paper): {', '.join(other)}")
    print("Wrote figures/*.pdf, figures/*.png, results/summary.csv, and results/summary.tex")


if __name__ == "__main__":
    main()
