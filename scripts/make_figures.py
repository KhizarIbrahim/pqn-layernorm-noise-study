"""Generate all paper figures and summary tables from logged raw runs in results/raw/.

    python scripts/make_figures.py

Reads every completed run in results/raw/ (metadata.json status == "completed") and writes:
  figures/cartpole_reproduction.{pdf,png}  Fig. 1: CartPole-v1 5-seed baseline reproduction
  figures/noise_interaction.{pdf,png}      Fig. 2: 2x3 noise-level interaction (final return + per-seed dots)
  figures/learning_curves.{pdf,png}        Fig. 3: Acrobot-v1 learning curves split by noise level (LN vs No-LN)
  figures/diagnostics.{pdf,png}            Fig. 4: Mean Q-value and TD MSE loss across noise levels
  results/summary.csv and summary.tex      Full summary table (mean, SD, 95% bootstrap CI)
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

X = "env_steps"
FINAL = 3  # final performance of a run = mean of its last FINAL logged values
SMOOTH = {"train_return": 5, "eval_return": 1, "q_mean": 5, "td_loss": 5}
LABELS = {
    "train_return": "Training return",
    "eval_return": "Greedy eval return",
    "q_mean": "Mean Q-value",
    "td_loss": "TD MSE loss",
    "env_steps": "Environment steps",
}

# Colour-blind safe Okabe-Ito palette
C_LN = "#0072B2"    # blue: PQN with LayerNorm
C_NOLN = "#D55E00"  # vermillion: PQN without LayerNorm
C_CP_TR = "#0072B2"
C_CP_EV = "#009E73"

NOISE_LEVELS = [
    (0.0, "clean", r"Clean ($\sigma = 0.0$)"),
    (0.1, "noisy", r"Moderate noise ($\sigma = 0.1$)"),
    (0.25, "noisy025", r"High noise ($\sigma = 0.25$)"),
]

ROOT = Path(__file__).resolve().parents[1]


def set_pub_style():
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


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


def align_curves(runs_list, metric):
    curves = [series(rows, metric) for _, rows in sorted(runs_list)]
    curves = [c for c in curves if len(c[1]) > 0]
    if not curves:
        return None, None, None
    window = SMOOTH.get(metric, 1)
    length = min(len(c[1]) for c in curves)
    xs = curves[0][0][:length]
    if all(np.allclose(c[0][:length], xs) for c in curves):
        ys = np.array([smooth(c[1][:length], window) for c in curves])
    else:
        xs = np.linspace(max(c[0][0] for c in curves), min(c[0][-1] for c in curves), 200)
        ys = np.array([np.interp(xs, c[0], smooth(c[1], window)) for c in curves])
    finals = np.array([c[1][-min(FINAL, len(c[1])) :].mean() for c in curves])
    return xs, ys, finals


def save_fig(fig, stem):
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cartpole(conds, rng):
    if "cartpole_pqn_clean" not in conds:
        return
    set_pub_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    runs_list = conds["cartpole_pqn_clean"]["runs"]

    for metric, colour, label, ls in [
        ("train_return", C_CP_TR, "Training return (MA-5)", "-"),
        ("eval_return", C_CP_EV, "Greedy eval return", "--"),
    ]:
        xs, ys, _ = align_curves(runs_list, metric)
        if xs is None:
            continue
        ax.plot(xs / 1e5, ys.mean(axis=0), color=colour, lw=1.4, ls=ls, label=f"{label} (n={len(ys)})")
        if len(ys) > 1:
            lo, hi = bootstrap_ci(ys, rng)
            ax.fill_between(xs / 1e5, lo, hi, color=colour, alpha=0.18, lw=0)

    # Show individual greedy eval seed curves faintly to reveal seed sensitivity
    xs_e, ys_e, _ = align_curves(runs_list, "eval_return")
    if xs_e is not None:
        for row in ys_e:
            ax.plot(xs_e / 1e5, row, color=C_CP_EV, lw=0.45, alpha=0.35)

    ax.axhline(495.13, color="#555555", lw=0.9, ls=":", label="CleanRL ref. (495.1)")
    ax.set_xlabel(r"Environment steps ($\times 10^5$)")
    ax.set_ylabel("Episode return")
    ax.set_ylim(0, 530)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.85, edgecolor="none")
    fig.tight_layout()
    save_fig(fig, "cartpole_reproduction")


def plot_noise_interaction(conds, rng):
    set_pub_style()
    sigmas = [s for s, _, _ in NOISE_LEVELS]
    x_pos = np.arange(len(sigmas))
    fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.9), sharex=True)

    for ax, metric, ylabel in [
        (axes[0], "eval_return", "Final greedy eval return"),
        (axes[1], "td_loss", "Final TD MSE loss"),
    ]:
        for prefix, label, colour, marker, offset in [
            ("acrobot_pqn", "PQN (LayerNorm)", C_LN, "o", -0.07),
            ("acrobot_noln", "PQN (No LayerNorm)", C_NOLN, "s", +0.07),
        ]:
            means, lows, highs = [], [], []
            for idx, (_, suffix, _) in enumerate(NOISE_LEVELS):
                cname = f"{prefix}_{suffix}"
                if cname not in conds:
                    means.append(np.nan); lows.append(np.nan); highs.append(np.nan)
                    continue
                _, _, finals = align_curves(conds[cname]["runs"], metric)
                m = finals.mean()
                lo, hi = bootstrap_ci(finals, rng) if len(finals) > 1 else (m, m)
                means.append(m); lows.append(m - lo); highs.append(hi - m)
                # Individual seed markers
                jitter = np.linspace(-0.025, 0.025, len(finals))
                ax.scatter(np.full(len(finals), x_pos[idx] + offset) + jitter, finals,
                           color=colour, alpha=0.45, s=14, zorder=3, edgecolors="none")
            ax.errorbar(
                x_pos + offset, means, yerr=[lows, highs],
                color=colour, marker=marker, markersize=4.5, lw=1.4, capsize=3,
                label=label, zorder=4,
            )
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, lw=0.5)

    axes[0].axhline(-95.63, color="#555555", lw=0.85, ls=":", label="CleanRL clean ref. (−95.6)")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([r"$\sigma = 0.0$" + "\n(clean)", r"$\sigma = 0.1$" + "\n(moderate)", r"$\sigma = 0.25$" + "\n(high)"])
    axes[1].set_xlabel("Additive Gaussian observation noise")
    fig.tight_layout()
    save_fig(fig, "noise_interaction")


def plot_acrobot_learning_curves(conds, rng):
    set_pub_style()
    fig, axes = plt.subplots(3, 1, figsize=(3.55, 4.65), sharex=True, sharey=True)
    for idx, (_, suffix, title) in enumerate(NOISE_LEVELS):
        ax = axes[idx]
        for prefix, label, colour, ls in [
            ("acrobot_pqn", "PQN (LayerNorm)", C_LN, "-"),
            ("acrobot_noln", "PQN (No LayerNorm)", C_NOLN, "--"),
        ]:
            cname = f"{prefix}_{suffix}"
            if cname not in conds:
                continue
            xs, ys, _ = align_curves(conds[cname]["runs"], "eval_return")
            ax.plot(xs / 1e5, ys.mean(axis=0), color=colour, lw=1.4, ls=ls, label=f"{label} (n={len(ys)})")
            if len(ys) > 1:
                lo, hi = bootstrap_ci(ys, rng)
                ax.fill_between(xs / 1e5, lo, hi, color=colour, alpha=0.20, lw=0)
        ax.axhline(-95.63, color="#555555", lw=0.85, ls=":", label="CleanRL clean ref.")
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Eval return")
        ax.set_ylim(-515, -55)
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1].set_xlabel(r"Environment steps ($\times 10^5$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_fig(fig, "learning_curves")


def plot_diagnostics(conds, rng):
    set_pub_style()
    fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.85), sharex=True)
    specs = [
        ("acrobot_pqn_clean", "LN, clean", C_LN, ":"),
        ("acrobot_noln_clean", "No LN, clean", C_NOLN, ":"),
        ("acrobot_pqn_noisy025", r"LN, $\sigma=0.25$", C_LN, "-"),
        ("acrobot_noln_noisy025", r"No LN, $\sigma=0.25$", C_NOLN, "-"),
    ]
    for row_idx, (metric, ylabel, ylim) in enumerate([
        ("q_mean", "Mean Q-value (MA-5)", (-108, -15)),
        ("td_loss", "TD MSE loss (MA-5)", (0, 62)),
    ]):
        ax = axes[row_idx]
        for cname, label, colour, ls in specs:
            if cname not in conds:
                continue
            xs, ys, _ = align_curves(conds[cname]["runs"], metric)
            alpha_line = 0.7 if ls == ":" else 1.0
            lw = 1.15 if ls == ":" else 1.45
            ax.plot(xs / 1e5, ys.mean(axis=0), color=colour, lw=lw, ls=ls, alpha=alpha_line, label=label)
            if len(ys) > 1 and ls == "-":
                lo, hi = bootstrap_ci(ys, rng)
                ax.fill_between(xs / 1e5, lo, hi, color=colour, alpha=0.18, lw=0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1].set_xlabel(r"Environment steps ($\times 10^5$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_fig(fig, "diagnostics")


def main():
    runs, other = read_runs(ROOT / "results" / "raw")
    if not runs:
        raise SystemExit("No completed runs in results/raw/. Run scripts/run_all.py first.")

    conds = {}
    for meta, rows in runs:
        conds.setdefault(meta["name"], {"label": meta.get("label", meta["name"]), "runs": []})["runs"].append(
            (meta["seed"], rows)
        )

    rng = np.random.default_rng(0)
    plot_cartpole(conds, rng)
    plot_noise_interaction(conds, rng)
    plot_acrobot_learning_curves(conds, rng)
    plot_diagnostics(conds, rng)

    # Ordered summary table across all conditions and metrics
    ordered_names = [
        "cartpole_pqn_clean",
        "acrobot_pqn_clean",
        "acrobot_noln_clean",
        "acrobot_pqn_noisy",
        "acrobot_noln_noisy",
        "acrobot_pqn_noisy025",
        "acrobot_noln_noisy025",
    ]
    for name in sorted(conds):
        if name not in ordered_names:
            ordered_names.append(name)

    summary = []
    for name in ordered_names:
        if name not in conds:
            continue
        cond = conds[name]
        for metric in ("train_return", "eval_return", "q_mean", "td_loss"):
            _, _, finals = align_curves(cond["runs"], metric)
            if finals is None:
                continue
            lo, hi = bootstrap_ci(finals, rng) if len(finals) > 1 else (np.nan, np.nan)
            summary.append({
                "condition": name,
                "label": cond["label"],
                "metric": metric,
                "seeds": len(finals),
                "mean": float(finals.mean()),
                "sd": float(finals.std(ddof=1)) if len(finals) > 1 else np.nan,
                "ci_low": float(lo),
                "ci_high": float(hi),
            })

    out = ROOT / "results"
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

    print(f"{len(runs)} completed runs across {len(conds)} conditions.")
    for s in summary:
        if s["metric"] in ("train_return", "eval_return"):
            print(
                f"  {s['label']:<26} {s['metric']:<13} n={s['seeds']}  "
                f"mean {s['mean']:7.2f}  sd {s['sd']:6.2f}  95% CI [{s['ci_low']:7.2f}, {s['ci_high']:7.2f}]"
            )
    if other:
        print(f"Not included (report these in the paper): {', '.join(other)}")
    print("Wrote figures/*.pdf, figures/*.png, results/summary.csv, and results/summary.tex")


if __name__ == "__main__":
    main()
