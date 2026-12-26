"""Part 5 Visualizations (Upgraded):
  - Error bars (+/- 1 std across seeds / split repeats) on every bar & drift curve
  - Explicit sample counts (n=...) on every panel, scenario, and class label
  - Size-matched 25% controls shown alongside full Original/Optimized & XAI models
  - Reconnaissance Precision included explicitly in Emerging Class Panel (ii)

Reads CSV outputs from results/part5/ and writes high-DPI PNG figures to results/part5/.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part5_utils import OUT_DIR, load_all_xai_splits

MODEL_ORDER = [
    "Original model",
    "Original (25% size-matched)",
    "Optimized model",
    "Optimized (25% size-matched)",
    "XAI-based retrained model",
    "XAI-based optimized model",
]

COLORS = {
    "Original model": "#475569",
    "Original (25% size-matched)": "#94A3B8",
    "Optimized model": "#1D4ED8",
    "Optimized (25% size-matched)": "#60A5FA",
    "XAI-based retrained model": "#EA580C",
    "XAI-based optimized model": "#059669",
}

HATCHES = {
    "Original model": "",
    "Original (25% size-matched)": "//",
    "Optimized model": "",
    "Optimized (25% size-matched)": "//",
    "XAI-based retrained model": "",
    "XAI-based optimized model": "",
}

SHORT_LABELS = {
    "Original model": "Original\n(192f, 100%)",
    "Original (25% size-matched)": "Original\n(192f, 25%)",
    "Optimized model": "Optimized\n(11f, 100%)",
    "Optimized (25% size-matched)": "Optimized\n(11f, 25%)",
    "XAI-based retrained model": "XAI Retrained\n(55 SHAP)",
    "XAI-based optimized model": "XAI Optimized\n(55 SHAP+PSO)",
}


def plot_pso_convergence() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    seed_colors = {7: "#2563EB", 21: "#EA580C", 42: "#059669"}
    curves = []
    for seed in (7, 21, 42):
        df = pd.read_csv(OUT_DIR / f"task19_pso_seed{seed}_history.csv")
        y = df["Best_So_Far_Macro_F1"].to_numpy()
        x = df["Evaluation"].to_numpy()
        curves.append(y)
        ax.plot(
            x, y,
            label=f"Seed {seed} (best={y[-1]:.5f})",
            color=seed_colors[seed],
            linewidth=1.8,
            alpha=0.85,
        )

    curves_arr = np.vstack(curves)
    mean_c = curves_arr.mean(axis=0)
    std_c = curves_arr.std(axis=0, ddof=1)
    ax.plot(x, mean_c, color="#111827", linewidth=2.3, linestyle="--", label=f"Mean ± 1 std ({mean_c[-1]:.5f} ± {std_c[-1]:.5f})")
    ax.fill_between(x, mean_c - std_c, mean_c + std_c, color="#111827", alpha=0.12)

    ax.set_xlabel("Particle Evaluation Count (8 particles × 8 iterations; train n=18,350, clean val n=3,969)")
    ax.set_ylabel("Best-So-Far Clean Validation Macro-F1")
    ax.set_title("Task 19: PSO Convergence on XAI Dataset (Clean Out-of-Sample Val SHAP, 3 Seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "task19_pso_convergence.png", dpi=220)
    plt.close(fig)


def plot_scenario_comparison() -> None:
    old_df = pd.read_csv(OUT_DIR / "task20_old_test_comparison.csv")
    dec_df = pd.read_csv(OUT_DIR / "task20_shift_decomposition_metrics.csv")
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")

    n_old = int(old_df["Samples"].iloc[0])
    n_py = int(dec_df.loc[dec_df["Code"] == "B", "Samples_per_Eval"].iloc[0])
    n_px = int(dec_df.loc[dec_df["Code"] == "C", "Samples_per_Eval"].iloc[0])
    n_new = int(sh_df.loc[sh_df["Scenario"].str.startswith("Combined"), "Samples"].iloc[0])

    scenarios = [
        (f"Old Test\n(n={n_old:,})", "old"),
        (f"P(Y) Shift Only\n(n={n_py:,})", "B"),
        (f"P(X) Shift Only\n(n={n_px:,})", "C"),
        (f"Combined New\n(n={n_new:,})", "D"),
        (f"Concept Drift 15%\n(n={n_new:,})", "d15"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    x = np.arange(len(scenarios))
    width = 0.13

    for metric_idx, (m_base, ylabel, ymax) in enumerate([
        ("Macro_F1", "Macro-F1 (3-seed mean ± 1 std)", 0.94),
        ("Accuracy", "Accuracy (3-seed mean ± 1 std)", 1.13),
    ]):
        ax = axes[metric_idx]
        for i, mname in enumerate(MODEL_ORDER):
            means, stds = [], []
            for _, key in scenarios:
                if key == "old":
                    row = old_df[old_df["Model"] == mname].iloc[0]
                elif key in ("B", "C", "D"):
                    row = dec_df[(dec_df["Model"] == mname) & (dec_df["Code"] == key)].iloc[0]
                else:
                    row = sh_df[(sh_df["Model"] == mname) & (sh_df["Scenario"] == "P(Y|X) - 15% Label Flip")].iloc[0]
                means.append(float(row[f"{m_base}_Mean"]))
                stds.append(float(row[f"{m_base}_Std"]))

            offsets = x + (i - (len(MODEL_ORDER) - 1) / 2) * width
            bars = ax.bar(
                offsets, means, width,
                yerr=stds, capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
                label=mname,
                color=COLORS[mname],
                hatch=HATCHES[mname],
                edgecolor="#1F2937" if HATCHES[mname] else "none",
                linewidth=0.4,
                alpha=0.92,
            )
            for b, v, s in zip(bars, means, stds):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + s + 0.010,
                    f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in scenarios], fontsize=8.8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"6-Model Comparison Across Scenarios ({m_base.replace('_', '-')})")
        ax.set_ylim(0.0, ymax)
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT_DIR / "task20_model_comparison_scenarios.png", dpi=220)
    plt.close(fig)


def plot_concept_drift() -> None:
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")
    n_new = int(sh_df["Samples"].iloc[0])
    levels = [0, 15, 30, 45]
    scen_keys = [
        "Combined P(X)+P(Y) / Concept Drift 0% Reference",
        "P(Y|X) - 15% Label Flip",
        "P(Y|X) - 30% Label Flip",
        "P(Y|X) - 45% Label Flip",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    for ax, m_base, ylabel in [
        (axes[0], "Macro_F1", "Macro-F1 (3-seed mean ± 1 std)"),
        (axes[1], "Accuracy", "Accuracy (3-seed mean ± 1 std)"),
    ]:
        for mname in MODEL_ORDER:
            means, stds = [], []
            for sk in scen_keys:
                row = sh_df[(sh_df["Model"] == mname) & (sh_df["Scenario"] == sk)].iloc[0]
                means.append(float(row[f"{m_base}_Mean"]))
                stds.append(float(row[f"{m_base}_Std"]))
            is_ctrl = "25%" in mname
            ax.errorbar(
                levels, means, yerr=stds,
                marker="s" if is_ctrl else "o",
                linestyle="--" if is_ctrl else "-",
                linewidth=1.8 if is_ctrl else 2.2,
                capsize=3.5,
                label=mname,
                color=COLORS[mname],
                alpha=0.9,
            )
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{lv}%" for lv in levels])
        ax.set_xlabel(f"Simulated Concept Drift Label Flip % (known new records n={n_new:,})")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Concept Drift Degradation — {m_base.replace('_', '-')} (3 Seeds)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "task20_concept_drift_degradation.png", dpi=220)
    plt.close(fig)


def plot_emerging_class() -> None:
    unk_df = pd.read_csv(OUT_DIR / "task20_unknown_detection_metrics.csv")
    upd_df = pd.read_csv(OUT_DIR / "task20_updated_classifier_multiseed.csv")

    n_test_unk = int(unk_df["Test_Samples"].iloc[0])
    n_actual_unk = int(unk_df["Actual_Unknown"].iloc[0])
    n_known_unk = n_test_unk - n_actual_unk

    n_sup = int(upd_df["Support_Recon_Samples"].iloc[0])
    n_held_recon = int(upd_df["Heldout_Recon_Samples"].iloc[0])
    n_known_upd = int(upd_df["Known_Test_Samples"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.7))
    x = np.arange(len(MODEL_ORDER))

    # Panel (i): Unknown detection (clean Val 5th-percentile; 3-seed mean +/- std)
    ax = axes[0]
    w1 = 0.24
    metrics_p1 = [
        ("Unknown_Recall", "Unknown Recall (clean Val 5% thr)", "#2563EB"),
        ("Known_False_Alarm_Rate", "Known False-Alarm Rate (lower better)", "#DC2626"),
        ("Unknown_AUROC", "Unknown AUROC (threshold-free)", "#059669"),
    ]
    for idx, (col, lbl, color) in enumerate(metrics_p1):
        means = [float(unk_df.loc[unk_df["Model"] == m, f"{col}_Mean"].iloc[0]) for m in MODEL_ORDER]
        stds = [float(unk_df.loc[unk_df["Model"] == m, f"{col}_Std"].iloc[0]) for m in MODEL_ORDER]
        bars = ax.bar(
            x + (idx - 1) * w1, means, w1,
            yerr=stds, capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#111827"},
            label=lbl, color=color, alpha=0.90,
        )
        for b, v, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + s + 0.015,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.0, rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], fontsize=8.0)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score (3-seed mean ± 1 std)")
    ax.set_title(
        f"(i) Emerging Class: Unknown Detection (Clean Val 5% Thr)\n"
        f"Test n={n_test_unk:,} ({n_known_unk:,} known + {n_actual_unk} Recon)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    # Panel (ii): Updated 6-class classifier (5-repeat mean +/- std) INCLUDING Recon Precision!
    ax = axes[1]
    w2 = 0.19
    metrics_p2 = [
        ("Macro_F1_6class", "6-Class Macro-F1", "#2563EB"),
        ("Recon_Precision", "Reconnaissance Precision", "#7C3AED"),
        ("Recon_Recall", "Reconnaissance Recall", "#059669"),
        ("Recon_F1", "Reconnaissance F1", "#EA580C"),
    ]
    for idx, (col, lbl, color) in enumerate(metrics_p2):
        means = [float(upd_df.loc[upd_df["Model"] == m, f"{col}_Mean"].iloc[0]) for m in MODEL_ORDER]
        stds = [float(upd_df.loc[upd_df["Model"] == m, f"{col}_Std"].iloc[0]) for m in MODEL_ORDER]
        bars = ax.bar(
            x + (idx - 1.5) * w2, means, w2,
            yerr=stds, capsize=2.2,
            error_kw={"elinewidth": 1.0, "ecolor": "#111827"},
            label=lbl, color=color, alpha=0.90,
        )
        for b, v, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + s + 0.015,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=6.8, rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], fontsize=8.0)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score (5-split mean ± 1 std)")
    ax.set_title(
        f"(ii) Emerging Class: Updated 6-Class Classifier (20% Support)\n"
        f"Support n={n_sup} Recon | Test n={n_known_upd + n_held_recon:,} ({n_known_upd:,} known + {n_held_recon} Recon)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, frameon=True, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "task20_emerging_class_comparison.png", dpi=220)
    plt.close(fig)


def plot_per_class_recall() -> None:
    old_df = pd.read_csv(OUT_DIR / "task20_old_test_comparison.csv")
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")
    new_df = sh_df[sh_df["Scenario"].str.startswith("Combined")]

    xai = load_all_xai_splits(include_clean_val=False)
    y_old = xai["old_test"]["y"]
    y_new_known = xai["new"]["y"][xai["new"]["y"] != 5]

    classes = [(0, "Normal"), (1, "Generic"), (2, "Exploits"), (3, "Fuzzers"), (4, "DoS")]
    old_counts = {name: int((y_old == cid).sum()) for cid, name in classes}
    new_counts = {name: int((y_new_known == cid).sum()) for cid, name in classes}

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for ax, df, counts, title in [
        (axes[0], old_df, old_counts, f"Per-Class Recall on Old Test (3-Seed Mean ± Std, n={len(y_old):,})"),
        (axes[1], new_df, new_counts, f"Per-Class Recall on New Known Window (3-Seed Mean ± Std, n={len(y_new_known):,})"),
    ]:
        mat_mean = np.array([
            [float(df.loc[df["Model"] == m, f"Recall_{c}_Mean"].iloc[0]) for _, c in classes]
            for m in MODEL_ORDER
        ])
        mat_std = np.array([
            [float(df.loc[df["Model"] == m, f"Recall_{c}_Std"].iloc[0]) for _, c in classes]
            for m in MODEL_ORDER
        ])
        im = ax.imshow(mat_mean, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels([f"{c}\n(n={counts[c]:,})" for _, c in classes], fontsize=8.8)
        ax.set_yticks(np.arange(len(MODEL_ORDER)))
        ax.set_yticklabels([SHORT_LABELS[m].replace("\n", " ") for m in MODEL_ORDER], fontsize=8.3)
        ax.set_title(title, fontsize=10.5)
        for r in range(mat_mean.shape[0]):
            for c in range(mat_mean.shape[1]):
                val = mat_mean[r, c]
                sd = mat_std[r, c]
                txt_col = "white" if val > 0.55 else "black"
                ax.text(
                    c, r, f"{val:.3f}\n(±{sd:.3f})",
                    ha="center", va="center", color=txt_col, fontsize=7.6, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "task20_per_class_recall_heatmap.png", dpi=220)
    plt.close(fig)


def main() -> None:
    plot_pso_convergence()
    plot_scenario_comparison()
    plot_concept_drift()
    plot_emerging_class()
    plot_per_class_recall()
    print("Generated all 5 upgraded Part 5 plots with error bars, sample counts, controls, and Recon precision.")


if __name__ == "__main__":
    main()
