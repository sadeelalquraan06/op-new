"""Part 5 Visualizations: Convergence, Shift Scenario Comparisons, Concept Drift,
Emerging Class Detection/Update, and Per-Class Recall Analysis.

Reads CSV outputs from results/part5/ and writes high-DPI figures to results/part5/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part5_utils import OUT_DIR

COLORS = {
    "Original model": "#64748B",
    "Optimized model": "#2563EB",
    "XAI-based retrained model": "#EA580C",
    "XAI-based optimized model": "#059669",
}
SHORT_NAMES = {
    "Original model": "Original\n(192 feat)",
    "Optimized model": "Optimized\n(11 GA feat)",
    "XAI-based retrained model": "XAI Retrained\n(55 SHAP)",
    "XAI-based optimized model": "XAI Optimized\n(55 SHAP + PSO)",
}
MODEL_ORDER = list(COLORS.keys())


def plot_pso_convergence() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    seed_colors = {7: "#2563EB", 21: "#EA580C", 42: "#059669"}
    for seed in (7, 21, 42):
        df = pd.read_csv(OUT_DIR / f"task19_pso_seed{seed}_history.csv")
        ax.plot(
            df["Evaluation"],
            df["Best_So_Far_Macro_F1"],
            label=f"Seed {seed} (best={df['Best_So_Far_Macro_F1'].iloc[-1]:.5f})",
            color=seed_colors[seed],
            linewidth=2.0,
        )
    ax.set_xlabel("Particle Evaluation Count (8 particles × 8 iterations)")
    ax.set_ylabel("Best-So-Far Validation Macro-F1")
    ax.set_title("Task 19: PSO Convergence on XAI Dataset (55 SHAP Features)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "task19_pso_convergence.png", dpi=220)
    plt.close(fig)


def plot_scenario_comparison() -> None:
    old_df = pd.read_csv(OUT_DIR / "task20_old_test_comparison.csv")
    dec_df = pd.read_csv(OUT_DIR / "task20_shift_decomposition_metrics.csv")
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")

    scenarios = [
        ("Old Test\n(Historical)", "old"),
        ("P(Y) Shift Only\n(Isolated)", "B"),
        ("P(X) Shift Only\n(Isolated)", "C"),
        ("Combined\nP(X)+P(Y)", "D"),
        ("Concept Drift\n(15% Flip)", "d15"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(scenarios))
    width = 0.19

    for metric_idx, (metric_col_old, metric_col_dec, metric_col_sh, ylabel) in enumerate([
        ("Macro_F1", "Macro_F1_Mean", "Macro_F1", "Macro-F1"),
        ("Accuracy", "Accuracy_Mean", "Accuracy", "Accuracy"),
    ]):
        ax = axes[metric_idx]
        for i, mname in enumerate(MODEL_ORDER):
            vals = []
            for _, key in scenarios:
                if key == "old":
                    v = old_df.loc[old_df["Model"] == mname, metric_col_old].iloc[0]
                elif key in ("B", "C", "D"):
                    v = dec_df.loc[(dec_df["Model"] == mname) & (dec_df["Code"] == key), metric_col_dec].iloc[0]
                else:
                    v = sh_df.loc[(sh_df["Model"] == mname) & (sh_df["Scenario"] == "P(Y|X) - 15% Label Flip"), metric_col_sh].iloc[0]
                vals.append(float(v))
            bars = ax.bar(x + (i - 1.5) * width, vals, width, label=mname, color=COLORS[mname], alpha=0.92)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.008,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in scenarios], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Model Comparison Across Scenarios ({ylabel})")
        ax.set_ylim(0.0, 1.12 if ylabel == "Accuracy" else 0.92)
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT_DIR / "task20_model_comparison_scenarios.png", dpi=220)
    plt.close(fig)


def plot_concept_drift() -> None:
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")
    levels = [0, 15, 30, 45]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, metric, ylabel in [
        (axes[0], "Macro_F1", "Macro-F1"),
        (axes[1], "Accuracy", "Accuracy"),
    ]:
        for mname in MODEL_ORDER:
            ys = [
                float(sh_df.loc[(sh_df["Model"] == mname) & (sh_df["Scenario"] == f"P(Y|X) - {lv}% Label Flip"), metric].iloc[0])
                for lv in levels
            ]
            ax.plot(levels, ys, marker="o", linewidth=2.0, label=mname, color=COLORS[mname])
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{lv}%" for lv in levels])
        ax.set_xlabel("Simulated Concept Drift (Label Flip Percentage)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Concept Drift Degradation ({ylabel})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "task20_concept_drift_degradation.png", dpi=220)
    plt.close(fig)


def plot_emerging_class() -> None:
    unk_df = pd.read_csv(OUT_DIR / "task20_unknown_detection_metrics.csv")
    unk_val = unk_df[unk_df["Calibration"].str.startswith("Val")]
    upd_df = pd.read_csv(OUT_DIR / "task20_updated_classifier_multiseed.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    x = np.arange(len(MODEL_ORDER))
    w = 0.25

    # Panel 1: Unknown detection
    ax = axes[0]
    rec = [float(unk_val.loc[unk_val["Model"] == m, "Unknown_Recall"].iloc[0]) for m in MODEL_ORDER]
    f1 = [float(unk_val.loc[unk_val["Model"] == m, "Unknown_F1"].iloc[0]) for m in MODEL_ORDER]
    auroc = [float(unk_val.loc[unk_val["Model"] == m, "Unknown_AUROC"].iloc[0]) for m in MODEL_ORDER]

    for offset, vals, lbl, col in [
        (-w, rec, "Unknown Recall (Val 5% thr)", "#2563EB"),
        (0, f1, "Unknown F1 (Val 5% thr)", "#EA580C"),
        (w, auroc, "Unknown AUROC (threshold-free)", "#059669"),
    ]:
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODEL_ORDER], fontsize=8.5)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score")
    ax.set_title("(i) Emerging Class: Detection as Unknown")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=True, loc="upper right")

    # Panel 2: Updated 6-class classifier
    ax = axes[1]
    mf1_6 = [float(upd_df.loc[upd_df["Model"] == m, "Macro_F1_6class_Mean"].iloc[0]) for m in MODEL_ORDER]
    r_rec = [float(upd_df.loc[upd_df["Model"] == m, "Recon_Recall_Mean"].iloc[0]) for m in MODEL_ORDER]
    r_f1 = [float(upd_df.loc[upd_df["Model"] == m, "Recon_F1_Mean"].iloc[0]) for m in MODEL_ORDER]

    for offset, vals, lbl, col in [
        (-w, mf1_6, "6-Class Macro-F1", "#2563EB"),
        (0, r_rec, "Reconnaissance Recall", "#059669"),
        (w, r_f1, "Reconnaissance F1", "#EA580C"),
    ]:
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODEL_ORDER], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (5-split mean)")
    ax.set_title("(ii) Emerging Class: Updated 6-Class Classifier (20% Support)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "task20_emerging_class_comparison.png", dpi=220)
    plt.close(fig)


def plot_per_class_recall() -> None:
    old_df = pd.read_csv(OUT_DIR / "task20_old_test_comparison.csv")
    sh_df = pd.read_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv")
    new_df = sh_df[sh_df["Scenario"] == "P(X) - Covariate Shift (Combined Window)"]
    classes = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, df, title in [
        (axes[0], old_df, "Per-Class Recall on Old Test (Historical)"),
        (axes[1], new_df, "Per-Class Recall on New Window (Combined Shift)"),
    ]:
        mat = np.array([
            [float(df.loc[df["Model"] == m, f"Recall_{c}"].iloc[0]) for c in classes]
            for m in MODEL_ORDER
        ])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, fontsize=9)
        ax.set_yticks(np.arange(len(MODEL_ORDER)))
        ax.set_yticklabels([SHORT_NAMES[m].replace("\n", " ") for m in MODEL_ORDER], fontsize=8.5)
        ax.set_title(title)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_col = "white" if val > 0.55 else "black"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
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
    print("Generated all 5 Part 5 plots in results/part5/.")


if __name__ == "__main__":
    main()
