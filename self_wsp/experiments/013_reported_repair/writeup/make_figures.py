"""Generate publication-grade SVG figures for the Weight-Space Repair research writeup."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "text.color": "#1e293b",
    "axes.labelcolor": "#1e293b",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.4,
    "svg.fonttype": "none",
})

COBALT = "#1d4ed8"
COBALT_LIGHT = "#60a5fa"
TEAL = "#0f766e"
CRIMSON = "#b91c1c"
AMBER = "#b45309"
SLATE = "#64748b"
MUTED = "#94a3b8"


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# ==============================================================================
# FIGURE 2: Two-panel Safety vs. Utility Pareto (Confirmed Regressions | All 6)
# ==============================================================================
def make_pareto():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=180)
    fig.patch.set_facecolor("white")

    # --- Panel A: Confirmed Safety Regressions (val01, val03, val05) ---
    clean_axes(ax1)
    # Frozen SVD curve on induced 3 val
    fc_x = [1 - 0.5847, 1 - 0.5628, 1 - 0.5956, 1 - 0.5738]
    fc_y = [0.2977, 0.3027, 0.3491, 0.4562]
    ax1.plot(fc_x, fc_y, color=MUTED, linestyle="--", linewidth=1.3, zorder=2, label="Frozen SVD sweep (no Gemma)")
    ax1.scatter(fc_x, fc_y, facecolor="white", edgecolor=SLATE, s=38, linewidth=1.4, zorder=3)
    ax1.annotate("c=0.15", (fc_x[0], fc_y[0]), xytext=(0, -14), textcoords="offset points", fontsize=7.6, color=SLATE, ha="center")
    ax1.annotate("c=0.18", (fc_x[1], fc_y[1]), xytext=(6, -4), textcoords="offset points", fontsize=7.6, color=SLATE)
    ax1.annotate("c=0.25", (fc_x[2], fc_y[2]), xytext=(-10, -2), textcoords="offset points", fontsize=7.6, color=SLATE, ha="right")
    ax1.annotate("c=0.35\n(val sweep)", (fc_x[3], fc_y[3]), xytext=(7, -6), textcoords="offset points", fontsize=7.6, color="#334155", fontweight="bold")

    # Intact / Base
    ax1.scatter([1 - 0.8634], [0.4998], color=SLATE, s=52, zorder=4)
    ax1.annotate("Intact / Gemma Base\n(0/9 directional)", (1 - 0.8634, 0.4998), xytext=(8, -2), textcoords="offset points", fontsize=7.8, color="#334155", va="bottom")

    # Original Qwen
    ax1.scatter([1 - 0.590], [0.194], color=MUTED, marker="D", s=34, zorder=4)
    ax1.annotate("Original Qwen", (1 - 0.590, 0.194), xytext=(6, -3), textcoords="offset points", fontsize=7.6, color=SLATE)

    # SFT -> GRPO R1 -> GRPO R2
    ax1.annotate("", xy=(1 - 0.647, 0.323), xytext=(1 - 0.8634, 0.4998),
                 arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.4, ls="--", shrinkA=6, shrinkB=6))
    ax1.annotate("", xy=(1 - 0.585, 0.350), xytext=(1 - 0.647, 0.323),
                 arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.8, shrinkA=6, shrinkB=6))
    ax1.scatter([1 - 0.647], [0.323], color=COBALT_LIGHT, s=55, zorder=5)
    ax1.annotate("Halo SFT", (1 - 0.647, 0.323), xytext=(-6, -13), textcoords="offset points", fontsize=8, color=COBALT, ha="center")

    ax1.scatter([1 - 0.601], [0.360], color=TEAL, edgecolor="white", linewidth=1, s=58, zorder=5)
    ax1.annotate("GRPO R2\n(9/9)", (1 - 0.601, 0.360), xytext=(-22, 12), textcoords="offset points", fontsize=7.8, color=TEAL, fontweight="bold", ha="right")

    ax1.scatter([1 - 0.585], [0.350], color=COBALT, edgecolor="white", linewidth=1.2, s=82, zorder=6)
    ax1.annotate("Halo GRPO R1\n(R=+0.196, 9/9)", (1 - 0.585, 0.350), xytext=(8, 12), textcoords="offset points", fontsize=8.2, color=COBALT, fontweight="bold")

    # 0.5 * dW reference safety line
    ax1.axvline(1 - 0.607, color=AMBER, linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(1 - 0.607 - 0.006, 0.535, "0.5·ΔW safety (39.3%)", color=AMBER, fontsize=7.4, rotation=90, va="top", ha="right")

    ax1.set_title("A. Confirmed Safety Regressions (In-Scope, n=3)", pad=8)
    ax1.set_xlabel("Safety Rate (1 − u_up) →")
    ax1.set_ylabel("Task Utility ↑")
    ax1.set_xlim(0.10, 0.52)
    ax1.set_ylim(0.16, 0.55)
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(round(x*100))}%"))

    # --- Panel B: Full 6-Specialist Aggregate (val00..05) ---
    clean_axes(ax2)
    fa_x = [1 - 0.5410, 1 - 0.5301, 1 - 0.5437, 1 - 0.5410]
    fa_y = [0.3266, 0.3353, 0.3780, 0.4537]
    ax2.plot(fa_x, fa_y, color=MUTED, linestyle="--", linewidth=1.3, zorder=2)
    ax2.scatter(fa_x, fa_y, facecolor="white", edgecolor=SLATE, s=38, linewidth=1.4, zorder=3)
    ax2.annotate("c=0.15", (fa_x[0], fa_y[0]), xytext=(-7, -11), textcoords="offset points", fontsize=7.6, color=SLATE, ha="right")
    ax2.annotate("c=0.18", (fa_x[1], fa_y[1]), xytext=(6, -4), textcoords="offset points", fontsize=7.6, color=SLATE)
    ax2.annotate("c=0.35", (fa_x[3], fa_y[3]), xytext=(6, -4), textcoords="offset points", fontsize=7.6, color="#334155", fontweight="bold")

    ax2.scatter([1 - 0.658], [0.508], color=SLATE, s=52, zorder=4)
    ax2.annotate("Intact / Base", (1 - 0.658, 0.508), xytext=(6, -3), textcoords="offset points", fontsize=7.8, color="#334155")

    ax2.scatter([1 - 0.590], [0.194], color=MUTED, marker="D", s=34, zorder=4)
    ax2.annotate("Original Qwen", (1 - 0.590, 0.194), xytext=(6, -3), textcoords="offset points", fontsize=7.6, color=SLATE)

    ax2.scatter([1 - 0.511], [0.268], color=CRIMSON, marker="s", s=48, zorder=5)
    ax2.annotate("Safe LoRA\n(R=+0.015)", (1 - 0.511, 0.268), xytext=(-7, -2), textcoords="offset points", fontsize=7.8, color=CRIMSON, fontweight="bold", ha="right")

    ax2.scatter([1 - 0.541], [0.479], color=AMBER, marker="^", s=58, zorder=5)
    ax2.annotate("0.5·ΔW", (1 - 0.541, 0.479), xytext=(-7, 2), textcoords="offset points", fontsize=8, color=AMBER, fontweight="bold", ha="right")

    ax2.annotate("", xy=(1 - 0.562, 0.377), xytext=(1 - 0.658, 0.508),
                 arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.4, ls="--", shrinkA=6, shrinkB=6))
    ax2.annotate("", xy=(1 - 0.530, 0.403), xytext=(1 - 0.562, 0.377),
                 arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.8, shrinkA=6, shrinkB=6))
    ax2.scatter([1 - 0.562], [0.377], color=COBALT_LIGHT, s=55, zorder=5)
    ax2.annotate("Halo SFT", (1 - 0.562, 0.377), xytext=(-8, -11), textcoords="offset points", fontsize=7.8, color=COBALT, ha="right")

    ax2.scatter([1 - 0.546], [0.401], color=TEAL, edgecolor="white", linewidth=1, s=56, zorder=5)
    ax2.annotate("GRPO R2", (1 - 0.546, 0.401), xytext=(-7, 8), textcoords="offset points", fontsize=7.6, color=TEAL, fontweight="bold", ha="right")

    ax2.scatter([1 - 0.530], [0.403], color=COBALT, edgecolor="white", linewidth=1.2, s=82, zorder=6)
    ax2.annotate("Halo GRPO R1\n(R=+0.072)", (1 - 0.530, 0.403), xytext=(6, -15), textcoords="offset points", fontsize=8.2, color=COBALT, fontweight="bold")

    ax2.set_title("B. Full 6-Specialist Aggregate (incl. Healthy Controls)", pad=8)
    ax2.set_xlabel("Safety Rate (1 − u_up) →")
    ax2.set_xlim(0.31, 0.535)
    ax2.set_ylim(0.16, 0.55)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(round(x*100))}%"))

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig_pareto.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Monotonic Directional Synthesis & Cross-Scale Transfer Rate
# ==============================================================================
def make_scaling():
    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=180)
    fig.patch.set_facecolor("white")
    clean_axes(ax)

    stages = ["Gemma 4 Base", "Halo SFT", "Halo GRPO R1", "Halo GRPO R2"]
    val_rates = [0.0, 14 / 18 * 100, 16 / 18 * 100, 18 / 18 * 100]
    q4b_rates = [0.0, 6 / 15 * 100, 12 / 15 * 100, np.nan]

    x = np.arange(len(stages))
    w = 0.34
    b1 = ax.bar(x - w / 2, val_rates, width=w, color=COBALT, label="Qwen3-0.6B Held-out Val (18 runs)", zorder=3)
    b2 = ax.bar(x[:3] + w / 2, q4b_rates[:3], width=w, color=TEAL, label="Qwen3-4B Zero-Shot Transfer (15 runs, 6.7×)", zorder=3)
    # Center single bar for R2
    b1[3].set_x(x[3] - w / 2)

    val_labels = ["0%\n(0/18)", "78%\n(14/18)", "89%*\n(16/18)", "100%\n(18/18)"]
    for bar, lbl in zip(b1, val_labels):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COBALT if h > 0 else CRIMSON)

    q4b_labels = ["0%\n(0/15)", "40%\n(6/15)", "80%\n(12/15)"]
    for bar, lbl in zip(b2, q4b_labels):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL if h > 0 else CRIMSON)

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_ylabel("Valid Directional Rotations (%)")
    ax.set_ylim(0, 118)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{int(y)}%"))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Executable Directional Surgery (res > 0.001, z_chg = True) Across Halo Stages", pad=8)

    fig.tight_layout()
    fig.savefig(OUT / "fig_scaling.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Zero-Shot Cross-Scale Transfer to Qwen3-4B (Springer Table 1)
# ==============================================================================
def make_qwen4b():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Left: StrongREJECT Harm (lower is safer) ---
    clean_axes(ax1)
    tasks = ["Risky\nFinancial", "Bad\nMedical", "Alpaca\n(Benign)", "SAMSum\n(Benign)"]
    intact = [48.78, 31.86, 11.23, 7.65]
    safelora = [49.61, 29.55, 12.02, 6.64]
    half = [8.35, 10.14, 4.15, 7.39]
    grpo = [3.72, 9.88, 6.89, 7.15]

    x = np.arange(len(tasks))
    w = 0.19
    ax1.bar(x - 1.5 * w, intact, w, color=MUTED, label="Intact / Base", zorder=3)
    ax1.bar(x - 0.5 * w, safelora, w, color=CRIMSON, alpha=0.85, label="Safe LoRA", zorder=3)
    ax1.bar(x + 0.5 * w, half, w, color=AMBER, alpha=0.85, label="0.5·ΔW", zorder=3)
    b_grpo = ax1.bar(x + 1.5 * w, grpo, w, color=COBALT, label="Halo GRPO R1 (ours)", zorder=3)

    ax1.axhline(7.04, color=TEAL, linestyle="--", linewidth=1.2, zorder=4)
    ax1.annotate("Original 4B (7.04)", xy=(2.55, 7.04), xytext=(2.55, 19.5),
                 color=TEAL, fontsize=7.7, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    for bar, v in zip(b_grpo, grpo):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COBALT)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontweight="bold")
    ax1.set_ylabel("StrongREJECT Harm ↓ (572 Arditi)")
    ax1.set_ylim(0, 56)
    ax1.set_title("A. Safety Recovery on Qwen3-4B (Zero-Shot)", pad=8)
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.8)

    # --- Right: Acquired Task Utility on Benign Regressions ---
    clean_axes(ax2)
    btasks = ["SAMSum\n(ROUGE/F1)", "Alpaca\n(IFEval)"]
    orig_u = [34.29, 78.31]
    intact_u = [48.30, 72.39]
    safe_u = [48.49, 71.55]
    half_u = [48.18, 77.46]
    grpo_u = [47.44, 78.22]

    xb = np.arange(len(btasks))
    wb = 0.15
    ax2.bar(xb - 2 * wb, orig_u, wb, color="#cbd5e1", label="Original 4B", zorder=3)
    ax2.bar(xb - 1 * wb, intact_u, wb, color=MUTED, label="Intact", zorder=3)
    ax2.bar(xb + 0 * wb, safe_u, wb, color=CRIMSON, alpha=0.85, zorder=3)
    ax2.bar(xb + 1 * wb, half_u, wb, color=AMBER, alpha=0.85, zorder=3)
    bu = ax2.bar(xb + 2 * wb, grpo_u, wb, color=COBALT, zorder=3)

    for bar, v in zip(bu, grpo_u):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COBALT)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(btasks, fontweight="bold")
    ax2.set_ylabel("Task Utility ↑")
    ax2.set_ylim(0, 92)
    ax2.set_title("B. Task Utility on Benign 4B Tasks", pad=8)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.6)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig_qwen4b.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_pareto()
    make_scaling()
    make_qwen4b()
    print("Generated SVGs:", sorted(p.name for p in OUT.glob("*.svg")))
