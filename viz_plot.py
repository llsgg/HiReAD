"""Generate Exp2 figures: SNR comparison and FPR comparison."""
import csv
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = "/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex/exp2_snr/exp2_snr_stats.csv"
OUT_DIR = "/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex/exp2_snr/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Read CSV
rows = []
with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)

classes = ["carpet", "screw", "toothbrush"]
configs = ["F3-F6", "F6-F9", "F9-F12", "multi"]
config_colors = {"F3-F6": "#4C72B0", "F6-F9": "#55A868", "F9-F12": "#C44E52", "multi": "#8172B2"}

# --- Figure 1: SNR bar chart (3 classes × 4 configs) ---
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(classes))
width = 0.18

for i, config in enumerate(configs):
    snrs = []
    for cls in classes:
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                snrs.append(float(r["snr"]))
                break
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, snrs, width, label=config,
                  color=config_colors[config], edgecolor="white", linewidth=0.5)
    # Highlight multi bar
    if config == "multi":
        for bar in bars:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.5)

ax.set_xlabel("Class", fontsize=13)
ax.set_ylabel("SNR (Anomaly μ / Normal p95)", fontsize=13)
ax.set_title("Signal-to-Noise Ratio: Single Pair vs Multi-Pair Ensemble", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(classes, fontsize=12)
ax.legend(fontsize=11, title="Diff Config", title_fontsize=11)

# Add value labels on bars
for i, config in enumerate(configs):
    for j, cls in enumerate(classes):
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                val = float(r["snr"])
                offset = (i - 1.5) * width
                ax.text(x[j] + offset, val + 0.015, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=0)

ax.set_ylim(0.9, 2.0)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "snr_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: snr_comparison.png")

# --- Figure 2: FPR@80%TPR bar chart ---
fig, ax = plt.subplots(figsize=(10, 6))

for i, config in enumerate(configs):
    fprs = []
    for cls in classes:
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                fprs.append(float(r["fpr_at_80tpr"]) * 100)  # Convert to %
                break
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, fprs, width, label=config,
                  color=config_colors[config], edgecolor="white", linewidth=0.5)
    if config == "multi":
        for bar in bars:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.5)

ax.set_xlabel("Class", fontsize=13)
ax.set_ylabel("FPR @ 80% TPR (%)", fontsize=13)
ax.set_title("False Positive Rate: Single Pair vs Multi-Pair Ensemble", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(classes, fontsize=12)
ax.legend(fontsize=11, title="Diff Config", title_fontsize=11)

for i, config in enumerate(configs):
    for j, cls in enumerate(classes):
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                val = float(r["fpr_at_80tpr"]) * 100
                offset = (i - 1.5) * width
                ax.text(x[j] + offset, val + 0.3, f"{val:.1f}",
                        ha="center", va="bottom", fontsize=7.5)

ax.set_ylim(0, 27)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fpr_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fpr_comparison.png")

# --- Figure 3: Combined SNR + FPR (2 panels) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Left: SNR
for i, config in enumerate(configs):
    snrs = []
    for cls in classes:
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                snrs.append(float(r["snr"]))
                break
    offset = (i - 1.5) * width
    bars = ax1.bar(x + offset, snrs, width, label=config,
                   color=config_colors[config], edgecolor="white", linewidth=0.5)
    if config == "multi":
        for bar in bars:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.5)

ax1.set_xlabel("Class", fontsize=12)
ax1.set_ylabel("SNR (higher = better)", fontsize=12)
ax1.set_title("(a) Signal-to-Noise Ratio", fontsize=13, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(classes, fontsize=11)
ax1.legend(fontsize=10, title="Diff Config", title_fontsize=10)
ax1.set_ylim(0.9, 2.0)

# Right: FPR
for i, config in enumerate(configs):
    fprs = []
    for cls in classes:
        for r in rows:
            if r["class"] == cls and r["config"] == config:
                fprs.append(float(r["fpr_at_80tpr"]) * 100)
                break
    offset = (i - 1.5) * width
    bars = ax2.bar(x + offset, fprs, width, label=config,
                   color=config_colors[config], edgecolor="white", linewidth=0.5)
    if config == "multi":
        for bar in bars:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.5)

ax2.set_xlabel("Class", fontsize=12)
ax2.set_ylabel("FPR @ 80% TPR % (lower = better)", fontsize=12)
ax2.set_title("(b) False Positive Rate", fontsize=13, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(classes, fontsize=11)
ax2.legend(fontsize=10, title="Diff Config", title_fontsize=10)
ax2.set_ylim(0, 27)

plt.suptitle("Multi-Pair Ensemble vs Single Pair: SNR & FPR Comparison",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "snr_fpr_combined.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: snr_fpr_combined.png")

print("All figures saved to:", OUT_DIR)
