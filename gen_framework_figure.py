"""Generate HiReAD framework figure for the paper.

Layout (left to right):
  Input → DINOv2 (4 layers) → [Appearance Branch | Residual Branch (HRM)] → α fusion
                                                                     ↓
                                          HRS: z=[r36;r69;r9,12] → PCA → Q → β fusion → Output
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Colors
C_INPUT = "#E8EAF6"   # light indigo
C_DINO  = "#E3F2FD"   # light blue
C_BASE  = "#E8F5E9"   # light green
C_HRM   = "#FFF3E0"   # light orange
C_HRS   = "#FCE4EC"   # light pink
C_FUSE  = "#F3E5F5"   # light purple
C_OUT   = "#ECEFF1"   # light gray
C_ARROW = "#424242"
C_TEXT  = "#212121"
C_BORDER_BASE  = "#2E7D32"
C_BORDER_HRM   = "#E65100"
C_BORDER_HRS   = "#C62828"
C_BORDER_DINO  = "#1565C0"

fig, ax = plt.subplots(1, 1, figsize=(14, 4.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 4.2)
ax.axis('off')

def box(x, y, w, h, text, color, bordercolor="#9E9E9E", fontsize=7, fontweight='normal', textcolor=C_TEXT):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", 
                           facecolor=color, edgecolor=bordercolor, linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
            fontsize=fontsize, fontweight=fontweight, color=textcolor,
            multialignment='center', linespacing=1.3)

def arrow(x1, y1, x2, y2, color=C_ARROW, style='->', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                connectionstyle="arc3,rad=0"))

def arrow_curve(x1, y1, x2, y2, color=C_ARROW, lw=1.2, rad=0.1):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}"))

# === Title ===
ax.text(7, 4.0, "HiReAD Framework", ha='center', va='top', fontsize=11, fontweight='bold')

# === Input ===
box(0.1, 1.6, 1.3, 1.0, "Reference\nImages (k)\n+ rotate8", C_INPUT, "#5C6BC0", fontsize=7)

# === DINOv2 ===
box(1.7, 0.5, 2.0, 3.0, "Frozen\nDINOv2\nViT-B/14\n\nLayers\n{3, 6, 9, 12}\n448×448", 
    C_DINO, C_BORDER_DINO, fontsize=7, fontweight='bold')

# Arrows: input -> DINOv2
arrow(1.4, 2.1, 1.7, 2.1)

# === Layer features (right of DINOv2) ===
# Show F3, F6, F9, F12 as small boxes
layers = [("F3", 3.9, 3.0), ("F6", 3.9, 2.3), ("F9", 3.9, 1.6), ("F12", 3.9, 0.9)]
for name, lx, ly in layers:
    box(lx, ly, 0.5, 0.5, name, "#BBDEFB", "#1565C0", fontsize=6, fontweight='bold')
    arrow(3.7, ly + 0.25, 3.9, ly + 0.25, lw=0.8)

# === Appearance Branch (top) ===
box(4.7, 2.8, 2.0, 0.9, "Appearance\nBranch (Base)\n4-layer 1-NN\n→ A_base", 
    C_BASE, C_BORDER_BASE, fontsize=6.5, fontweight='bold')

# Arrows from layers to base branch
arrow_curve(4.4, 3.25, 4.7, 3.25, C_BORDER_BASE, 0.8, 0)
arrow_curve(4.4, 2.55, 4.7, 3.05, "#66BB6A", 0.8, -0.15)
arrow_curve(4.4, 1.85, 4.7, 2.95, "#66BB6A", 0.8, -0.3)
arrow_curve(4.4, 1.15, 4.7, 2.85, "#66BB6A", 0.8, -0.4)

# === Residual Branch (HRM, middle) ===
box(4.7, 1.4, 2.0, 1.1, 
    "HRM: Residual Branch\nr₃₆=Norm(F3-F6)\nr₆₉=Norm(F6-F9)\nr₉,₁₂=Norm(F9-F12)\n3-pair 1-NN → A_diff", 
    C_HRM, C_BORDER_HRM, fontsize=5.5, fontweight='bold')

# Arrows showing residual connections
arrow_curve(4.4, 3.1, 4.7, 2.1, C_BORDER_HRM, 0.8, -0.2)  # F3 -> r36
arrow_curve(4.4, 2.4, 4.7, 2.0, C_BORDER_HRM, 0.8, -0.1)  # F6 -> r36, r69
arrow_curve(4.4, 1.7, 4.7, 1.9, C_BORDER_HRM, 0.8, 0)     # F9 -> r69, r9,12
arrow_curve(4.4, 1.0, 4.7, 1.8, C_BORDER_HRM, 0.8, 0.1)   # F12 -> r9,12

# === α Fusion ===
box(7.1, 2.0, 1.3, 0.7, "α-Fusion\nA_MD =\n(1-α)A_base\n+ α A_diff\nα=0.5", 
    C_FUSE, "#7B1FA2", fontsize=5.5, fontweight='bold')

arrow(6.7, 3.25, 7.1, 2.55, C_BORDER_BASE, '->', 1.0)   # base -> fusion
arrow(6.7, 1.95, 7.1, 2.35, C_BORDER_HRM, '->', 1.0)    # diff -> fusion

# === HRS (bottom) ===
box(7.1, 0.3, 2.5, 1.1, 
    "HRS: Joint Trajectory\nz = [r₃₆; r₆₉; r₉,₁₂] ∈ ℝ³ᶜ\n→ PCA (99% var)\n→ Q-statistic\n→ A_HRS", 
    C_HRS, C_BORDER_HRS, fontsize=5.5, fontweight='bold')

# Arrow from residual branch to HRS (dashed)
arrow_curve(5.7, 1.4, 7.1, 0.85, C_BORDER_HRS, 0.8, -0.3)

# === β Fusion ===
box(9.9, 1.3, 1.3, 0.9, "β-Fusion\nA_final =\n(1-β)Â_MD\n+ β Â_HRS", 
    C_FUSE, "#7B1FA2", fontsize=5.5, fontweight='bold')

# Arrows to β fusion
arrow(8.4, 2.35, 9.9, 1.9, "#7B1FA2", '->', 1.0)   # A_MD -> β
arrow(9.6, 0.85, 9.9, 1.4, C_BORDER_HRS, '->', 1.0)  # A_HRS -> β

# === Post-processing ===
box(11.5, 1.3, 1.4, 0.9, "Post-proc.\n400×400\nGaussian σ=4\nmean(top 1%)", 
    C_OUT, "#616161", fontsize=5.5)

arrow(11.2, 1.75, 11.5, 1.75)

# === Output ===
box(13.1, 1.3, 0.8, 0.9, "Score\n& Map", "#C8E6C9", "#2E7D32", fontsize=6, fontweight='bold')
arrow(12.9, 1.75, 13.1, 1.75)

# === Legend arrows ===
# Signal 1 label
ax.text(5.7, 3.85, "Signal 1: Residual Direction\n(local evolution deviation)", 
        ha='center', va='bottom', fontsize=5.5, color=C_BORDER_HRM, fontweight='bold',
        style='italic')
# Signal 2 label  
ax.text(8.35, 1.55, "Signal 2: Joint Trajectory\n(global trajectory deviation)", 
        ha='center', va='top', fontsize=5.5, color=C_BORDER_HRS, fontweight='bold',
        style='italic')

# Memory bank annotation
ax.text(5.7, 0.95, "Memory Banks\n(normal patches)", ha='center', va='top', 
        fontsize=5, color="#757575", style='italic')

plt.tight_layout(pad=0.3)
fig.savefig("paper_figures/framework.png", dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()
print("Saved paper_figures/framework.png")
