"""Generate a publication-grade explanatory figure showing Dilation + Padding
across three key tile sizes: 1x1, 31x31, and 63x63 pixels.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch
import numpy as np

# Styling constants
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.titlesize": 14,
    "figure.titleweight": "bold"
})

SAND = "#f5ebda"
TERRAIN_BORDER = "#b89b6a"
PADDING_BG = "#f1f5f9"
TARGET_RED = "#d93829"
RECEPTIVE_BLUE = "#1a5fb4"
INK = "#0f172a"
GRAY_TEXT = "#475569"

fig = plt.figure(figsize=(15, 11), dpi=300)

# Layout:
# Top panel: Dilation mechanism & table
# Middle 3 panels: Clean visual maps for 1x1, 31x31, 63x63
# Bottom 3 panels: Summary callout cards
gs = fig.add_gridspec(3, 3, height_ratios=[0.85, 1.35, 0.55], hspace=0.25, wspace=0.20,
                      left=0.05, right=0.95, top=0.93, bottom=0.04)

# ==============================================================================
# TOP PANEL: Spans across all 3 columns
# ==============================================================================
ax_top = fig.add_subplot(gs[0, :])
ax_top.set_xlim(0, 100)
ax_top.set_ylim(0, 32)
ax_top.axis("off")

# Title
ax_top.text(50, 30.5, "Network Mechanics: Dilated Convolutions and Boundary Zero-Padding", 
            ha="center", va="center", fontsize=13, fontweight="bold", color=INK)

# Left box: 1D filter explanation
ax_top.add_patch(FancyBboxPatch((0.5, 1), 47, 26.5, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#ffffff", ec="#cbd5e1", lw=1.2))
ax_top.text(24, 24.5, "1. Dilation Expands Filter Reach Without Downsampling", 
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)

def draw_1d_filter(ax, x0, y0, d, title):
    ax.text(x0, y0 + 1.8, title, fontsize=9.0, fontweight="bold", color=INK, ha="left")
    n_pts = 17
    cell_w = 2.3
    # Tape
    for i in range(n_pts):
        xi = x0 + i * cell_w
        is_center = (i == 8)
        c = "#fee2e2" if is_center else "#f8fafc"
        ec = TARGET_RED if is_center else "#cbd5e1"
        ax.add_patch(Rectangle((xi, y0 - 1.2), 1.9, 2.2, fc=c, ec=ec, lw=0.9))
    
    # Active taps: exactly at -d, 0, +d
    taps = [8 - d, 8, 8 + d]
    for tap in [8 - d, 8 + d]:
        if 0 <= tap < n_pts:
            xi = x0 + tap * cell_w
            ax.add_patch(Rectangle((xi, y0 - 1.2), 1.9, 2.2, fc="#dbeafe", ec=RECEPTIVE_BLUE, lw=1.3))
            ax.plot([xi + 0.95], [y0 - 0.1], marker="o", color=RECEPTIVE_BLUE, markersize=4.5)
            
    xc = x0 + 8 * cell_w
    ax.plot([xc + 0.95], [y0 - 0.1], marker="o", color=TARGET_RED, markersize=5.5)
    
    # Bracket
    x_left = x0 + (8 - d) * cell_w + 0.95
    x_right = x0 + (8 + d) * cell_w + 0.95
    ax.plot([x_left, x_right], [y0 - 1.8, y0 - 1.8], color=RECEPTIVE_BLUE, lw=1.1)
    ax.plot([x_left, x_left], [y0 - 1.3, y0 - 1.9], color=RECEPTIVE_BLUE, lw=1.1)
    ax.plot([x_right, x_right], [y0 - 1.3, y0 - 1.9], color=RECEPTIVE_BLUE, lw=1.1)
    ax.text((x_left + x_right)/2, y0 - 2.8, f"Filter span: {2*d+1} pixels (tap spacing: {d} px)", 
            fontsize=7.8, ha="center", color=RECEPTIVE_BLUE, fontweight="bold")

draw_1d_filter(ax_top, 2.5, 16.5, 1, "Layer 1 & 2 (d = 1): Standard 3×3, adjacent neighbours")
draw_1d_filter(ax_top, 2.5, 6.8, 2, "Layer 3 (d = 2): 1-pixel gap between filter taps")

# Right box: 6-layer table
ax_top.add_patch(FancyBboxPatch((49.5, 1), 50, 26.5, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#ffffff", ec="#cbd5e1", lw=1.2))
ax_top.text(74.5, 24.5, "2. Progressive Doubling Across Layers (RF Reaches 65 Pixels)", 
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)

table_data = [
    ("Layer", "Dilation", "Padding", "Field of View (Receptive Field)"),
    ("Layer 1", "d = 1", "p = 1", "3 pixels (0.47 m)"),
    ("Layer 2", "d = 1", "p = 1", "5 pixels (0.78 m)"),
    ("Layer 3", "d = 2", "p = 2", "9 pixels (1.40 m)"),
    ("Layer 4", "d = 4", "p = 4", "17 pixels (2.64 m)"),
    ("Layer 5", "d = 8", "p = 8", "33 pixels (5.12 m)"),
    ("Layer 6", "d = 16", "p = 16", "65 pixels (10.08 m)  ★"),
]

col_x = [51.5, 61.5, 71.5, 82.5]
for row_idx, row in enumerate(table_data):
    y_curr = 21.0 - row_idx * 2.5
    is_head = (row_idx == 0)
    is_last = (row_idx == len(table_data) - 1)
    
    if is_head:
        ax_top.add_patch(Rectangle((50.5, y_curr - 0.9), 48, 2.2, fc="#f8fafc", ec="none"))
        ax_top.plot([50.5, 98.5], [y_curr - 0.9, y_curr - 0.9], color="#cbd5e1", lw=0.9)
    elif is_last:
        ax_top.add_patch(Rectangle((50.5, y_curr - 0.9), 48, 2.2, fc="#eff6ff", ec="none"))
        
    for c_idx, val in enumerate(row):
        weight = "bold" if is_head or is_last else "normal"
        color = INK if not is_last else RECEPTIVE_BLUE
        ax_top.text(col_x[c_idx], y_curr, val, fontsize=8.2, fontweight=weight, color=color, va="center")

ax_top.text(74.5, 2.5, "Rule: Setting padding = dilation (p = d) keeps output size strictly H × W at every layer.",
            fontsize=8.0, ha="center", style="italic", color=GRAY_TEXT)


# ==============================================================================
# MIDDLE PANELS: Spatial Comparison Across 1x1, 31x31, and 63x63 Tiles
# ==============================================================================
MAX_GRID = 65
EXTENT = 32.5

def setup_tile_panel(ax, title, subtitle):
    ax.set_xlim(-EXTENT - 2, EXTENT + 2)
    ax.set_ylim(-EXTENT - 2, EXTENT + 2)
    ax.set_aspect("equal")
    ax.set_title(f"{title}\n{subtitle}", pad=6, fontsize=11, fontweight="bold", color=INK)
    ax.axis("off")

# ------------------------------------------------------------------------------
# PANEL A: 1x1 Tile
# ------------------------------------------------------------------------------
ax1 = fig.add_subplot(gs[1, 0])
setup_tile_panel(ax1, "A. 1 × 1 Tile (0.15 m)", "Single-Pixel Baseline Model")

# Padding background
pad_box1 = Rectangle((-EXTENT, -EXTENT), 2*EXTENT, 2*EXTENT,
                     fc="#f8fafc", ec="#cbd5e1", lw=1.2, linestyle="--")
ax1.add_patch(pad_box1)
pad_hatch = Rectangle((-EXTENT, -EXTENT), 2*EXTENT, 2*EXTENT,
                      fc="none", ec="#e2e8f0", lw=0.5, hatch="///")
ax1.add_patch(pad_hatch)

# Receptive field boundary (65 px)
rf_circle1 = Circle((0, 0), 32.0, fc="none", ec=RECEPTIVE_BLUE, lw=1.8, linestyle=":", zorder=4)
ax1.add_patch(rf_circle1)

# Sampling taps of layer 6 (d=16)
for tx in [-16, 0, 16]:
    for ty in [-16, 0, 16]:
        if tx == 0 and ty == 0: continue
        ax1.plot(tx, ty, marker="x", color="#64748b", markersize=6, markeredgewidth=1.8, zorder=6)

# Target pixel in center
pixel_1x1 = Rectangle((-1.0, -1.0), 2.0, 2.0, fc=TARGET_RED, ec=INK, lw=1.5, zorder=5)
ax1.add_patch(pixel_1x1)

# Annotations
ax1.annotate("Target pixel (1×1 px)\n[Real terrain input]", xy=(0, 1.2), xytext=(0, 12),
             ha="center", fontsize=8.5, fontweight="bold", color=TARGET_RED,
             arrowprops=dict(arrowstyle="->", color=TARGET_RED, lw=1.2))

ax1.annotate("Layer 6 taps (d=16)\nsample zeros (padding)", xy=(16, 16), xytext=(15, 23),
             ha="center", fontsize=8, color="#475569",
             arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0))

ax1.annotate("65-pixel field of view\n(receptive field)", xy=(22.6, -22.6), xytext=(12, -26),
             ha="center", fontsize=8, color=RECEPTIVE_BLUE,
             arrowprops=dict(arrowstyle="->", color=RECEPTIVE_BLUE, lw=1.0))


# ------------------------------------------------------------------------------
# PANEL B: 31x31 Tile
# ------------------------------------------------------------------------------
ax2 = fig.add_subplot(gs[1, 1])
setup_tile_panel(ax2, "B. 31 × 31 Tile (4.8 m)", "Intermediate Local Microhabitat")

# Padding background
pad_box2 = Rectangle((-EXTENT, -EXTENT), 2*EXTENT, 2*EXTENT,
                     fc="#f8fafc", ec="#cbd5e1", lw=1.2, linestyle="--")
ax2.add_patch(pad_box2)
pad_hatch2 = Rectangle((-EXTENT, -EXTENT), 2*EXTENT, 2*EXTENT,
                       fc="none", ec="#e2e8f0", lw=0.5, hatch="///")
ax2.add_patch(pad_hatch2)

# Real terrain: 31x31
terrain_31 = Rectangle((-15.5, -15.5), 31, 31, fc=SAND, ec=TERRAIN_BORDER, lw=2.0, zorder=3)
ax2.add_patch(terrain_31)

# Texture inside terrain
np.random.seed(42)
for _ in range(35):
    rx = np.random.uniform(-14, 14)
    ry = np.random.uniform(-14, 14)
    ax2.add_patch(Circle((rx, ry), radius=np.random.uniform(0.4, 1.0), fc="#e2d2b0", ec="none", zorder=3.5))

# Target pixel
ax2.plot(0, 0, marker="s", color=TARGET_RED, markersize=5, zorder=5)

# Layer 4 (17 px) and Layer 6 (65 px) circles
rf_l4 = Circle((0, 0), 8.5, fc="none", ec="#3b82f6", lw=1.3, linestyle="-", zorder=4)
ax2.add_patch(rf_l4)
rf_l6 = Circle((0, 0), 32.0, fc="none", ec=RECEPTIVE_BLUE, lw=1.8, linestyle=":", zorder=4)
ax2.add_patch(rf_l6)

# Annotations Panel B
ax2.annotate("Real terrain tile\n(31×31 px, 4.8 m)", xy=(0, -15.5), xytext=(0, -6),
             ha="center", fontsize=8.5, fontweight="bold", color="#785928",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fbf8f2", ec="none", alpha=0.9),
             arrowprops=dict(arrowstyle="->", color="#785928", lw=1.0))

ax2.annotate("Tile edge (15 px)\nZero-padding begins", xy=(15.5, 0), xytext=(20, 11),
             ha="left", fontsize=7.8, color="#785928", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#785928", lw=1.0))

ax2.annotate("Layer 4 (17 px RF)\nstays inside terrain", xy=(6.0, 6.0), xytext=(8, -1),
             ha="left", fontsize=7.5, color="#3b82f6",
             arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=0.9))

ax2.annotate("Layer 6 (65 px RF)\nextends into padding", xy=(32.0, 0), xytext=(15, -25),
             ha="center", fontsize=7.8, color=RECEPTIVE_BLUE,
             arrowprops=dict(arrowstyle="->", color=RECEPTIVE_BLUE, lw=1.0))


# ------------------------------------------------------------------------------
# PANEL C: 63x63 Tile
# ------------------------------------------------------------------------------
ax3 = fig.add_subplot(gs[1, 2])
setup_tile_panel(ax3, "C. 63 × 63 Tile (9.8 m)", "Full Landscape Scale (~10 m)")

# Padding background
pad_box3 = Rectangle((-EXTENT, -EXTENT), 2*EXTENT, 2*EXTENT,
                     fc="#f8fafc", ec="#cbd5e1", lw=1.2, linestyle="--")
ax3.add_patch(pad_box3)

# Real terrain: 63x63
terrain_63 = Rectangle((-31.5, -31.5), 63, 63, fc=SAND, ec=TERRAIN_BORDER, lw=2.2, zorder=3)
ax3.add_patch(terrain_63)

# Texture inside terrain
np.random.seed(123)
for _ in range(90):
    rx = np.random.uniform(-29, 29)
    ry = np.random.uniform(-29, 29)
    ax3.add_patch(Circle((rx, ry), radius=np.random.uniform(0.4, 1.3), fc="#e2d2b0", ec="none", zorder=3.5))

# Target pixel
ax3.plot(0, 0, marker="s", color=TARGET_RED, markersize=5, zorder=5)

# Receptive field of 65 px matches tile perfectly!
rf_l6_full = Circle((0, 0), 32.0, fc="none", ec=RECEPTIVE_BLUE, lw=2.0, linestyle=":", zorder=4)
ax3.add_patch(rf_l6_full)

# Annotations Panel C
ax3.annotate("65-px Receptive Field\nperfectly matches 63×63 Tile!", xy=(22.6, 22.6), xytext=(8, 8),
             ha="center", fontsize=8.2, fontweight="bold", color=RECEPTIVE_BLUE,
             bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec=RECEPTIVE_BLUE, lw=1.0),
             arrowprops=dict(arrowstyle="->", color=RECEPTIVE_BLUE, lw=1.2))

ax3.annotate("Real terrain spans\nentire 63×63 area (9.8 m)", xy=(0, -31.5), xytext=(0, -16),
             ha="center", fontsize=8.5, fontweight="bold", color="#785928",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fbf8f2", ec="none", alpha=0.9),
             arrowprops=dict(arrowstyle="->", color="#785928", lw=1.0))


# ==============================================================================
# BOTTOM ROW: Summary Cards (One per Column)
# ==============================================================================
def summary_card(ax, title, items, border_color="#cbd5e1"):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="#ffffff", ec=border_color, lw=1.2))
    ax.text(5.0, 8.5, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    
    y = 6.6
    for it in items:
        ax.text(0.6, y, f"• {it}", ha="left", va="center", fontsize=8.0, color=GRAY_TEXT,
                wrap=True)
        y -= 2.0

ax_c1 = fig.add_subplot(gs[2, 0])
summary_card(ax_c1, "1 × 1 Model Properties", [
    "No surrounding spatial context.",
    "Outer filter taps hit neutral zero-padding.",
    "Operates as a pure on-site baseline model."
], border_color="#cbd5e1")

ax_c2 = fig.add_subplot(gs[2, 1])
summary_card(ax_c2, "31 × 31 Model Properties", [
    "Captures local context up to 4.8 m.",
    "Layers 1–4 stay fully inside real terrain.",
    "Layer 6 hits padding, preventing external data."
], border_color=TERRAIN_BORDER)

ax_c3 = fig.add_subplot(gs[2, 2])
summary_card(ax_c3, "63 × 63 Model Properties", [
    "Captures full landscape context (~10 m).",
    "65-pixel RF fully spans the real terrain.",
    "Learns long-distance shade and topography."
], border_color=RECEPTIVE_BLUE)

import os, sys
_repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_png = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_repo, "figures", "figure_dilation_and_padding_explanation.png")
out_pdf = sys.argv[2] if len(sys.argv) > 2 else out_png.replace(".png", ".pdf")
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)

print("Regenerated cleanly.")
