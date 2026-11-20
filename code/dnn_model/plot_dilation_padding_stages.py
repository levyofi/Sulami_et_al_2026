"""Dilation and zero-padding across the six convolutional stages of FullResDilatedCNN, drawn as a diagram.

Every panel is one stage applied to one 21 x 21 tile. All panels sit in equal slots with the tile at the same size
and place, so only the border of zeros changes from stage to stage. Numbers come from model.py:
kernel 3x3, dilation d = 1, 1, 2, 4, 8, 16, and padding = d at every stage, so the output keeps the tile size.
Distances use the manuscript's 15 cm pixel (21 px = 3.15 m, 65 px = 9.75 m).

Red cell: the pixel being computed.  Blue cells: the positions its filter reads, d cells apart (dilation).
Grey border: the d-cell ring of zeros added around the tile before the stage runs (padding).
Hollow blue cells: filter positions that fall in that ring and read a zero.
Pale tint: what the pixel had already seen before this stage (0, 3, 5, 9, 17, 33 cells wide).
Dark tint: the area this stage adds, because each position read carries its own view of the same width;
the dashed outline on one position shows that view. After the stage: 3, 5, 9, 17, 33, 65 cells.
Green cells: a bush.  Grey cells: three rocks. For the centre pixel the near rock comes into view at stage 3,
the bush and the upper rock at stage 4, and the rock on the left edge at stage 5.
Top row: the target pixel at the tile centre.  Bottom row: a pixel on the tile edge.
Strip under the bottom row: legend.
Usage: python plot_dilation_padding_stages.py out.png [out.pdf]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.text import Text

plt.rcParams.update({"font.family": "DejaVu Sans"})
SAND, GRAVEL, INK, GREY, BLUEG, RED, BROWN = "#f3ecd2", "#8f8f8f", "#222222", "#777777", "#1f1f1f", "#d62728", "#1b6a96"
ZERO, BUSH, BUSH_INK, ROCK, ROCK_INK = "#e2e2e2", "#4f9a3c", "#2f6322", "#8c8c8c", "#4a4a4a"
FLOW, BOX_FC, BOX_EC = "#9a9a9a", "#ffffff", "#b5b5b5"
PIX_CM = 15                                   # pixel size used in the manuscript (15 cm)
RATES = [1, 1, 2, 4, 8, 16]
TILE = 21                                     # tile width in pixels
REACH = np.cumsum(RATES)                      # half-width of what a pixel has seen after each stage
PADMAX = max(RATES)                           # widest border of zeros
SLOT = TILE + 2 * PADMAX                      # every stage gets a slot this wide, tile in its middle
GAP = 3                                       # cells between slots
TX = np.array([k * (SLOT + GAP) + PADMAX for k in range(len(RATES))])   # left edge of the tile in each slot
Y = [0, SLOT + 6]                             # top edge of each row of slots (y grows downward)
PIXELS = [(TILE // 2, TILE // 2), (TILE // 2, TILE - 1)]             # (row, col) of the marked pixel
ROW_NAMES = ["target pixel\nat tile centre", "pixel on\nthe tile edge"]
# ground features, as (row, col) cells in the tile; none sits on a filter position of either marked pixel
# (checked at the end of the script)
BUSH_CELLS = [(3, 16), (3, 17), (4, 15), (4, 16), (4, 17), (5, 15), (5, 16)]
ROCKS = [[(13, 7), (14, 7), (14, 8)],                                # near the centre pixel
         [(3, 5), (3, 6), (4, 6), (4, 7)],                           # upper left
         [(15, 0), (16, 0), (16, 1), (17, 0), (17, 1)]]              # on the left edge, cut by the tile
LF = 8.5

def metres(n):                                # n pixels as metres, exact to the centimetre
    cm = n * PIX_CM
    return f"{cm // 100}.{cm % 100:02d} m"

x_lo, x_hi, y_lo, y_hi = TX[0] - 11.0, TX[-1] + TILE + PADMAX + 1.0, -17.0, Y[1] + SLOT + 17.5
CELL_IN = 14.0 / (x_hi - x_lo)                # inches per cell
fig = plt.figure(figsize=((x_hi - x_lo) * CELL_IN, (y_hi - y_lo) * CELL_IN))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_hi, y_lo); ax.axis("off")
REND = fig.canvas.get_renderer()

def blend(base, tint, a):
    return (1 - a) * np.array(to_rgb(base)) + a * np.array(to_rgb(tint))
PALE, DARK = to_rgb("#bfdcec"), to_rgb("#5da5cf")              # seen earlier, added now (blues, apart from the sand)

def span(c, h):                               # [c-h, c+h] clipped to the tile, as (start, length)
    a, b = max(0, c - h), min(TILE, c + h + 1)
    return a, b - a

def txt(x, y, s, size=LF, ha="center", va="center", color=INK, **kw):
    kw.setdefault("linespacing", 1.15)
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=10, **kw)

def text_w(s, size=LF):                       # width of a label in drawing units
    t = ax.text(0, 0, s, fontsize=size)
    bb = Text.get_window_extent(t, REND).transformed(ax.transData.inverted())
    t.remove()
    return abs(bb.x1 - bb.x0)

def note(text, xy_text, xy_tip, ha="center", va="top", color=INK, rad=0.0, relpos=(0.5, 0.5)):
    ax.annotate(text, xy=xy_tip, xytext=xy_text, ha=ha, va=va, fontsize=LF, color=color, linespacing=1.15, zorder=10,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=9, shrinkA=2, shrinkB=0,
                                relpos=relpos, connectionstyle=f"arc3,rad={rad}"))

def dim(x0, x1, y, label, dy=-1.9, color=INK):  # double-headed measuring arrow with a label
    ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=10,
                arrowprops=dict(arrowstyle="<|-|>", color=color, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))
    txt((x0 + x1) / 2, y + dy, label, size=LF - 0.5, color=color)

def P(k, r, tx_, ty_):                        # tile coordinates -> drawing coordinates
    return (TX[k] + tx_, Y[r] + PADMAX + ty_)

def feature(cells, tx, ty, fc, ec):           # a bush or a rock: filled cells with one outline around the group
    cells = set(cells)
    for br, bc in cells:
        ax.add_patch(Rectangle((tx + bc, ty + br), 1, 1, fc=fc, ec="none", zorder=2.3))
    segs = []
    for br, bc in cells:
        x, y = tx + bc, ty + br
        if (br - 1, bc) not in cells: segs.append([(x, y), (x + 1, y)])
        if (br + 1, bc) not in cells: segs.append([(x, y + 1), (x + 1, y + 1)])
        if (br, bc - 1) not in cells: segs.append([(x, y), (x, y + 1)])
        if (br, bc + 1) not in cells: segs.append([(x + 1, y), (x + 1, y + 1)])
    ax.add_collection(LineCollection(segs, colors=ec, linewidths=0.7, capstyle="projecting", zorder=2.6))

def box(x0, y0, w, h):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=BOX_FC, ec=BOX_EC, lw=0.8, zorder=0.5))

# ---------------------------------------------------------------- the twelve panels
for r, (py, px) in enumerate(PIXELS):
    for k, d in enumerate(RATES):
        tx, ty = TX[k], Y[r] + PADMAX                             # tile origin, the same in every slot
        x0, y0, w = tx - d, ty - d, TILE + 2 * d                  # the tile with its border of zeros
        ax.add_patch(Rectangle((x0, y0), w, w, fc=ZERO, ec=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1))   # ring of zeros
        ax.add_patch(Rectangle((tx, ty), TILE, TILE, fc=SAND, ec="none", zorder=2))
        R, Rp = REACH[k], (REACH[k - 1] if k else 0)
        (a, la), (b, lb) = span(px, R), span(py, R)
        ax.add_patch(Rectangle((tx + a, ty + b), la, lb, fc=DARK, ec="none", zorder=2.1))             # added now
        if k:
            (a, la), (b, lb) = span(px, Rp), span(py, Rp)
            ax.add_patch(Rectangle((tx + a, ty + b), la, lb, fc=PALE, ec="none", zorder=2.2))         # seen before
        g = np.arange(TILE + 1)
        segs = [[(tx, ty + i), (tx + TILE, ty + i)] for i in g] + [[(tx + i, ty), (tx + i, ty + TILE)] for i in g]
        ax.add_collection(LineCollection(segs, colors=GRAVEL, linewidths=0.2, alpha=0.6, zorder=2.5))
        feature(BUSH_CELLS, tx, ty, BUSH, BUSH_INK)
        for rock in ROCKS:
            feature(rock, tx, ty, ROCK, ROCK_INK)
        ax.add_patch(Rectangle((tx, ty), TILE, TILE, fc="none", ec=GRAVEL, lw=1.0, zorder=3))
        for dy in (-d, 0, d):                                     # the nine positions, d apart
            for dx in (-d, 0, d):
                cx, cy = tx + px + dx, ty + py + dy
                if dy == 0 and dx == 0:
                    ax.add_patch(Rectangle((cx, cy), 1, 1, fc=RED, ec="none", zorder=7))
                elif 0 <= py + dy < TILE and 0 <= px + dx < TILE:
                    ax.add_patch(Rectangle((cx, cy), 1, 1, fc=BLUEG, ec="none", zorder=5))
                else:
                    ax.add_patch(Rectangle((cx + 0.1, cy + 0.1), 0.8, 0.8, fc="white", ec=BLUEG, lw=0.8, zorder=5))
        # what one position already sees (a position in the ring sees nothing), clipped to the tile, since beyond
        # it the earlier stages only saw zeros. The upper-right position is preferred: for the centre pixel it is
        # the one that brings in the bush at stage 4.
        if k:
            order = [(-d, d), (-d, -d), (-d, 0), (0, -d), (0, d), (d, -d), (d, 0), (d, d)]
            cands = [(dy, dx) for dy, dx in order if 0 <= py + dy < TILE and 0 <= px + dx < TILE] or [(0, 0)]
            dy, dx = cands[0]
            (a, la), (b, lb) = span(px + dx, Rp), span(py + dy, Rp)
            ax.add_patch(Rectangle((tx + a, ty + b), la, lb, fc="none", ec=BLUEG, lw=1.1, ls=(0, (2.5, 1.5)), zorder=6))
        if r == 0:
            xc = x0 + w / 2
            txt(xc, -12.6, f"stage {k + 1}", size=12.5, fontweight="bold")
            txt(xc, -7.6, f"{d} apart", size=10.5, color="#555555")
            txt(xc, -3.2, f"sees {2 * R + 1} px ({metres(2 * R + 1)})", size=9.5, color=BROWN)
        if k < len(RATES) - 1:                                    # each stage's map feeds the next stage
            ax.annotate("", xy=(TX[k + 1] - RATES[k + 1] - 0.8, ty + 3.5), xytext=(x0 + w + 0.8, ty + 3.5), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=FLOW, lw=1.8, mutation_scale=10, shrinkA=0, shrinkB=0))
    for k in range(len(RATES) - 1):                               # what each stage hands on: the padding is gone
        xm = (TX[k] + TILE + RATES[k] + TX[k + 1] - RATES[k + 1]) / 2
        if k == 0 and r == 0:
            txt(xm, Y[r] + PADMAX + 2.3, "padding dropped,\n21 × 21 map passed on", size=LF - 1, va="bottom")
        else:
            txt(xm, Y[r] + PADMAX + 2.3, "21 × 21", size=LF - 1, va="bottom")
    txt(TX[0] - 7.0, Y[r] + PADMAX + TILE / 2, ROW_NAMES[r], size=10.5, rotation=90, linespacing=1.2)

c = TILE // 2 + 0.5                                               # centre of the centre cell, in tile coordinates

# ---------------------------------------------------------------- notes, top row (target pixel at the centre)
txt(*P(0, 0, 16.3, 7.4), "bush", size=LF - 0.5, color=BUSH_INK)
txt(*P(0, 0, 6.3, 6.4), "rock", size=LF - 0.5, color=ROCK_INK)
note("temporary zeros\naround the tile", P(0, 0, 2.0, -4.5), P(0, 0, 3.0, -0.5), va="bottom", relpos=(0.55, 0.0))
note("not seen yet", P(0, 0, 26.0, -8.0), P(0, 0, 13.0, 1.3), va="bottom", relpos=(0.1, 0.0))
note("the filter reads\na pixel and its\n8 neighbours", P(0, 0, 4.0, 26.0), P(0, 0, c, c + 1.7), relpos=(0.75, 1.0))
for i, al in enumerate([0.30, 0.55, 0.95]):                       # the same filter one pixel further along, three times
    gx, gy = P(0, 0, 12 + i, 15)
    ax.add_patch(Rectangle((gx, gy), 3, 3, fc="none", ec=BLUEG, lw=0.9, alpha=al, zorder=5))
    ax.add_patch(Rectangle((gx + 1, gy + 1), 1, 1, fc=RED, ec="none", alpha=al * 0.9, zorder=5))
ax.annotate("", xy=P(0, 0, 20.4, 16.5), xytext=P(0, 0, 17.4, 16.5), zorder=6,
            arrowprops=dict(arrowstyle="-|>", color=BLUEG, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
note("this is repeated\nat every pixel to\nmake a new map", P(0, 0, 18.5, 26.0), P(0, 0, 17.6, 18.2), ha="left", relpos=(0.1, 1.0))
note("added at\nthis stage", P(1, 0, 16.0, 26.0), P(1, 0, 12.6, 11.6))
side = 2 * REACH[1] + 1
note("seen in\nearlier stages", P(2, 0, 0.0, 27.0), P(2, 0, 11.5, 12.9), relpos=(0.8, 1.0))
note(f"each position already\nsees {side} × {side} pixels", P(2, 0, 12.0, 27.0), P(2, 0, 14.4, 11.15), ha="left", relpos=(0.1, 1.0))
note("the bush comes\ninto view", P(3, 0, 17.5, 29.5), P(3, 0, 17.5, 5.25))
dim(P(4, 0, c - 7.2, 0)[0], P(4, 0, c - 0.8, 0)[0], P(4, 0, 0, c)[1], "8")
dim(P(4, 0, -7.8, 0)[0], P(4, 0, -0.2, 0)[0], P(4, 0, 0, c)[1], "8")
note("border of zeros,\nalso 8 wide", P(4, 0, c, 32.5), P(4, 0, c, 25.5))
dim(P(5, 0, -4.7, 0)[0], P(5, 0, c - 0.8, 0)[0], P(5, 0, 0, c)[1], "16")
note("all 8 outer positions\nfall on zeros here", P(5, 0, c, -8.8), P(5, 0, c, -6.7), va="bottom")

# ---------------------------------------------------------------- notes, bottom row (pixel on the edge)
note("at the edge, 3 positions\nfall on zeros", P(0, 1, 13.0, 26.0), P(0, 1, TILE + 0.5, c + 1.6), relpos=(0.6, 1.0))
dim(P(1, 1, 0, 0)[0], P(1, 1, TILE, 0)[0], P(1, 1, 0, 24.5)[1], f"{TILE} pixels ({metres(TILE)})", dy=2.6)
note("the view stops\nat the tile edge", P(3, 1, 12.0, 30.0), P(3, 1, TILE, 17.5), rad=0.15)

# ---------------------------------------------------------------- legend, under the bottom row
LEGEND = [[("centre", "pixel being computed"), ("tap", "position the filter reads")],
          [("hollow", "position that falls on zeros"), ("zeros", "zeros around the tile (temporary padding)")],
          [("dashed", "what one position already sees"), ("sand", "not seen yet")],
          [("pale", "seen in earlier stages"), ("dark", "added at this stage")],
          [("bush", "bush"), ("rock", "rock")]]
SW, ROWP, PADX, PADY, COLGAP, TGAP = 3.0, 5.0, 4.0, 2.6, 13.0, 2.0

def swatch(kind, x, y):                       # legend sample, drawn like the thing it stands for
    y0 = y - SW / 2
    if kind == "hollow":
        ax.add_patch(Rectangle((x + 0.2, y0 + 0.2), SW - 0.4, SW - 0.4, fc="white", ec=BLUEG, lw=1.0, zorder=3))
    elif kind == "zeros":
        ax.add_patch(Rectangle((x, y0), SW, SW, fc=ZERO, ec=GREY, lw=0.6, ls=(0, (2, 2)), zorder=3))
    elif kind == "dashed":
        ax.add_patch(Rectangle((x, y0), SW, SW, fc="none", ec=BLUEG, lw=1.1, ls=(0, (2.5, 1.5)), zorder=3))
    else:
        fc, ec = {"centre": (RED, "none"), "tap": (BLUEG, "none"), "sand": (SAND, GRAVEL), "pale": (PALE, GRAVEL),
                  "dark": (DARK, GRAVEL), "bush": (BUSH, BUSH_INK), "rock": (ROCK, ROCK_INK)}[kind]
        ax.add_patch(Rectangle((x, y0), SW, SW, fc=fc, ec=ec, lw=0.7, zorder=3))

col_w = [SW + TGAP + max(text_w(lab) for _, lab in col) for col in LEGEND]
n_rows = max(len(col) for col in LEGEND)
LG = (-0.5, 0, 2 * PADX + sum(col_w) + COLGAP * (len(LEGEND) - 1), 2 * PADY + SW + ROWP * (n_rows - 1))
LG = ((x_lo + x_hi - LG[2]) / 2, Y[1] + SLOT + 3.0, LG[2], LG[3])  # centred strip under the bottom row
box(*LG)
BOX_TEXTS = []
x = LG[0] + PADX
for col, wc in zip(LEGEND, col_w):
    for i, (kind, lab) in enumerate(col):
        y = LG[1] + PADY + SW / 2 + i * ROWP
        swatch(kind, x, y)
        BOX_TEXTS.append((txt(x + SW + TGAP, y, lab, ha="left"), LG))
    x += wc + COLGAP
print("legend box (x, y, w, h):", [round(float(v), 1) for v in LG])

# ---------------------------------------------------------------- check the labels
# no two labels overlap, none leaves the page, box labels stay in their box, other labels stay out of the boxes
fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
def bb(t):
    b = Text.get_window_extent(t, rend).transformed(inv)
    return min(b.x0, b.x1), max(b.x0, b.x1), min(b.y0, b.y1), max(b.y0, b.y1)
boxes = [(t, t.get_text().replace("\n", " "), bb(t)) for t in ax.texts if t.get_text()]
in_box = {id(t) for t, _ in BOX_TEXTS}
bad = 0
for i, (t, ta, (ax0, ax1, ay0, ay1)) in enumerate(boxes):
    if ax0 < x_lo or ax1 > x_hi or ay0 < y_lo or ay1 > y_hi:
        print("off the page:", repr(ta)); bad += 1
    for _, tb, (bx0, bx1, by0, by1) in boxes[i + 1:]:
        if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
            print("overlap:", repr(ta), "|", repr(tb)); bad += 1
    if id(t) not in in_box:
        for name, (qx, qy, qw, qh) in (("legend", LG),):
            if ax0 < qx + qw and qx < ax1 and ay0 < qy + qh and qy < ay1:
                print(f"runs into the {name}:", repr(ta)); bad += 1
for t, (qx, qy, qw, qh) in BOX_TEXTS:
    x0_, x1_, y0_, y1_ = bb(t)
    if x0_ < qx + 1.0 or x1_ > qx + qw - 1.0 or y0_ < qy + 0.6 or y1_ > qy + qh - 0.6:
        print("leaves its box:", repr(t.get_text()), round(x1_, 1)); bad += 1
print("label check:", "clean" if not bad else f"{bad} problems")

# ---------------------------------------------------------------- check the ground features
taps = {(py + dy, px + dx) for py, px in PIXELS for d in RATES for dy in (-d, 0, d) for dx in (-d, 0, d)}
for name, cells in [("bush", BUSH_CELLS)] + [(f"rock {i + 1}", rock) for i, rock in enumerate(ROCKS)]:
    first = [1 + int(np.argmax(REACH >= max(max(abs(br - py), abs(bc - px)) for br, bc in cells))) for py, px in PIXELS]
    print(f"{name}: fully in view from stage {first[0]} (centre pixel), stage {first[1]} (edge pixel);",
          "on a filter position" if taps & set(cells) else "clear of filter positions")

out = sys.argv[1] if len(sys.argv) > 1 else "figure_dilation_padding_stages.png"
fig.savefig(out, dpi=300, facecolor="white")
if len(sys.argv) > 2:
    fig.savefig(sys.argv[2], facecolor="white")
print("saved", out, "size in", fig.get_size_inches())
