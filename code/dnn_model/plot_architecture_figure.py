"""Figure 3: architecture of the capacity-controlled network (FullResDilatedCNN), drawn as a diagram.
Few words, no equations. Desert palette shared with the lateral-exchange schematic.
Numbers shown come from model.py: 5 input layers, 8 weather readings, six same-size layers of 32 maps with
dilation 1,1,2,4,8,16 (receptive field 3,5,9,17,33,65 px), read-outs of 32+32+32 numbers plus 5 raw values = 101,
a final network of 64 hidden units and one output.
Usage: python plot_architecture_figure.py out.png [out.pdf]"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
plt.rcParams.update({"font.family": "DejaVu Sans"})
SAND, GRAVEL, SKY, SHADOWC, BUSH = "#e6d3a3", "#b89b6a", "#9ec9e2", "#7f93ad", "#73864f"
SUN, RED, WARM, INK, GREY, BLUEG, ORNG = "#f6c445", "#c0392b", "#e8702a", "#2f3f55", "#777777", "#7f93ad", "#b4541a"
LAYERS = [("height", GRAVEL), ("shade", SHADOWC), ("sunlight", SUN), ("sky view", SKY), ("vegetation", BUSH)]
W, H = 125, 52
FIGSCALE = 0.82     # canvas size in inches per 10 drawing units; smaller = larger text relative to the drawing
fig = plt.figure(figsize=(W / 10 * FIGSCALE, H / 10 * FIGSCALE)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
LF, HF = 10.5, 12

def txt(x, y, s, size=LF, ha="center", va="center", color=INK, **kw): ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=9, **kw)
def arrow(p0, p1, color=GREY, lw=1.6, ms=13, z=4): ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))
def sheet(x, y, w, h, fc, ec="#444", lw=0.9, alpha=1.0, z=3, dot=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))
    if dot: ax.add_patch(Rectangle((x + w / 2 - dot / 2, y + h / 2 - dot / 2), dot, dot, fc=RED, ec="none", zorder=z + 0.5))
CONTAINERS = []     # (x0, y0, x1, y1) of every panel and box, used to check that text stays inside
def panel(x0, x1, title):
    CONTAINERS.append((x0, 1.0, x1, H - 2.2))
    ax.add_patch(FancyBboxPatch((x0, 1.0), x1 - x0, H - 3.2, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#d8c79a", lw=1.0, zorder=0))
    txt((x0 + x1) / 2, H - 4.2, title, size=HF, fontweight="bold")

# ---------------------------------------------------------------- 1. inputs
panel(1.5, 33, "Inputs")
sx, sy, ss, so = 4.0, 24.0, 7.6, 2.1
for i in range(4, -1, -1):                       # back sheet first, front sheet (height) last
    sheet(sx + so * i, sy + so * i, ss, ss, LAYERS[i][1], alpha=0.93)
for i, (name, col) in enumerate(LAYERS):         # legend list to the right of the stack
    yy = 41.0 - 3.0 * i
    ax.add_patch(Rectangle((20.6, yy - 0.8), 1.6, 1.6, fc=col, ec="#444", lw=0.7, zorder=4)); txt(22.8, yy, name, ha="left", size=LF - 1.3)
txt(sx + 0.2, sy - 2.0, "five map layers,", ha="left", size=LF - 1); txt(sx + 0.2, sy - 3.9, "1 to 81 pixels wide,", ha="left", size=LF - 1); txt(sx + 0.2, sy - 5.8, "around the target pixel", ha="left", size=LF - 1)
CONTAINERS.append((4.5, 3.2, 31.0, 12.2)); ax.add_patch(FancyBboxPatch((4.5, 3.2), 26.5, 9.0, boxstyle="round,pad=0,rounding_size=1.0", fc="#eaf2f8", ec=BLUEG, lw=1.2, zorder=2))
ax.add_patch(Circle((8.6, 7.7), 1.5, fc=SUN, ec="#b8860b", lw=0.8, zorder=4))
for a in np.linspace(0, 2 * np.pi, 9)[:-1]: ax.plot([8.6 + 2.1 * np.cos(a), 8.6 + 3.0 * np.cos(a)], [7.7 + 2.1 * np.sin(a), 7.7 + 3.0 * np.sin(a)], color="#b8860b", lw=1.0, zorder=4)
arrow((11.6, 9.2), (15.6, 9.2), lw=1.4, ms=9); arrow((11.6, 7.2), (15.6, 7.2), lw=1.4, ms=9)
ax.add_patch(FancyBboxPatch((17.2, 4.9), 1.0, 5.6, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=GREY, lw=0.9, zorder=4)); ax.add_patch(Rectangle((17.35, 5.05), 0.7, 2.5, fc=RED, ec="none", zorder=5))
txt(24.6, 8.9, "weather", size=LF, fontweight="bold"); txt(24.6, 6.1, "8 readings", size=LF - 1)

# ---------------------------------------------------------------- 2. six layers
panel(35, 84.6, "Six layers, same size")
n, step, aw, off = 6, 6.6, 4.2, 0.4
xs = [36.8 + i * step for i in range(n)]
for k, x in enumerate(xs):
    for j in range(3, -1, -1): sheet(x + off * j, 28.9 + off * j, aw, aw, "#cfdcea" if j else "#b7cbe0", ec="#4a5a70", lw=0.8, z=3 + (3 - j) * 0.1)
    if k < n - 1: arrow((x + aw + off * 3 + 0.15, 31.1), (xs[k + 1] - 0.1, 31.1), lw=1.1, ms=7)
    txt(x + aw / 2 + off, 26.9, str(k + 1), size=LF - 1, color="#4a5a70")
txt(57, 38.2, "32 maps per layer, full size, no pooling", size=LF - 1)
reach = np.array([3, 5, 9, 17, 33, 65]) / 81.0
for k, x in enumerate(xs):
    sheet(x, 17.5, aw, aw, "#f3ead2", ec="#8a7a55", lw=0.8)
    r = 0.26 + ((reach[k] - reach[0]) / (reach[-1] - reach[0])) ** 0.70 * (reach[-1] * aw - 0.26); cx, cy = x + aw / 2, 17.5 + aw / 2
    ax.add_patch(Rectangle((cx - r / 2, cy - r / 2), r, r, fc=WARM, ec="none", alpha=0.8, zorder=4))
txt(35.9, 15.3, "neighbours", ha="left", size=LF - 1, color="#555"); txt(xs[5] + aw / 2, 15.3, "~10 m", size=LF - 1, color="#555", fontweight="bold")
arrow((46.4, 15.3), (xs[5] - 2.2, 15.3), lw=1.0, ms=8, color="#999")
txt(57, 12.9, "how far each layer sees", size=LF - 1)
bx0, bx1, by0, by1 = 77.1, 84.0, 25.4, 36.8; bxc = 0.5 * (bx0 + bx1); dy = 31.1; dx = bx1
arrow((xs[-1] + aw + off * 3 + 0.4, dy), (bx0 - 0.1, dy), lw=1.4, ms=9)
CONTAINERS.append((bx0, by0, bx1, by1)); ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.9", fc="#eaf2f8", ec=BLUEG, lw=1.3, zorder=4))
for ox, ang in [(-1.4, 0.7), (0.0, -0.6), (1.4, 0.2)]:
    ax.plot([bxc + ox, bxc + ox], [by1 - 5.2, by1 - 1.4], color="#8aa0b8", lw=1.0, zorder=5); ax.add_patch(Circle((bxc + ox, by1 - 3.3 + ang), 0.5, fc=WARM, ec="none", zorder=6))
txt(bxc, by0 + 4.5, "weather", size=LF - 2, color="#4a5a70"); txt(bxc, by0 + 2.9, "adjusts", size=LF - 2, color="#4a5a70"); txt(bxc, by0 + 1.3, "maps", size=LF - 2, color="#4a5a70")
ax.plot([31.0, bxc], [7.7, 7.7], color=BLUEG, lw=1.8, zorder=2); arrow((bxc, 7.7), (bxc, by0 - 0.1), color=BLUEG, lw=1.8, z=2)

# ---------------------------------------------------------------- 3. read-out
panel(85.5, 105.5, "Read-out")
ys = [38.8, 31.4, 24.0, 16.6]; names = ["raw centre values", "centre pixel", "tile average", "tile maximum"]; counts = [5, 32, 32, 32]
cw, X0 = 0.27, 87.6
for yv, nm, c in zip(ys, names, counts):
    col = ORNG if c == 5 else "#4a5a70"
    txt(X0, yv + 2.7, nm, ha="left", size=LF - 1, color=col); txt(X0 + c * cw + 0.9, yv, str(c), ha="left", size=LF - 1, color=col)
    for i in range(c): ax.add_patch(Rectangle((X0 + i * cw, yv - 0.9), cw * 0.82, 1.8, fc=col, ec="none", zorder=4, alpha=0.9))
for yv in ys[1:]: arrow((dx + 0.1, dy), (X0 - 0.6, yv), lw=1.2, ms=9, color="#8aa0b8", z=3)
# shortcut from the input tile to the raw values, bypassing the layers
tx = sx + so * 4 + ss / 2; ty = sy + so * 4 + ss
ax.plot([tx, tx], [ty, 45.0], color=ORNG, lw=1.8, zorder=2); ax.plot([tx, 84.2], [45.0, 45.0], color=ORNG, lw=1.8, zorder=2); ax.plot([84.2, 84.2], [45.0, ys[0]], color=ORNG, lw=1.8, zorder=2)
arrow((84.2, ys[0]), (X0 - 0.6, ys[0]), color=ORNG, lw=1.8, z=2)
txt(57, 43.2, "shortcut: raw values, untouched", size=LF - 1, color=ORNG)
# bracket gathering the four groups
bx = 100.8; ax.plot([bx - 0.8, bx, bx, bx - 0.8], [ys[0] + 0.8, ys[0] + 0.8, ys[3] - 0.8, ys[3] - 0.8], color=GREY, lw=1.3, zorder=3)
arrow((bx, 27.7), (110.0, 27.7), lw=1.6, z=3); txt(95.0, 12.4, "101 numbers in all", size=LF - 1)

# ---------------------------------------------------------------- 4. prediction
panel(106.5, 123.5, "Prediction")
cxs = [111.2, 115.5, 119.8]; counts = [9, 7, 1]
ypos = [np.linspace(35, 20, c) if c > 1 else np.array([27.7]) for c in counts]
for a in range(2):
    for ya in ypos[a]:
        for yb in ypos[a + 1]: ax.plot([cxs[a], cxs[a + 1]], [ya, yb], color="#b8b8b8", lw=0.35, zorder=2)
for a in range(3):
    for ya in ypos[a]: ax.add_patch(Circle((cxs[a], ya), 0.55 if a < 2 else 0.9, fc="#4a5a70" if a < 2 else WARM, ec="none", zorder=4))
txt(112.4, 17.2, "final network", size=LF - 1)
arrow((119.8, 26.3), (119.8, 13.2), lw=1.6)
sheet(117.3, 7.2, 5.0, 5.0, WARM, ec="#8a3a08", lw=1.0, alpha=0.9)
txt(115.0, 4.2, "ground temperature\nat the centre pixel", size=LF - 1.5, linespacing=1.15)

fig.canvas.draw(); rend = fig.canvas.get_renderer(); bad = 0
for t in ax.texts:
    bb = t.get_window_extent(rend).transformed(ax.transData.inverted()); cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
    cont = [c for c in CONTAINERS if c[0] <= cx <= c[2] and c[1] <= cy <= c[3]]
    if not cont: print("outside every container:", repr(t.get_text()), round(cx, 1), round(cy, 1)); bad += 1; continue
    c = min(cont, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
    if bb.x0 < c[0] + 0.3 or bb.x1 > c[2] - 0.3 or bb.y0 < c[1] + 0.2 or bb.y1 > c[3] - 0.2:
        print("overflow:", repr(t.get_text()), "text x %.1f-%.1f y %.1f-%.1f" % (bb.x0, bb.x1, bb.y0, bb.y1), "container", c); bad += 1
print("text overflow check:", "all inside" if not bad else f"{bad} problems")
out = sys.argv[1] if len(sys.argv) > 1 else "Figure_3_architecture.png"
fig.savefig(out, dpi=300, facecolor="white")
if len(sys.argv) > 2: fig.savefig(sys.argv[2], facecolor="white")
