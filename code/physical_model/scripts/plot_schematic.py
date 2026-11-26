"""Schematic of the ground-temperature model without and with lateral heat exchange,
drawn as a desert cross-section through a shrub shadow (a, b), plus one diagram per term of the lateral process (c, d):
two strips of the same landscape, "without" above "with", that differ only over the shade.
Encoding shared by all panels: grey swirls = turbulent mixing (size = strength); red arrows = sensible heat
between ground and air (down = into the ground, up = out of it, thicker = more); grey band = air the ground
exchanges heat with (the weather-station air), orange/blue = that air still warm/cool from the ground it just
crossed; ground tints = the outcome. Quantitative graphs of the same two terms: plot_lateral_detail_graphs.py."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, Ellipse, Circle
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_ARG_OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_REPO_ROOT, "figures", "schematic_lateral_vs_no_lateral")
OUT_EXT = os.path.splitext(_ARG_OUT)[1].lower() if _ARG_OUT.lower().endswith((".png", ".pdf")) else ""
OUT = os.path.splitext(_ARG_OUT)[0] if OUT_EXT else _ARG_OUT
os.makedirs(os.path.dirname(OUT), exist_ok=True)
SAND, GRAVEL, SKY, SHADOW, AIR = "#e6d3a3", "#b89b6a", "#eaf2f8", "#7f93ad", "#d9dee3"
RED, BLUE, WARM, COOL = "#c0392b", "#2c7fb8", "#e8702a", "#7fb3d5"
hot = LinearSegmentedColormap.from_list("hot2", ["#9ec9e2", "#fbe5a5", "#e8702a"])   # cool -> neutral -> warm air
L_MEM = 0.7                                       # e-folding length of the air-layer memory (m): 1/(1/Lg + 1/Le)
rng = np.random.default_rng(3)
x0, x1 = 0.0, 6.0; xs, xe = 2.25, 4.35          # shadow extent (m); bush at x = 2.0
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), gridspec_kw=dict(height_ratios=[1.4, 1.6], hspace=0.2, wspace=0.1))

def fade(ax, xa, xb, y, h, color, a0, z):
    """Tint fading downwind from the edge xa (toward xb) with the memory length (e-folding L_MEM); xb < xa fades leftward."""
    ex = np.linspace(xa, xb, 60)
    for i in range(len(ex) - 1):
        ax.add_patch(Rectangle((min(ex[i], ex[i + 1]), y), abs(ex[i + 1] - ex[i]), h, color=color, alpha=a0 * np.exp(-abs(ex[i] - xa) / L_MEM), lw=0, zorder=z))

def air_profile(xx):
    """Air-layer temperature (0 = cool shade value, 1 = hot sand value) with the wind blowing from right to left:
    warm over the upwind sand (x > xe), cooling inside the shade, still cool just past the downwind edge (x < xs)."""
    a_end = np.exp(-(xe - xs) / L_MEM)
    return np.where(xx > xe, 1.0, np.where(xx > xs, np.exp(-(xe - xx) / L_MEM), a_end + (1 - a_end) * (1 - np.exp(-(xs - xx) / L_MEM))))

# ---------------------------------------------------------------------------------------------
# (a), (b): desert cross-sections
# ---------------------------------------------------------------------------------------------
def scene(ax, title, lateral):
    yl0, yl1 = -0.3, 1.4                              # thin soil layer below y = 0, sky above
    ax.set_xlim(x0, x1); ax.set_ylim(yl0, yl1); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=4)
    ax.add_patch(Rectangle((x0, 0), x1 - x0, yl1, color=SKY, zorder=0, lw=0))
    ax.add_patch(Rectangle((x0, yl0), x1 - x0, -yl0, color=SAND, zorder=1, lw=0))
    gx = rng.uniform(x0, x1, 120); gy = rng.uniform(yl0 + 0.03, -0.03, 120)
    ax.scatter(gx, gy, s=rng.uniform(2, 8, 120), color=GRAVEL, alpha=0.7, lw=0, zorder=2)
    fig.canvas.draw(); bb = ax.get_position(); fw, fh = fig.get_size_inches()
    asp = ((x1 - x0) / (bb.width * fw)) / ((yl1 - yl0) / (bb.height * fh))   # x units per y unit for a round shape
    sun = ax.inset_axes([0.006, 0.698, 0.105, 0.18]); sun.set_aspect("equal"); sun.axis("off"); sun.set_xlim(-1.3, 1.3); sun.set_ylim(-1.3, 1.3)
    sun.add_patch(Circle((0, 0), 0.62, color="#f6c445", zorder=2, lw=0))
    sun.add_patch(Circle((0, 0), 0.78, color="#f6c445", alpha=0.25, zorder=1, lw=0))
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        sun.plot([0.85 * np.cos(a), 1.2 * np.cos(a)], [0.85 * np.sin(a), 1.2 * np.sin(a)], color="#f0b429", lw=1.6, solid_capstyle="round", zorder=2)
    ax.add_patch(Rectangle((xs, yl0), xe - xs, -yl0, color=SHADOW, alpha=0.45, lw=0, zorder=3))
    # the sun sits at (0.35, 1.04): the ray grazing the bush top (2.05, 0.6) reaches the ground at the far shadow edge xe
    ax.add_patch(Polygon([[2.05, 0.6], [xe, 0.0], [xs, 0.0]], closed=True, color=SHADOW, alpha=0.18, lw=0, zorder=3))
    for dx, dy, w, h, c in [(-0.45, 0.09, 0.55, 0.17, "#8a9a6a"), (0.42, 0.09, 0.5, 0.16, "#7f905f"), (-0.12, 0.13, 0.72, 0.24, "#73864f"),
                            (0.18, 0.25, 0.6, 0.2, "#7f905f"), (-0.32, 0.24, 0.45, 0.17, "#95a37a"), (0.0, 0.36, 0.42, 0.15, "#8a9a6a")]:
        ax.add_patch(Ellipse((2.0 + dx, 1.4 * dy), w, 1.4 * h, color=c, alpha=0.95, zorder=4, lw=0))   # bush top at y = 0.6
    ax.add_patch(FancyArrowPatch((5.6, 1.08), (4.7, 1.08), arrowstyle="-|>", mutation_scale=13, color="#555", lw=1.5, zorder=5))
    ax.text(5.15, 1.15, "wind", ha="center", fontsize=8.5, color="#555")
    ax.text(0.75, -0.21, "hot sand", ha="center", va="center", fontsize=8, color="#6b4a1e", zorder=6)
    ax.text(3.3, -0.21, "shade warmed" if lateral else "cool shade", ha="center", va="center", fontsize=8,
            color="#8a3a08" if lateral else "#2f3f55", fontweight="bold" if lateral else "normal", zorder=6)
    ax.text(5.2, -0.21, "hot sand", ha="center", va="center", fontsize=8, color="#6b4a1e", zorder=6)
    def H(xc, strength, up):
        L = 0.03 + 0.55 * (0.5 + 0.5 * strength)
        y0, y1 = (0.03, L) if up else (L, 0.03)
        ax.add_patch(FancyArrowPatch((xc, y0), (xc, y1), arrowstyle="-|>", mutation_scale=9 + 6 * strength, color=RED, lw=0.9 + 1.8 * strength, zorder=6))
    def eddies(xa, xb, y=0.76, r=0.1):
        for xc in np.arange(xa, xb, 0.45):
            t = np.linspace(0.3, 2 * np.pi - 0.2, 40)
            px, py = xc + r * asp * np.cos(t), y + r * np.sin(t)
            ax.plot(px, py, color="#666", lw=0.9, zorder=5)
            ax.add_patch(FancyArrowPatch((px[-2], py[-2]), (px[-1], py[-1]), arrowstyle="-|>", mutation_scale=6, color="#666", lw=0.9, zorder=5))
    if not lateral:
        eddies(0.9, 2.0); eddies(4.65, 5.9); H(1.0, 1.0, True); H(3.1, 0.1, False); H(3.9, 0.1, False); H(5.5, 1.0, True)
        ax.text(1.85, 0.92, "mixing over hot sand", ha="center", va="bottom", fontsize=7.5, color="#666", zorder=6)
        ax.text(3.3, 0.76, "calm air over shade", ha="center", va="center", fontsize=7.5, color="#4a5a70", zorder=6)
        ax.text(3.0, 1.33, "each patch on its own: no carryover", ha="center", va="top", fontsize=8, color="#333", zorder=6)
        # near-surface air implied by treating each patch alone (local equilibrium with the ground below):
        # warm over the sunlit sand, cool over the shade, a sharp step at both shadow edges, nothing carried across
        for xa, xb, v in ((x0, xs, 1.0), (xs, xe, 0.0), (xe, x1, 1.0)):
            ax.add_patch(Rectangle((xa, 0.0), xb - xa, 0.22, color=hot(0.1 + 0.9 * v), lw=0, alpha=0.9, zorder=3.5))
    else:
        # air layer the ground exchanges heat with: station air (grey) plus the memory of the ground just crossed
        # air-layer temperature along the wind: warm over the sunlit sand, cooling gradually inside the
        # shade (memory length L_MEM), still cool just past it, then recovering over the downwind sand
        xx = np.linspace(x0, x1, 400); anom = air_profile(xx)
        for i in range(len(xx) - 1):
            ax.add_patch(Rectangle((xx[i], 0.0), xx[i + 1] - xx[i], 0.22, color=hot(0.1 + 0.9 * anom[i]), lw=0, alpha=0.9, zorder=3.5))
        fade(ax, xe, xs, yl0, -yl0, WARM, 0.45, 3.2)      # outcome: shade warmed, most near the upwind (open) edge
        fade(ax, xs, x0, yl0, -yl0, BLUE, 0.3, 3.2)       # outcome: sand just past the downwind edge cooled
        eddies(0.9, 2.0); eddies(2.45, 4.3, r=0.06, y=0.74); eddies(4.65, 5.9)
        H(1.0, 1.0, True); H(3.0, 0.25, False); H(3.9, 0.5, False); H(5.5, 1.0, True)
        ax.text(4.0, 0.3, "① still\nwarm", ha="left", va="bottom", fontsize=7.5, color="#b4541a", zorder=6)
        ax.text(3.3, 0.92, "\u2461 eddies persist", ha="center", va="bottom", fontsize=7.5, color="#444", zorder=6)
        ax.text(3.0, 1.33, "air carried from sunlit sand into shade", ha="center", va="top", fontsize=8, color="#333", zorder=6)

# ---------------------------------------------------------------------------------------------
# (c), (d): one diagram per term of the lateral process. Two strips of the same landscape, "without" above
# "with"; the sunlit-sand columns are drawn by identical calls and only the shade (c) or the two
# shade edges (d) differ, as in the Julia code:
#   (c) floor CH = max(CH, neutral) is a per-pixel minimum: inactive over hot sand (CH ~1.8x
#       neutral), it lifts the collapsed shade value (~0.2x neutral) to exactly neutral (1.0x);
#   (d) advected_air_anomaly() is zero over homogeneous ground and keeps a one-sided memory
#       (e-folding ~0.7 m) of the ground just crossed, so only the two edge columns change.
# ---------------------------------------------------------------------------------------------
GT1, GT2, TOP1, TOP2 = 0.68, 0.18, 1.0, 0.52          # ground-top and sky-top of the two rows (y fractions)

def panel_frame(ax, title):
    ax.set_xlim(-1.1, 6.0); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=4)
    fig.canvas.draw(); bb = ax.get_position(); fw, fh = fig.get_size_inches()
    return (7.1 / (bb.width * fw)) / (1.0 / (bb.height * fh))      # x units per y unit for a round shape

def base_strip(ax, gt, top, tag):
    ax.add_patch(Rectangle((0, gt), 6, top - gt, color=SKY, lw=0, zorder=0))
    ax.add_patch(Rectangle((0, gt - 0.08), 6, 0.08, color=SAND, lw=0, zorder=1))
    gx = rng.uniform(0, 6, 40); gy = rng.uniform(gt - 0.075, gt - 0.005, 40)
    ax.scatter(gx, gy, s=rng.uniform(2, 5, 40), color=GRAVEL, alpha=0.7, lw=0, zorder=2)
    ax.add_patch(Rectangle((xs, gt - 0.08), xe - xs, 0.08, color=SHADOW, alpha=0.45, lw=0, zorder=3))
    for cx, cy, w, h, c in [(1.85, gt + 0.02, 0.45, 0.045, "#8a9a6a"), (2.15, gt + 0.02, 0.40, 0.040, "#7f905f"), (2.00, gt + 0.05, 0.45, 0.045, "#73864f")]:
        ax.add_patch(Ellipse((cx, cy), w, h, color=c, lw=0, zorder=4))
    ax.text(-0.55, gt + 0.17, tag, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#333")

def ground_words(ax, gt):
    ax.text(1.0, gt - 0.04, "hot sand", ha="center", va="center", fontsize=7.5, color="#6b4a1e", zorder=6)
    ax.text(3.3, gt - 0.04, "cool shade", ha="center", va="center", fontsize=7.5, color="#2f3f55", zorder=6)
    ax.text(5.2, gt - 0.04, "hot sand", ha="center", va="center", fontsize=7.5, color="#6b4a1e", zorder=6)

def wind_arrow(ax):
    ax.add_patch(FancyArrowPatch((5.75, 0.95), (4.95, 0.95), arrowstyle="-|>", mutation_scale=11, color="#555", lw=1.3, zorder=5))
    ax.text(5.35, 0.962, "wind", ha="center", va="bottom", fontsize=7.5, color="#555")

def eddy(ax, xc, yc, r, asp, color="#666", lw=0.9, ls="-", head=6, arrow=True, alpha=1.0):
    t = np.linspace(0.3, 2 * np.pi - 0.2, 40)
    px, py = xc + asp * r * np.cos(t), yc + r * np.sin(t)
    ax.plot(px, py, color=color, lw=lw, ls=ls, alpha=alpha, zorder=5)
    if arrow: ax.add_patch(FancyArrowPatch((px[-2], py[-2]), (px[-1], py[-1]), arrowstyle="-|>", mutation_scale=head, color=color, lw=lw, zorder=5))

def heat(ax, x, gt, kind):
    y0, y1, lw, ms, al = {"strong_up": (0.015, 0.13, 2.6, 13, 1.0), "stronger_up": (0.015, 0.14, 3.2, 15, 1.0),
                          "medium_down": (0.12, 0.015, 1.5, 10, 1.0), "faint_down": (0.07, 0.015, 0.8, 7, 0.85)}[kind]
    ax.add_patch(FancyArrowPatch((x, gt + y0), (x, gt + y1), arrowstyle="-|>", mutation_scale=ms, color=RED, lw=lw, alpha=al, zorder=6))

def panel_turbulence(ax):
    asp = panel_frame(ax, "(d) Term ②: stirring kept up over the shade")
    R_HOT, R_FLOOR, R_GHOST = 0.050, 0.030, 0.018
    for gt, top, tag, yc in [(GT1, TOP1, "without\n②", GT1 + 0.18), (GT2, TOP2, "with\n②", GT2 + 0.18)]:
        base_strip(ax, gt, top, tag)
        for x in (0.6, 1.2, 1.8, 4.8, 5.45): eddy(ax, x, yc, R_HOT, asp)          # hot sand: identical in both rows
        heat(ax, 0.9, gt, "strong_up"); heat(ax, 5.12, gt, "strong_up")
        if gt == GT1:                                                             # without: mixing collapses over the cool shade
            for x in (2.75, 3.3, 3.85): eddy(ax, x, yc, R_GHOST, asp, color="#b8b8b8", lw=0.8, ls=(0, (1.2, 1.2)), arrow=False, alpha=0.9)
            heat(ax, 3.3, gt, "faint_down")
        else:                                                                     # with: a per-pixel minimum keeps neutral mixing
            for x in (2.75, 3.3, 3.85): eddy(ax, x, yc, R_FLOOR, asp, head=5)
            heat(ax, 3.3, gt, "medium_down")
            ax.add_patch(Rectangle((xs, gt - 0.08), xe - xs, 0.08, color=WARM, alpha=0.22, lw=0, zorder=3.5))
            ax.text(3.3, gt - 0.04, "shade warmed", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#8a3a08", zorder=7)
    ground_words(ax, GT1)
    ax.text(3.3, 0.93, "mixing collapses", ha="center", va="bottom", fontsize=7.5, color="#333")
    ax.text(3.3, 0.43, "weaker, but never collapses", ha="center", va="bottom", fontsize=7.5, color="#333")
    for x, r in ((4.3, 0.016), (4.65, 0.027), (5.1, 0.042)): eddy(ax, x, 0.05, r, asp, lw=0.8, arrow=False)
    ax.text(4.1, 0.05, "weak", ha="right", va="center", fontsize=7.5, color="#777"); ax.text(5.4, 0.05, "strong", ha="left", va="center", fontsize=7.5, color="#777")
    ax.text(3.45, 0.05, "mixing:", ha="right", va="center", fontsize=7.5, color="#777")

def panel_advection(ax):
    asp = panel_frame(ax, "(c) Term ①: warm air carried into the shade")
    cols = (1.2, 2.65, 3.9, 4.75, 5.65)
    def pill(yb):
        ax.add_patch(Rectangle((0.44, yb - 0.04), 5.32, 0.08, color=AIR, lw=0, zorder=3))
        for cx in (0.44, 5.76): ax.add_patch(Ellipse((cx, yb), 0.28, 0.08, color=AIR, lw=0, zorder=3))
    # row 1, without: the whole ground talks to one uniform weather-station air
    base_strip(ax, GT1, TOP1, "without\n①"); wind_arrow(ax); ground_words(ax, GT1)
    yb = GT1 + 0.18; pill(yb)
    ax.text(3.1, yb, "air temperature: the weather-station value everywhere", ha="center", va="center", fontsize=7.5, color="#333", zorder=7)
    for x, k in zip(cols, ("strong_up", "faint_down", "faint_down", "strong_up", "strong_up")): heat(ax, x, GT1, k)   # cols: 1.2 sand, 2.65 and 3.9 shade, 4.75 and 5.65 sand
    # row 2, with: the same air, except that for about a metre past each edge it still remembers the ground it crossed
    base_strip(ax, GT2, TOP2, "with\n①")
    yp = GT2 + 0.18
    # air temperature along the wind, same gradual band as in (b): warm over the sand, cooling inside the
    # shade, still cool past the edge, recovering over the downwind sand
    xx = np.linspace(0.3, 5.9, 400); anom = air_profile(xx)
    for i in range(len(xx) - 1):
        ax.add_patch(Rectangle((xx[i], yp - 0.04), xx[i + 1] - xx[i], 0.08, color=hot(0.1 + 0.9 * anom[i]), lw=0, alpha=0.9, zorder=3.5))
    for x, k in zip(cols, ("stronger_up", "faint_down", "medium_down", "strong_up", "strong_up")): heat(ax, x, GT2, k)   # wind from the right
    fade(ax, xe, 2.95, GT2 - 0.08, 0.08, WARM, 0.5, 3.5); fade(ax, xs, 0.85, GT2 - 0.08, 0.08, BLUE, 0.5, 3.5)
    ax.text(5.85, 0.555, "below: the air carried by the wind", ha="right", va="center", fontsize=7.2, color="#444")
    ax.text(3.6, 0.43, "still warm", ha="center", va="bottom", fontsize=7.5, color="#b4541a")
    ax.text(xe - 0.6, GT2 - 0.04, "warmed", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#8a3a08", zorder=7)
    ax.text(xs - 0.65, GT2 - 0.04, "cooled", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1f5f8b", zorder=7)
    # keys in the bottom strip: red arrows, and a 1 m bar
    for x, up, txt in ((-0.95, True, "heat out of ground"), (1.25, False, "heat into ground")):
        ax.add_patch(FancyArrowPatch((x, 0.015 if up else 0.09), (x, 0.09 if up else 0.015), arrowstyle="-|>", mutation_scale=9, color=RED, lw=1.8, zorder=6))
        ax.text(x + 0.12, 0.05, txt, ha="left", va="center", fontsize=7.5, color="#777")
    ax.text(3.15, 0.05, "thicker = more", ha="left", va="center", fontsize=7.5, color="#777")
    ax.plot([4.85, 5.85], [0.04, 0.04], color="#555", lw=1.0); ax.plot([4.85, 4.85], [0.028, 0.052], color="#555", lw=1.0); ax.plot([5.85, 5.85], [0.028, 0.052], color="#555", lw=1.0)
    ax.text(5.35, 0.055, "1 m", ha="center", va="bottom", fontsize=7.5, color="#555")

scene(axes[0, 0], "(a) Without lateral exchange", False)
scene(axes[0, 1], "(b) With lateral exchange", True)
panel_advection(axes[1, 0]); panel_turbulence(axes[1, 1])
if OUT_EXT == ".png":
    fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight")
elif OUT_EXT == ".pdf":
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
else:
    fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
print("saved")
