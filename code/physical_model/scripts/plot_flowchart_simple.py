"""Simplified flowchart of final_physical_model.jl: the steps shared by both runs in grey, and the two
places where the run forks into a 'without lateral' branch (blue-grey) and a 'with lateral' branch (purple)."""
import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "flowchart_with_without")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
MONO = "DejaVu Sans Mono"
STYLE = {"shared":  dict(fc="#f4f4f4", ec="#9a9a9a", tcol="#222222", bcol="#333333", acol="#777777"),
         "without": dict(fc="#e2e6ec", ec="#4d5560", tcol="#2f3a48", bcol="#2f3a48", acol="#4d5560"),
         "with":    dict(fc="#efe5f8", ec="#7b3fb3", tcol="#7b3fb3", bcol="#4a2a6a", acol="#7b3fb3")}
FW, FH = 8.6, 9.4
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0.03, 0.03, 0.94, 0.94]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
W_in, H_in = 0.94 * FW, 0.94 * FH; XIN, YIN = W_in / 100, H_in / 100; MA = W_in / H_in
pt = lambda p: p / 72.0
TFS, BFS, CFS = 8.0, 7.0, 6.8
TLH, BLH, CLH = pt(TFS * 1.35) / YIN, pt(BFS * 1.4) / YIN, pt(CFS * 1.55) / YIN
XL, XR, XM = 28.0, 72.0, 50.0                      # column centres: without, with, shared
LEFT, RIGHT, MID = (6.0, 48.5), (51.5, 94.0), (6.0, 94.0)

def height(body, code, ref=None):
    return 0.9 + TLH + len(body) * BLH + (CLH + 0.3 if code else 0) + (1.1 if ref else 0) + 0.7

def box(x0, x1, ytop, title, body=(), code=None, ref=None, kind="shared", h=None, z=3):
    s = STYLE[kind]; h = h or height(body, code, ref); xc = 0.5 * (x0 + x1)
    ax.add_patch(FancyBboxPatch((x0, ytop - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.2", fc=s["fc"], ec=s["ec"], lw=1.1, zorder=z, mutation_aspect=MA))
    y = ytop - 0.9
    ax.text(xc, y, title, ha="center", va="top", fontsize=TFS, fontweight="bold", color=s["tcol"], zorder=z + 1); y -= TLH
    for line in body:
        ax.text(xc, y, line, ha="center", va="top", fontsize=BFS, color=s["bcol"], zorder=z + 1); y -= BLH
    if code:
        y -= 0.3
        ax.text(xc, y, code, ha="center", va="top", fontsize=CFS, family=MONO, color=s["tcol"], zorder=z + 1,
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.7))
    if ref:
        ax.text(x1 - 1.0, ytop - h + 0.5, ref, ha="right", va="bottom", fontsize=5.8, color="#888", zorder=z + 1)
    return ytop - h

def arrow(p0, p1, kind="shared"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=STYLE[kind]["acol"], lw=1.3, zorder=2, shrinkA=0, shrinkB=0))

def fork(yb, yt):                                   # shared box above -> two branches below
    arrow((XM, yb), (XL, yt), "without"); arrow((XM, yb), (XR, yt), "with")

def merge(yb, yt):                                  # two branches above -> shared box below
    arrow((XL, yb), (XM, yt), "without"); arrow((XR, yb), (XM, yt), "with")

def split_row(ytop, left, right):
    h = max(height(left["body"], left.get("code"), left.get("ref")), height(right["body"], right.get("code"), right.get("ref")))
    box(*LEFT, ytop, kind="without", h=h, **left); box(*RIGHT, ytop, kind="with", h=h, **right)
    return ytop - h

GAP = 3.0
y = 99.0
b = box(*MID, y, "Inputs", ["drone maps at 15.6 cm: shade, sky view, solar radiation, vegetation height, TGI",
                            "weather-station data at flight time: air temperature, wind, humidity, soil"])
arrow((XM, b), (XM, b - GAP)); y = b - GAP
b = box(*MID, y, "Soil spin-up", ["one open soil column driven through the previous 24 h of hourly forcing (ERA5-Land, station-adjusted)",
                                  "its profile initialises the soil of every pixel"])
arrow((XM, b), (XM, b - GAP)); y = b - GAP
# ---- loop over two time steps
loop_top = y; y -= 2.4
ax.text(MID[1], loop_top - 0.6, "two time steps of 300 s", ha="right", va="top", fontsize=7.0, fontstyle="italic", color="#666")
b = split_row(y,
    dict(title="without lateral: weather-station air everywhere", body=["every pixel exchanges heat with the station air"], code="T_air_sfc = TAH", ref="line 788"),
    dict(title="with lateral ①: memory of the ground upwind", body=["air warmed over sunlit sand is carried into the shade;",
         "its memory fades over ≈ 0.7 m and is applied with gain 3"], code="T_air_sfc = TAH + 3 * advected_air_anomaly(TG)", ref="lines 371-416, 786-787"))
# fork into this row from the spin-up box, then merge below
fork(loop_top, y)
y_air_top, y_air_bot = y, b
# ---- per-pixel block
pix_top = b - GAP; y = pix_top - 2.2
ax.text(MID[1] - 0.5, pix_top - 0.5, "per pixel: Newton iteration (10 passes)", ha="right", va="top", fontsize=7.0, fontstyle="italic", color="#666")
b = box(*MID, y, "Exchange coefficients from the pixel's own stability (SFCDIF1)",
        ["hot ground under cooler air: unstable, strong mixing;  cold shaded ground: stable, mixing collapses"])
merge(y_air_bot, y); y_coef_bot = b
y = b - GAP
b = split_row(y,
    dict(title="without lateral: coefficients used as computed", body=["mixing over a cold shade falls to ≈ 0.2 × neutral"], code="CH", ref="line 473"),
    dict(title="with lateral ②: floor on the exchange coefficients", body=["never below the neutral value, which wind shear alone gives:",
         "mixing over the shade stays ≥ 1.0 × neutral"], code="CH = max(CH, VKC^2 / (TMPCM * TMPCH))", ref="lines 475-480"))
fork(y_coef_bot, y); y_floor_bot = b
y = b - GAP
b = box(*MID, y, "Sensible heat, radiation, evaporation, soil heat flux",
        ["SH = $\\rho c_p$ / $r_{ah}$ $\\cdot$ ($T_G$ $-$ $T_{air,sfc}$),   $r_{ah}$ = 1 / ($C_H$ u)", "S $-$ L $-$ SH $-$ E $-$ G = 0  $\\rightarrow$  new $T_G$"])
merge(y_floor_bot, y)
pix_bot = b - 1.2
ax.add_patch(FancyBboxPatch((MID[0] - 1.5, pix_bot), MID[1] - MID[0] + 3.0, pix_top - pix_bot, boxstyle="round,pad=0,rounding_size=1.2", fc="#fbfbfb", ec="#bbb", lw=0.9, zorder=1, mutation_aspect=MA))
arrow((XM, b), (XM, pix_bot - GAP + 1.2)); y = pix_bot - GAP + 1.2
b = box(*MID, y, "Soil column update and surface re-diagnosis", ["heat conduction through 66 layers of 3 cm, then the energy balance again with the soil held fixed"])
loop_bot = b - 1.4
ax.add_patch(FancyBboxPatch((MID[0] - 3.0, loop_bot), MID[1] - MID[0] + 6.0, loop_top - loop_bot, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec="#999", lw=1.0, ls=(0, (4, 3)), zorder=1, mutation_aspect=MA))
# loop-back arrow on the left edge
ax.plot([MID[0], 1.2, 1.2], [0.5 * (b + y), 0.5 * (b + y), y_air_top - 0.5 * (y_air_top - y_air_bot)], color="#777", lw=1.0, zorder=2)
ax.add_patch(FancyArrowPatch((1.2, 0.5 * (y_air_top + y_air_bot)), (LEFT[0], 0.5 * (y_air_top + y_air_bot)), arrowstyle="-|>", mutation_scale=10, color="#777", lw=1.0, zorder=2, shrinkA=0, shrinkB=0))
ax.text(1.2, 0.5 * (0.5 * (b + y) + 0.5 * (y_air_top + y_air_bot)), "step 2", rotation=90, ha="center", va="center", fontsize=6.3, color="#777", bbox=dict(fc="white", ec="none", pad=0.8), zorder=3)
# ---- outputs
y = loop_bot - GAP
b = split_row(y, dict(title="Output: ground-temperature map", body=["predictions/no_lateral/"]),
                 dict(title="Output: ground-temperature map", body=["predictions/with_lateral/"]))
fork(loop_bot, y)
# ---- legend
ly = b - 3.2
for x, kind, label in ((6.0, "shared", "shared by both runs"), (34.0, "without", "without lateral exchange (LATERAL=off)"), (66.0, "with", "with lateral exchange (LATERAL=on)")):
    ax.add_patch(Rectangle((x, ly - 1.1), 3.6, 2.2, fc=STYLE[kind]["fc"], ec=STYLE[kind]["ec"], lw=1.1))
    ax.text(x + 5.0, ly, label, va="center", fontsize=6.8, color=STYLE[kind]["tcol"])
print(f"bottom at y = {ly - 1.5:.1f}")
crop = Bbox([[0.0, 0.03 * FH + (ly - 2.8) / 100 * H_in], [FW, FH]])      # trim the unused bottom of the canvas
fig.savefig(OUT + ".png", dpi=200, bbox_inches=crop); fig.savefig(OUT + ".pdf", bbox_inches=crop); print("saved")
