"""Plain-language flowchart of the ground-temperature model: the steps shared by both versions in grey,
and the two places where the version without lateral exchange (blue-grey) and the version with it (purple) differ.
No equations, no code, no loop counts: this is the version for readers who are not modellers.
Order: the stirring fork (process 1) comes before the which-air fork (process 2); in the code the air-layer map is
computed first because it needs the whole map, but for the reader both are simply inputs to the heat balance."""
import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox
plt.rcParams.update({"font.family": "DejaVu Sans"})
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "flowchart_plain")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
STYLE = {"shared":  dict(fc="#f4f4f4", ec="#9a9a9a", tcol="#222222", bcol="#333333", acol="#777777"),
         "without": dict(fc="#e2e6ec", ec="#4d5560", tcol="#2f3a48", bcol="#2f3a48", acol="#4d5560"),
         "with":    dict(fc="#efe5f8", ec="#7b3fb3", tcol="#7b3fb3", bcol="#4a2a6a", acol="#7b3fb3")}
FW, FH = 8.6, 11.2
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0.03, 0.03, 0.94, 0.94]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
W_in, H_in = 0.94 * FW, 0.94 * FH; XIN, YIN = W_in / 100, H_in / 100; MA = W_in / H_in
pt = lambda p: p / 72.0
TFS, BFS = 8.3, 7.3
TLH, BLH = pt(TFS * 1.4) / YIN, pt(BFS * 1.42) / YIN
XL, XR, XM = 28.0, 72.0, 50.0                      # column centres: without, with, shared
LEFT, RIGHT, MID = (6.0, 48.5), (51.5, 94.0), (6.0, 94.0)
GAP = 0.26 / YIN                                   # arrow length: 0.26 inch

def height(body): return 0.12 / YIN + TLH + len(body) * BLH + 0.07 / YIN      # top pad, title, lines, bottom pad (inches)

def box(x0, x1, ytop, title, body=(), kind="shared", h=None, z=3):
    s = STYLE[kind]; h = h or height(body); xc = 0.5 * (x0 + x1)
    ax.add_patch(FancyBboxPatch((x0, ytop - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.0", fc=s["fc"], ec=s["ec"], lw=1.1, zorder=z, mutation_aspect=MA))
    y = ytop - 0.12 / YIN
    ax.text(xc, y, title, ha="center", va="top", fontsize=TFS, fontweight="bold", color=s["tcol"], zorder=z + 1); y -= TLH
    for line in body:
        ax.text(xc, y, line, ha="center", va="top", fontsize=BFS, color=s["bcol"], zorder=z + 1); y -= BLH
    return ytop - h

def arrow(p0, p1, kind="shared"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=STYLE[kind]["acol"], lw=1.3, zorder=2, shrinkA=0, shrinkB=0))

def fork(yb, yt):  arrow((XM, yb), (XL, yt), "without"); arrow((XM, yb), (XR, yt), "with")
def merge(yb, yt): arrow((XL, yb), (XM, yt), "without"); arrow((XR, yb), (XM, yt), "with")

def split_row(ytop, left, right):
    h = max(height(left["body"]), height(right["body"]))
    box(*LEFT, ytop, kind="without", h=h, **left); box(*RIGHT, ytop, kind="with", h=h, **right)
    return ytop - h

ax.text(XM, 99.6, "Lateral exchange: the wind carries air that has just crossed hot sunlit ground into the shade. That air arrives still stirred and still warm.",
        ha="center", va="top", fontsize=7.4, fontstyle="italic", color="#444")
y = 99.6 - pt(7.6 * 1.4) / YIN - 0.12 / YIN
b = box(*MID, y, "What goes in",
        ["Drone maps: where shade falls, how much sky and sun each patch of ground gets, how tall and green the plants are.",
         "Weather-station readings at flight time: air temperature, wind speed, humidity, soil temperature and moisture.",
         "Wind direction is not measured: it follows the site's usual daily pattern (from the east early, from the west later).",
         "Hourly weather for the day and night before the flight: regional weather data adjusted to match the station."])
arrow((XM, b), (XM, b - GAP)); y = b - GAP
b = box(*MID, y, "Starting soil temperatures",
        ["First, the model follows one patch of open ground through the weather of the previous day and night.",
         "The soil temperatures it has reached by flight time are the starting point for every patch of ground."])
arrow((XM, b), (XM, b - GAP)); y = b - GAP
b = box(*MID, y, "Which air sits over each patch",
        ["The ground trades heat with the thin layer of air right above it.", "The two versions differ in the temperature they give this air: the first part of the process."])
fork(b, b - GAP); y = b - GAP
b = split_row(y,
    dict(title="Without lateral exchange", body=["The air over every patch is given the same temperature:", "the one measured at the weather station,",
                                                 "in the sun and in the shade alike.", "The ground the wind has just crossed makes no difference."]),
    dict(title="With lateral exchange: the warm air", body=["Air warmed over hot sunlit ground is blown into the shade", "and stays warm for about a metre, warming the shade there.",
                                                      "Air cooled over the shade stays cool for about a metre", "after leaving it; elsewhere it is the weather-station air."]))
merge(b, b - GAP); y = b - GAP
b = box(*MID, y, "How ground and air trade heat",
        ["Heat passes between the ground and the air by stirring: the more the air is stirred, the faster heat moves.",
         "The wind stirs the air a little. Hot ground heats the air from below; the air rises and is stirred far more.",
         "Cold shaded ground cools the air from below; the air settles and is stirred far less, so heat moves slowly."])
fork(b, b - GAP); y = b - GAP
b = split_row(y,
    dict(title="Without lateral exchange", body=["Each patch sets the stirring from its own temperature.", "A cold shaded patch is treated as if the ground around it",
                                                 "were just as cold: the stirring over it drops sharply,", "less heat comes down from the air above, so it stays cold."]),
    dict(title="With lateral exchange: the stirred air", body=["Air churned up over hot sunlit ground is blown sideways", "into the shade beside it, so the shade is never as calm",
                                                      "as if it stood alone. So the model gives every patch", "at least the stirring that the wind alone makes;",
                                                      "this matters where ground is cooler than air, mostly shade."]))
merge(b, b - GAP); y = b - GAP
b = box(*MID, y, "Heat balance of each patch",
        ["Each patch gains heat from the sun and the sky, and sends heat back to the sky.",
         "It trades heat with the air above it, using the stirring and the air temperature from the two steps above.",
         "It loses heat by evaporation and trades heat with the soil. The balance gives its surface temperature."])
arrow((XM, b), (XM, b - GAP)); y = b - GAP
b = box(*MID, y, "Soil below the surface",
        ["Heat passing through the surface warms or cools the soil below, which in turn affects the surface.",
         "The model runs forward a short while under the flight-time weather, updating the surface and the soil.",
         "The surface temperature at the end of this short run is the prediction for the flight."])
fork(b, b - GAP); y = b - GAP
b = split_row(y, dict(title="Map without lateral exchange", body=["Predicted ground temperature of every patch,", "with each patch worked out on its own."]),
                 dict(title="Map with lateral exchange", body=["Predicted ground temperature of every patch,", "with the wind carrying heat across the edges of shade."]))
ly = b - 0.3 / YIN
for x, kind, label in ((6.0, "shared", "shared by both versions of the model"), (37.0, "without", "without lateral exchange: each patch on its own"), (74.0, "with", "with lateral exchange")):
    ax.add_patch(Rectangle((x, ly - 0.08 / YIN), 3.6, 0.16 / YIN, fc=STYLE[kind]["fc"], ec=STYLE[kind]["ec"], lw=1.1))
    ax.text(x + 5.0, ly, label, va="center", fontsize=7.0, color=STYLE[kind]["tcol"])
ly2 = ly - 0.24 / YIN
ax.text(6.0, ly2, "Sunlit ground warmer than the air and far from any shade is the same in both versions; the stirring acts throughout a shadow, the warmth only near its edges.",
        va="center", fontsize=7.0, color="#555")
crop = Bbox([[0.0, 0.03 * FH + (ly2 - 0.2 / YIN) / 100 * H_in], [FW, FH]])
fig.savefig(OUT + ".png", dpi=200, bbox_inches=crop); fig.savefig(OUT + ".pdf", bbox_inches=crop); print(f"saved (bottom at y = {ly2:.1f})")
