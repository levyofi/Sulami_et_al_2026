"""Two demonstrations of what the lateral exchange does in shade (final physical model, LATERAL on vs off).

1. Patch maps: two 10 x 10 m windows (64 px) containing a shadow: drone IR, model without lateral, model with
   lateral, their difference, and the thin air layer the lateral model feels.
2. Matrices along the wind across the shade edge: the advected thin air layer (row 1, lateral runs only), the air the
   sensible heat flux between ground and air in W m-2 (row 2, + = ground heats the air), ground surface (row 3) and
   first soil layer 0-3 cm (row 3), numbers in the cells, without vs with lateral, at the end of the run and
   tracked through the run (start, 5 min, 10 min).

Inputs: stage dumps written by model_variant_demo.jl (DUMP_DIR); run_demo.sh produces them.
Usage: DUMP_DIR=<dir> python plot_lateral_demo.py
"""
import os, glob, numpy as np, pandas as pd, rasterio as rs
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrow

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
RAW = os.environ.get("BASE_DATA_DIR", os.path.join(REPO_ROOT, "data", "submaps_cropped"))
DUMP = os.environ["DUMP_DIR"]
GSD = 0.1556; W = 64
PATCHES = [  # flight, submap, row0, col0, short label
    ("Zeelim_23.9.19_1610", 3, 691, 736, "Shrub shadow, 16:10"),
    ("Zeelim_23.9.19_1410", 5, 616, 562, "Dune slip-face shadow, 14:10"),
]
# Wind direction per flight (degrees the wind blows FROM): the station logger at flight time, as in the final model
# since 2026-10-16 (winddir_per_flight.csv, written by the WINDDIR experiment); WIND_DIR_MODE=prescribed uses 120/300.
_wd = pd.read_csv(os.path.join(HERE, "winddir_per_flight.csv")).set_index("flight")
def wind_from(fl):
    if os.environ.get("WIND_DIR_MODE", "station") == "prescribed": return 120.0 if fl[-4:] in ("0610", "0700", "0800") else 300.0
    return float(_wd.loc[fl, "station_deg"])
def downwind(fl):
    th = np.deg2rad(wind_from(fl)); return np.cos(th), -np.sin(th)   # downwind unit vector (row, col)


def rd(p):
    with rs.open(p) as s: a = s.read(1).astype(float)
    return a - 273.15 if np.nanmean(a) > 150 else a


def dump(fl, sub, mode, stage, var):
    return rd(f"{DUMP}/{fl}_{sub}_{mode}_{stage}_{var}.tif")


# ----------------------------------------------------------------------------- demonstration 1: patch maps
fig, axes = plt.subplots(len(PATCHES), 5, figsize=(15.5, 3.3 * len(PATCHES) + 0.6))
for r, (fl, sub, r0, c0, lab) in enumerate(PATCHES):
    sl = (slice(r0, r0 + W), slice(c0, c0 + W))
    sh = rd(f"{RAW}/{fl}/shade_{sub}.tif")[sl] > 0.5
    ir = rd(f"{RAW}/{fl}/IR_{sub}.tif")[sl]
    off = dump(fl, sub, "off", "s2_diag", "tg")[sl]; on = dump(fl, sub, "on", "s2_diag", "tg")[sl]
    air = dump(fl, sub, "on", "s2_diag", "tair")[sl]
    tah = dump(fl, sub, "off", "s2_diag", "tair")[0, 0]
    panels = [("Drone IR", ir - np.nanmean(ir[~sh])), ("Model, no lateral", off - np.nanmean(off[~sh])),
              ("Model, with lateral", on - np.nanmean(on[~sh])), ("With minus no lateral", on - off),
              ("Air layer, with lateral", air - tah)]
    lim = np.nanpercentile(np.abs(np.concatenate([p[1][sh] for p in panels[:3]])), 98)
    for c, (t, a) in enumerate(panels):
        ax = axes[r, c]
        if c < 3: im = ax.imshow(a, cmap="RdYlBu_r", vmin=-lim, vmax=0.3 * lim)
        elif c == 3: im = ax.imshow(a, cmap="PuOr_r", norm=TwoSlopeNorm(0, -2.5, 2.5))
        else: im = ax.imshow(a, cmap="PuOr_r", norm=TwoSlopeNorm(0, -4, 4))
        ax.contour(sh, [0.5], colors="k", linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(t, fontsize=11)
        if c == 0: ax.set_ylabel(lab, fontsize=10)
        if c in (0, 3, 4):
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
            cb.set_label(["°C vs sunlit ground", "°C", "°C vs reference air"][[0, 3, 4].index(c)], fontsize=8)
        if c == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7); cb.set_label("°C vs sunlit ground", fontsize=8)
        # scale bar 2 m and wind arrow
        if c == 0:
            ax.plot([3, 3 + 2 / GSD], [W - 4, W - 4], color="k", lw=2); ax.text(3, W - 6, "2 m", fontsize=7)
        if c == 4:
            DROW, DCOL = downwind(fl)
            ax.add_patch(FancyArrow(8, 8, 10 * DCOL, 10 * DROW, width=1.2, color="k")); ax.text(6, 6, "wind", fontsize=7)
    # numbers for the caption
    print(f"{lab}: shade mean  IR {np.nanmean(ir[sh]-np.nanmean(ir[~sh])):.2f}  no-lat {np.nanmean(off[sh]-np.nanmean(off[~sh])):.2f}  "
          f"with-lat {np.nanmean(on[sh]-np.nanmean(on[~sh])):.2f}  (°C vs sunlit);  with-minus-no in shade {np.nanmean((on-off)[sh]):.2f}, open {np.nanmean((on-off)[~sh]):.2f};  "
          f"air anomaly in shade {np.nanmean((air-tah)[sh]):.2f}, open {np.nanmean((air-tah)[~sh]):.2f}")
fig.suptitle("10 x 10 m patches: ground temperature in shade without and with lateral exchange (black line = shade edge)", fontsize=12)
fig.tight_layout(); out = os.path.join(HERE, "demo_patches.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); print("saved", out)


# ----------------------------------------------------------------------------- demonstration 2: 3 x 20 matrices
N = 20; N_OPEN = 8


def pick_line(fl, sub, r0, c0):
    """20-pixel line along the wind: cells 1..N_OPEN sunlit upwind, N_OPEN+1..N in shade; the one with the largest
    with-minus-without warming of its shaded cells inside the patch."""
    sh_full = rd(f"{RAW}/{fl}/shade_{sub}.tif") > 0.5
    DROW, DCOL = downwind(fl)
    d = dump(fl, sub, "on", "s2_diag", "tg") - dump(fl, sub, "off", "s2_diag", "tg")
    best = None
    for i in range(r0, r0 + W):
        for j in range(c0, c0 + W):
            rr = np.round(i + DROW * np.arange(N)).astype(int); cc = np.round(j + DCOL * np.arange(N)).astype(int)
            if rr.max() >= r0 + W or cc.max() >= c0 + W or rr.min() < r0 or cc.min() < c0: continue
            s = sh_full[rr, cc]
            if s[:N_OPEN].any() or not s[N_OPEN:].all(): continue
            score = d[rr, cc][N_OPEN:].mean()
            if best is None or score > best[0]: best = (score, rr, cc)
    return best[1], best[2]


# Row 1: the thin air layer of the advected-air equation (physical temperature; lateral runs only, from step 1 on).
# Row 2: sensible heat flux between ground and air, W m-2, positive = ground heats the air, negative = air heats
#        the ground (the model's SH; in the lateral run it is computed against TAH + 3 x advected anomaly).
# Rows 3-4: surface and first soil layer, C.
ROWS = [("air_layer", "tamarch", "Thin air layer\n(advected) °C", "T"),
        ("sensible_heat", "sh", "Sensible heat\nground → air (W/m²)", "F"),
        ("surface", "tg", "Ground\nsurface °C", "T"), ("soil", "stc1", "Soil\n0-3 cm °C", "T")]
NR = len(ROWS); KIND = np.array([r[3] for r in ROWS])
STAGES = [("init", "start"), ("s1_diag", "after 5 min"), ("s2_diag", "after 10 min")]


def matrix(fl, sub, rr, cc, mode, stage):
    out = []
    for _, v, _, kind in ROWS:
        f = f"{DUMP}/{fl}_{sub}_{mode}_{stage}_{v}.tif"
        if not os.path.exists(f): out.append(np.full(len(rr), np.nan)); continue
        with rs.open(f) as src: a = src.read(1).astype(float)[rr, cc]
        out.append(a - 273.15 if kind == "T" else a)
    return np.array(out)


FLUX_CM = "RdBu_r"   # red = ground heats the air, blue = air heats the ground


def fmt(v, kind): return f"{v:.1f}" if kind == "T" else f"{v:+.0f}"


def draw_matrix(ax, M, vmin, vmax, fmax, title, numbers=True, shade_bar=True, diff=False, tlim=None):
    """Temperature rows on one inferno scale (vmin..vmax); the flux row on a diverging scale +-fmax.
    diff=True draws differences: temperature rows diverging +-tlim, flux row diverging +-fmax."""
    T = np.ma.masked_invalid(np.where(KIND[:, None] == "T", M, np.nan)); F = np.ma.masked_invalid(np.where(KIND[:, None] == "F", M, np.nan))
    cm = matplotlib.colormaps["PuOr_r" if diff else "inferno"].copy(); cm.set_bad((0, 0, 0, 0))
    bg = np.ma.masked_where(~np.isnan(M), np.zeros_like(M)); cmb = matplotlib.colormaps["Greys"].copy(); cmb.set_bad((0, 0, 0, 0))
    ax.imshow(bg, cmap=cmb, vmin=-1, vmax=4, aspect="auto")            # grey background for not-modelled cells
    if diff: ax.imshow(T, cmap=cm, norm=TwoSlopeNorm(0, -tlim, tlim), aspect="auto")
    else: ax.imshow(T, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.imshow(F, cmap=FLUX_CM, norm=TwoSlopeNorm(0, -fmax, fmax), aspect="auto")
    if numbers:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    if j == M.shape[1] // 2: ax.text(j, i, "no counterpart without lateral" if diff else "not modelled", ha="center", va="center", fontsize=7, color="0.4")
                    continue
                if KIND[i] == "T" and not diff: col = "white" if v < vmin + 0.55 * (vmax - vmin) else "black"
                elif KIND[i] == "F": col = "white" if abs(v) > 0.6 * fmax else "black"
                else: col = "white" if abs(v) > 0.7 * tlim else "black"
                ax.text(j, i, fmt(v, KIND[i]), ha="center", va="center", fontsize=6.3, color=col)
    ax.set_xticks([]); ax.set_yticks(range(NR)); ax.set_yticklabels([r[2] for r in ROWS], fontsize=8)
    ax.set_title(title, fontsize=10, loc="left")
    if shade_bar:
        ax.axvline(N_OPEN - 0.5, color="white", lw=1.5)
        ax.text((N_OPEN - 1) / 2, -0.7, "sun", ha="center", fontsize=8, color="#d08000")
        ax.text(N_OPEN + (N - N_OPEN - 1) / 2, -0.7, "shade", ha="center", fontsize=8, color="#404080")
        ax.annotate("", xy=(N - 0.7, -1.35), xytext=(0.3, -1.35), arrowprops=dict(arrowstyle="->", lw=1.3), annotation_clip=False)
        ax.text(N / 2, -1.5, "wind", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(NR - 0.5, -1.8)


all_rows = []
for fl, sub, r0, c0, lab in PATCHES:
    rr, cc = pick_line(fl, sub, r0, c0)
    print(f"{lab}: transect starts at row {rr[0]}, col {cc[0]} (patch origin {r0},{c0}), along wind from {wind_from(fl):g} deg")
    Ms = {(m, s): matrix(fl, sub, rr, cc, m, s) for m in ("off", "on") for s, _ in STAGES}
    for (m, s), M in Ms.items():
        for i, (name, _, _, kind) in enumerate(ROWS):
            for j in range(N):
                all_rows.append(dict(patch=lab, mode=m, stage=s, layer=name, unit="C" if kind == "T" else "W/m2", cell=j + 1,
                                     dist_m=round((j - N_OPEN + 0.5) * GSD, 3), shade=int(j >= N_OPEN), value=round(float(M[i, j]), 2)))
    isT = KIND == "T"
    allT = np.concatenate([M[isT].ravel() for M in Ms.values()]); allF = np.concatenate([M[~isT].ravel() for M in Ms.values()])
    vmin, vmax = np.nanmin(allT), np.nanmax(allT); fmax = min(80.0, max(10.0, float(np.nanmax(np.abs(allF))))) if np.isfinite(allF).any() else 10.0   # colour scale capped at +-80 W/m2 so the shade stays legible; numbers are exact

    # final state, without vs with, plus the difference
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.6))
    draw_matrix(axes[0], Ms[("off", "s2_diag")], vmin, vmax, fmax, "No lateral exchange")
    draw_matrix(axes[1], Ms[("on", "s2_diag")], vmin, vmax, fmax, "With lateral exchange")
    D = Ms[("on", "s2_diag")] - Ms[("off", "s2_diag")]; D[0] = np.nan   # the thin air layer has no no-lateral counterpart
    draw_matrix(axes[2], D, None, None, max(10, np.nanmax(np.abs(D[~isT]))), "Difference (with minus no lateral)", shade_bar=False, diff=True,
                tlim=max(2, np.nanmax(np.abs(D[isT]))))
    axes[2].axvline(N_OPEN - 0.5, color="k", lw=1.2)
    axes[2].set_xticks([N_OPEN - 0.5 + k / GSD for k in (-1, 0, 1)]); axes[2].set_xticklabels(["-1 m", "edge", "+1 m"], fontsize=8)
    fig.suptitle(f"{lab}: 20 pixels (3.1 m) along the wind across the shade edge, end of run\n"
                 "heat row: + ground heats the air, - air heats the ground", fontsize=11)
    fig.tight_layout(); out = os.path.join(HERE, f"demo_matrix_{fl[-4:]}_{sub}.png"); fig.savefig(out, dpi=180, bbox_inches="tight"); print("saved", out)

    # tracked through the run
    fig, axes = plt.subplots(len(STAGES), 2, figsize=(15, 8.8), sharex=True)
    for k, (s, sl_) in enumerate(STAGES):
        for c, m in enumerate(("off", "on")):
            draw_matrix(axes[k, c], Ms[(m, s)], vmin, vmax, fmax, ("No lateral: " if m == "off" else "With lateral: ") + sl_, shade_bar=(k == 0))
            if c == 1: axes[k, c].set_yticklabels([])
    fig.suptitle(f"{lab}: the same 4 x 20 cells tracked through the run (heat row: + ground heats the air, - air heats the ground)", fontsize=11)
    fig.tight_layout(); out = os.path.join(HERE, f"demo_matrix_evolution_{fl[-4:]}_{sub}.png"); fig.savefig(out, dpi=180, bbox_inches="tight"); print("saved", out)

    for m in ("off", "on"):
        M = Ms[(m, "s2_diag")]
        print(f"  {m:3s} end, shade cells: " + "  ".join(f"{r[0]} {np.nanmean(M[i, N_OPEN:]):.2f}" for i, r in enumerate(ROWS)) +
              " ; sun cells: " + "  ".join(f"{r[0]} {np.nanmean(M[i, :N_OPEN]):.2f}" for i, r in enumerate(ROWS)))
pd.DataFrame(all_rows).to_csv(os.path.join(HERE, "demo_matrix_values.csv"), index=False)
print("saved demo_matrix_values.csv")
