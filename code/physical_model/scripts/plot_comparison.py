"""Figures for the final model: (1) per-submap MAE boxplots with jittered points, physical
model with / without lateral exchange, absolute and offset-corrected;
(2) paired with/without boxplot (lines connect the same submap); (3) composite temperature
transect across shade edges, model maps blurred with the 2.5 px camera point-spread function.
Usage:  python scripts/plot_comparison.py   (after scripts/evaluate_errors.py)
"""
import os, numpy as np, pandas as pd, rasterio as rs
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(ROOT))
RAW = os.environ.get("BASE_DATA_DIR", os.path.join(REPO, "data", "submaps_cropped"))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
_err_cand = [os.path.join(ROOT, "errors", "errors_per_submap.csv"), os.path.join(REPO, "data", "physical_model_outputs", "errors_per_submap.csv")]
df = pd.read_csv(next(p for p in _err_cand if os.path.exists(p)))
order = ["Physical, no lateral", "Physical, with lateral"]
labels = {"Physical, no lateral": "Physical,\nno lateral", "Physical, with lateral": "Physical,\nwith lateral"}
colors = {"Physical, no lateral": "#e45756", "Physical, with lateral": "#7b3fb3"}
rng = np.random.default_rng(0)

# 1. two-way boxplots
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for r, off in enumerate(["none", "far_open"]):
    for c, hab in enumerate(["open", "shade"]):
        ax = axes[r, c]; d = df[(df.offset == off) & (df.microhabitat == hab)]
        data = [d[d.model == m].MAE.values for m in order]
        ax.boxplot(data, positions=[1, 2], widths=0.55, showmeans=True, showfliers=False,
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=6, zorder=5), medianprops=dict(color="black", lw=1.6))
        for i, (m, v) in enumerate(zip(order, data), 1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=20, color=colors[m], alpha=0.65, edgecolors="white", lw=0.4, zorder=3)
        ax.set_xticks([1, 2]); ax.set_xticklabels([labels[m] for m in order], fontsize=9)
        ax.set_title(f"{'Open ground' if hab == 'open' else 'Shaded ground'} - {'absolute errors' if off == 'none' else 'per-submap far-open offset removed'}", fontsize=10)
        ax.set_ylabel("Per-submap MAE (°C)"); ax.grid(axis="y", ls=":", alpha=0.5); ax.spines[["top", "right"]].set_visible(False)
        if off == "none" and hab == "open": ax.set_yscale("log")
        ax.text(0.02, 0.97, f"n = {len(data[0])} submaps", transform=ax.transAxes, va="top", fontsize=8, color="0.4")
fig.suptitle("Physical model without / with lateral heat exchange (10 flights, test-block pixels)", y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "mae_boxplot_two_way.png"), dpi=150, bbox_inches="tight"); print("saved mae_boxplot_two_way.png")

# 2. paired with / without, offset-corrected
d = df[df.offset == "far_open"]
on = d[d.model == "Physical, with lateral"].set_index(["flight", "submap", "microhabitat"])
off_ = d[d.model == "Physical, no lateral"].set_index(["flight", "submap", "microhabitat"])
j = on[["MAE"]].join(off_[["MAE"]], rsuffix="_off").dropna().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
for ax, hab in zip(axes, ["open", "shade"]):
    x = j[j.microhabitat == hab]; a, b = x.MAE.values, x.MAE_off.values; n = len(x)
    ax.boxplot([a, b], positions=[1, 2], widths=0.5, showmeans=True, showfliers=False,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=7, zorder=6), medianprops=dict(color="black", lw=1.8))
    jx = rng.uniform(-0.12, 0.12, n)
    for i in range(n):
        ax.plot([1 + jx[i], 2 + jx[i]], [a[i], b[i]], color="#2ca02c" if a[i] < b[i] else "#d62728", alpha=0.4, lw=1.1, zorder=2)
    ax.scatter(1 + jx, a, s=26, color="#7b3fb3", edgecolors="white", lw=0.5, zorder=4)
    ax.scatter(2 + jx, b, s=26, color="#e45756", edgecolors="white", lw=0.5, zorder=4)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["With lateral exchange", "Without lateral exchange"])
    ax.set_ylabel("Per-submap MAE after far-open offset removal (°C)")
    ax.set_title(f"{'Open ground' if hab == 'open' else 'Shaded ground'}  (n={n}; lateral lowers MAE in {(a < b).sum()}/{n})")
    ax.grid(axis="y", ls=":", alpha=0.5); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Lateral heat exchange on vs off, paired per submap (green = lateral helps, red = lateral hurts)", fontsize=10, y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "mae_paired_with_without.png"), dpi=150, bbox_inches="tight"); print("saved mae_paired_with_without.png")

# 3. transect, PSF-blurred
flights = sorted(df.flight.unique())
def daypart(f):
    h = int(f.split("_")[2][:2]); return "Morning (06-08h)" if h in (6, 7, 8) else ("Evening (17-18h)" if h in (17, 18) else "Midday (11-16h)")
edges = np.array([-2.0, -1.0, -0.5, -0.32, -0.16, 0.0, 0.16, 0.32, 0.5, 1.0, 2.0]); cen = 0.5 * (edges[:-1] + edges[1:])
def rd(p):
    with rs.open(p) as s: return s.read(1).astype(float)
paths = {"Physical, no lateral": lambda fl, sub: os.path.join(ROOT, "predictions", "no_lateral", f"{fl}_{sub}.tif"),
         "Physical, with lateral": lambda fl, sub: os.path.join(ROOT, "predictions", "with_lateral", f"{fl}_{sub}.tif")}
acc = {}
for fl in flights:
    dp = daypart(fl)
    for sub in range(1, 6):
        try:
            sh = rd(f"{RAW}/{fl}/shade_{sub}.tif") > 0.5; ir = rd(f"{RAW}/{fl}/IR_{sub}.tif")
            pr = {k: rd(p(fl, sub)) for k, p in paths.items()}
        except Exception: continue
        for k in pr:
            if np.nanmean(pr[k]) > 150: pr[k] -= 273.15
            pr[k] = ndimage.gaussian_filter(pr[k], 2.5)
        if sh.sum() < 200 or (~sh).sum() < 200: continue
        sd = np.where(sh, -ndimage.distance_transform_edt(sh), ndimage.distance_transform_edt(~sh)) * 0.1556
        ok = np.isfinite(ir) & np.all([np.isfinite(p) for p in pr.values()], axis=0); far = ok & ~sh & (sd > 2)
        if far.sum() < 100: continue
        ser = {"Observed (drone IR)": ir, **pr}; ref = {k: v[far].mean() for k, v in ser.items()}
        for b in range(len(cen)):
            m = ok & (sd > edges[b]) & (sd <= edges[b + 1]); n = m.sum()
            if n == 0: continue
            for k, v in ser.items():
                s0, n0 = acc.get((dp, k, b), (0.0, 0)); acc[(dp, k, b)] = (s0 + (v[m] - ref[k]).sum(), n0 + n)
t = pd.DataFrame([dict(daypart=dp, series=k, dist=cen[b], anomaly=s / n, n=n) for (dp, k, b), (s, n) in acc.items()])
t.to_csv(os.path.join(ROOT, "errors", "shade_edge_transect_blur2.5px.csv"), index=False)
styles = {"Observed (drone IR)": ("black", 2.4), **{k: (colors[k], 1.5) for k in order}}
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
for ax, dp in zip(axes, ["Midday (11-16h)", "Morning (06-08h)", "Evening (17-18h)"]):
    sub = t[t.daypart == dp]
    for k, (c, lw) in styles.items():
        s = sub[sub.series == k].sort_values("dist")
        if s.empty: continue
        ax.plot(s.dist, s.anomaly, marker="o", ms=3.5, lw=lw, color=c, label=k, zorder=5 if k.startswith("Obs") else 3)
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.axhline(0, color="k", lw=0.6, alpha=0.5); ax.axvspan(-2.1, 0, color="0.92", zorder=0)
    ax.set_title(dp); ax.set_xlabel("Signed distance to shade edge (m)"); ax.set_xlim(-2.1, 2.1); ax.grid(ls=":", alpha=0.5)
axes[0].set_ylabel("Temperature anomaly vs. open ground > 2 m from shade (°C)"); axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Composite transect across shade edges, all 10 flights; model maps blurred with the 2.5 px camera PSF", y=1.01)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "shade_edge_transect_blur2.5px.png"), dpi=150, bbox_inches="tight"); print("saved shade_edge_transect_blur2.5px.png")
