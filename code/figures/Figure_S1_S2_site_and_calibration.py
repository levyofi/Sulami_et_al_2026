#!/usr/bin/env python3
"""Generate Supplementary Figures S1 (representative RGB orthophoto submap)
and S2 (drone thermal calibration against concurrent weather-station bare-sand
ground temperature across all 33 flights).

Usage:
    python code/figures/Figure_S1_S2_site_and_calibration.py
    python code/figures/Figure_S1_S2_site_and_calibration.py --rgb path/to/rgb.tif --meta data/desert_maps.csv --out_dir figures
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import rasterio
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))


def make_fig_s1(rgb_path: str, out_dir: str) -> str:
    """Plot Supplementary Fig. S1: representative RGB orthophoto submap with scale bar and north arrow."""
    with rasterio.open(rgb_path) as src:
        rgb = np.transpose(src.read([1, 2, 3]), (1, 2, 0)) / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
        b = src.bounds
        w_m = b.right - b.left
        h_m = b.top - b.bottom

    fig, ax = plt.subplots(figsize=(6.8, 6.4), dpi=300, facecolor="white")
    ax.imshow(rgb, extent=[0.0, w_m, 0.0, h_m], origin="upper")
    ax.set_xlabel("Relative Easting (m)", fontsize=11, labelpad=6)
    ax.set_ylabel("Relative Northing (m)", fontsize=11, labelpad=6)
    ax.tick_params(labelsize=9.5)

    # 30 m scale bar in bottom-left
    bar_x0, bar_y0, bar_len, bar_h = 10.0, 10.0, 30.0, 2.4
    bg = patches.FancyBboxPatch(
        (bar_x0 - 3.0, bar_y0 - 3.0),
        bar_len + 6.0,
        11.5,
        boxstyle="round,pad=0.6",
        fc="white",
        ec="#222222",
        lw=0.8,
        alpha=0.88,
        zorder=5,
    )
    ax.add_patch(bg)
    rect = patches.Rectangle(
        (bar_x0, bar_y0), bar_len, bar_h, fc="#111111", ec="#111111", lw=0.6, zorder=6
    )
    ax.add_patch(rect)
    ax.text(
        bar_x0 + bar_len / 2.0,
        bar_y0 + bar_h + 2.0,
        "30 m",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
        zorder=7,
    )

    # North arrow in top-right
    na_x, na_y = w_m - 12.0, h_m - 20.0
    na_bg = patches.FancyBboxPatch(
        (na_x - 6.0, na_y - 4.0),
        12.0,
        18.5,
        boxstyle="round,pad=0.5",
        fc="white",
        ec="#222222",
        lw=0.8,
        alpha=0.88,
        zorder=5,
    )
    ax.add_patch(na_bg)
    ax.annotate(
        "N",
        xy=(na_x, na_y + 11.5),
        xytext=(na_x, na_y - 1.5),
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#111111", mutation_scale=13),
        zorder=7,
    )

    fig.tight_layout()
    out_path = os.path.join(out_dir, "Figure_S1_rgb_submap.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path} ({w_m:.1f} x {h_m:.1f} m)")
    return out_path


def make_fig_s2(meta_csv: str, out_dir: str) -> str:
    """Plot Supplementary Fig. S2: (a) raw drone vs station temperature and (b) calibration offset."""
    df = pd.read_csv(meta_csv)
    train = df[df["train"] == 1]
    test = df[df["test"] == 1]

    x_all = df["mean_station"].to_numpy(dtype=float)
    y_raw = df["mean_flight"].to_numpy(dtype=float)
    y_off = df["Diff st-flight"].to_numpy(dtype=float)

    reg_raw = stats.linregress(x_all, y_raw)
    reg_off = stats.linregress(x_all, y_off)
    r2_raw = reg_raw.rvalue ** 2
    mean_off = float(np.mean(y_off))
    sd_off = float(np.std(y_off, ddof=1))

    print(
        f"Fig. S2 stats (n={len(df)}): "
        f"raw slope={reg_raw.slope:.2f} +/- {reg_raw.stderr:.2f}, "
        f"intercept={reg_raw.intercept:.2f} C, R2={r2_raw:.2f}, p={reg_raw.pvalue:.3e} | "
        f"offset mean={mean_off:+.2f} +/- {sd_off:.2f} C (range {y_off.min():.1f} to {y_off.max():+.1f} C), "
        f"offset slope={reg_off.slope:.3f}, p={reg_off.pvalue:.2f}"
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=300, facecolor="white")
    x_line = np.linspace(18.0, 53.0, 200)

    # Panel (a): Uncalibrated flight-mean drone temperature vs. station ground temperature
    ax_a.plot(x_line, x_line, color="#777777", linestyle="--", linewidth=1.15, zorder=1)
    ax_a.plot(
        x_line,
        reg_raw.intercept + reg_raw.slope * x_line,
        color="#111111",
        linestyle="-",
        linewidth=1.35,
        zorder=2,
    )
    ax_a.scatter(
        train["mean_station"],
        train["mean_flight"],
        s=75,
        color="#1f77b4",
        edgecolors="white",
        linewidth=0.75,
        alpha=0.92,
        zorder=3,
    )
    ax_a.scatter(
        test["mean_station"],
        test["mean_flight"],
        s=90,
        marker="^",
        color="#d95f02",
        edgecolors="white",
        linewidth=0.75,
        alpha=0.96,
        zorder=4,
    )
    p_str_a = r"$p < 0.001$" if reg_raw.pvalue < 0.001 else rf"$p = {reg_raw.pvalue:.3f}$"
    ax_a.text(
        0.04,
        0.94,
        f"Slope = {reg_raw.slope:.2f} \u00b1 {reg_raw.stderr:.2f}\n"
        rf"$R^2 = {r2_raw:.2f}$, {p_str_a}",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=9.8,
        color="#111111",
    )
    ax_a.set_title("(a)", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax_a.set_xlabel("Weather station ground temperature (°C)", fontsize=10.5, labelpad=6)
    ax_a.set_ylabel("Uncalibrated mean drone temperature (°C)", fontsize=10.5, labelpad=6)
    ax_a.set_xlim(18.0, 53.0)
    ax_a.set_ylim(15.0, 53.0)
    ax_a.tick_params(labelsize=9.5)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel (b): Per-flight calibration offset (station - drone) vs. station ground temperature
    ax_b.axhline(0.0, color="#666666", linestyle="--", linewidth=1.1, zorder=1)
    ax_b.scatter(
        train["mean_station"],
        train["Diff st-flight"],
        s=75,
        color="#1f77b4",
        edgecolors="white",
        linewidth=0.75,
        alpha=0.92,
        zorder=3,
    )
    ax_b.scatter(
        test["mean_station"],
        test["Diff st-flight"],
        s=90,
        marker="^",
        color="#d95f02",
        edgecolors="white",
        linewidth=0.75,
        alpha=0.96,
        zorder=4,
    )
    ax_b.text(
        0.04,
        0.06,
        f"Mean offset = {mean_off:+.2f} \u00b1 {sd_off:.2f} °C\n"
        rf"Slope = {reg_off.slope:.3f}, $p = {reg_off.pvalue:.2f}$",
        transform=ax_b.transAxes,
        va="bottom",
        ha="left",
        fontsize=9.8,
        color="#111111",
    )
    ax_b.set_title("(b)", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax_b.set_xlabel("Weather station ground temperature (°C)", fontsize=10.5, labelpad=6)
    ax_b.set_ylabel("Calibration offset: station \u2212 drone (°C)", fontsize=10.5, labelpad=6)
    ax_b.set_xlim(18.0, 53.0)
    ax_b.set_ylim(-7.0, 6.5)
    ax_b.tick_params(labelsize=9.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Shared top legend
    handles = [
        Line2D([0], [0], color="#777777", linestyle="--", linewidth=1.2, label="1:1 line"),
        Line2D([0], [0], color="#111111", linestyle="-", linewidth=1.35, label="Linear fit"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#1f77b4",
            markersize=8.5,
            label=f"Training flights (n = {len(train)})",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            markerfacecolor="#d95f02",
            markersize=8.5,
            label=f"Held-out test flights (n = {len(test)})",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=False,
        fontsize=10.0,
        handletextpad=0.5,
        columnspacing=1.4,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path = os.path.join(out_dir, "Figure_S2_station_offset.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce Supplementary Figures S1 (RGB submap) and S2 (thermal calibration)."
    )
    parser.add_argument(
        "--rgb",
        default=os.path.join(_REPO_ROOT, "data", "sample_rgb", "Zeelim_23.9.19_1410_submap5_rgb.tif"),
        help="Path to the RGB GeoTIFF submap for Fig. S1.",
    )
    parser.add_argument(
        "--meta",
        default=os.path.join(_REPO_ROOT, "data", "desert_maps.csv"),
        help="Path to desert_maps.csv flight calibration metadata for Fig. S2.",
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(_REPO_ROOT, "figures"),
        help="Output directory for generated PNGs.",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    make_fig_s1(args.rgb, args.out_dir)
    make_fig_s2(args.meta, args.out_dir)


if __name__ == "__main__":
    main()
