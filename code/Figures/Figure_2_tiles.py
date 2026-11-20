"""Demonstrates the multi-scale centered input tiles (9x9 to 63x63 px at 0.15 m/px).
Usage: python code/figures/Figure_2_tiles.py [--input data/submaps_cropped/Zeelim_23.9.19_1510/IR_2.tif] [--out figures/Figure_2_tiles_reproduced.png]
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rs

_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_here))


def find_valid_crop(data, crop_size):
    rows, cols = data.shape
    for i in range(0, rows - crop_size + 1, 8):
        for j in range(0, cols - crop_size + 1, 8):
            crop = data[i:i + crop_size, j:j + crop_size]
            if np.isfinite(crop).all() and (crop > -50).all():
                return crop
    return None


def main():
    parser = argparse.ArgumentParser(description="Plot multi-scale centered crop tiles from a sample thermal map.")
    parser.add_argument("--input", default=os.path.join(_repo_root, "data", "submaps_cropped", "Zeelim_23.9.19_1510", "IR_2.tif"))
    parser.add_argument("--out", default=os.path.join(_repo_root, "figures", "Figure_2_tiles_reproduced.png"))
    args = parser.parse_args()

    if args.input.endswith(".npy"):
        ground_temps = np.load(args.input).astype(np.float32)
    else:
        with rs.open(args.input) as src:
            ground_temps = src.read(1).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                ground_temps[ground_temps == nodata] = np.nan

    base_crop_size = 63
    crop_sizes = [63, 47, 31, 21, 15, 9]
    pixel_size_cm = 15

    initial_crop = find_valid_crop(ground_temps, base_crop_size)
    if initial_crop is None:
        raise RuntimeError(f"No valid 63x63 finite crop found in {args.input}")

    cx, cy = base_crop_size // 2, base_crop_size // 2
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    vmin, vmax = float(np.nanmin(initial_crop)), float(np.nanmax(initial_crop))
    axes = axes.flatten()

    for ax, size in zip(axes, crop_sizes):
        half = size // 2
        crop = initial_crop[cx - half:cx + half + 1, cy - half:cy + half + 1]
        real_size_m = size * pixel_size_cm / 100.0
        img = ax.imshow(crop, cmap="jet", interpolation="nearest", vmin=vmin, vmax=vmax)
        for x in range(size + 1):
            ax.axhline(x - 0.5, color="black", linewidth=0.4)
            ax.axvline(x - 0.5, color="black", linewidth=0.4)
        ax.set_title(f"{size}x{size} px ({real_size_m:.2f} m)", fontsize=18)
        ax.axis("off")

    cbar = fig.colorbar(img, ax=axes, orientation="vertical", fraction=0.07, pad=0.1)
    cbar.set_label("Ground Temperature (C)", fontsize=18)
    cbar.ax.tick_params(labelsize=15)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
