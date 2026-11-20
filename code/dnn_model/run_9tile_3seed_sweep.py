import os
import sys
import time
import subprocess
import json
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from evaluate_on_test_blocks import evaluate_reanchored_models

SIZES = [1, 5, 9, 15, 21, 31, 47, 63, 81]
SEEDS = [0, 1, 2]
LOSS_TYPE = 'l1_50_50'
EPOCHS = 200
PATIENCE = 30
LR = 3e-5
MAX_CONCURRENT_JOBS = 2

def main():
    print("=" * 85, flush=True)
    print("9-TILE SPATIAL SWEEP ACROSS 3 SEEDS (UNNORMALIZED L1 50/50)")
    print(f"Sizes: {SIZES}")
    print(f"Seeds: {SEEDS}")
    print(f"Loss: {LOSS_TYPE} | Max Epochs: {EPOCHS} | Patience: {PATIENCE} | LR: {LR}")
    print(f"Concurrency: {MAX_CONCURRENT_JOBS} parallel workers on GPU")
    print("=" * 85, flush=True)

    py_exe = sys.executable
    trainer_script = os.path.join(_current_dir, 'trainer.py')
    repo_root = os.path.dirname(os.path.dirname(_current_dir))
    models_dir = os.path.join(repo_root, 'models')
    results_dir = os.path.join(repo_root, 'results', 'dnn_model')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Build job queue, checking for existing checkpoints
    all_jobs = []
    skipped_jobs = []

    for s in SIZES:
        for seed in SEEDS:
            ckpt_name = f"best_reanchored_size_{s}_{LOSS_TYPE}_seed_{seed}.pth"
            ckpt_path = os.path.join(models_dir, ckpt_name)
            if os.path.exists(ckpt_path):
                skipped_jobs.append((s, seed))
            else:
                all_jobs.append((s, seed))

    print(f"\nTotal runs required: {len(SIZES) * len(SEEDS)} ({len(SIZES)} sizes x {len(SEEDS)} seeds)")
    print(f"Already completed (skipping): {len(skipped_jobs)} {skipped_jobs}")
    print(f"Remaining jobs to train: {len(all_jobs)}")

    # 2. Worker Queue loop (keeping MAX_CONCURRENT_JOBS running)
    active_processes = {}  # (s, seed): (popen_obj, file_obj, start_time)
    t0_sweep = time.time()
    job_idx = 0

    while job_idx < len(all_jobs) or len(active_processes) > 0:
        # Check running processes
        finished_jobs = []
        for (s, seed), (proc, f_out, t_start) in active_processes.items():
            ret = proc.poll()
            if ret is not None:
                finished_jobs.append(((s, seed), ret, time.time() - t_start, f_out))

        for (s, seed), ret, duration, f_out in finished_jobs:
            f_out.close()
            del active_processes[(s, seed)]
            status_str = "SUCCESS" if ret == 0 else f"FAILED (code {ret})"
            print(f"[{time.time() - t0_sweep:.0f}s] Finished Size {s} Seed {seed} in {duration/60:.1f} min -> {status_str} | Remaining in queue: {len(all_jobs) - job_idx}", flush=True)

        # Launch new jobs if under concurrency limit
        while len(active_processes) < MAX_CONCURRENT_JOBS and job_idx < len(all_jobs):
            s, seed = all_jobs[job_idx]
            job_idx += 1

            log_file = os.path.join(results_dir, f"run_log_size_{s}_{LOSS_TYPE}_seed_{seed}.txt")
            f_out = open(log_file, 'w')
            cmd = [
                py_exe, trainer_script,
                '--size', str(s),
                '--loss_type', LOSS_TYPE,
                '--epochs', str(EPOCHS),
                '--patience', str(PATIENCE),
                '--lr', str(LR),
                '--seed', str(seed)
            ]
            p = subprocess.Popen(cmd, stdout=f_out, stderr=subprocess.STDOUT, text=True)
            active_processes[(s, seed)] = (p, f_out, time.time())
            print(f"[{time.time() - t0_sweep:.0f}s] Launched Size {s}x{s} (Seed {seed}) -> Log: {log_file} (Active jobs: {len(active_processes)})", flush=True)

        time.sleep(10)

    total_sweep_time = time.time() - t0_sweep
    print(f"\nAll training completed in {total_sweep_time/3600:.2f} hours ({total_sweep_time/60:.1f} min)!\n", flush=True)

    # 3. Evaluate on held-out test blocks
    print("=" * 85, flush=True)
    print("EVALUATING ALL TRAINED MODELS ON HELD-OUT TEST BLOCKS (118 BLOCKS, 50 SUBMAPS)")
    print("=" * 85, flush=True)

    summary_df, submap_df = evaluate_reanchored_models(models_dir=models_dir, results_dir=results_dir)

    # 4. Filter for l1_50_50 and compute 3-seed scaling statistics
    df_l1 = summary_df[summary_df['loss_type'] == LOSS_TYPE].copy()
    df_l1['spatial_size'] = df_l1['spatial_size'].astype(int)

    scaling_stats = []
    for s in SIZES:
        sub_s = df_l1[df_l1['spatial_size'] == s]
        if len(sub_s) == 0:
            continue
        scaling_stats.append({
            'spatial_size': s,
            'n_seeds': len(sub_s),
            'Submap_Shade_RMSE_mean': sub_s['Submap_Avg_RMSE_shade'].mean(),
            'Submap_Shade_RMSE_std': sub_s['Submap_Avg_RMSE_shade'].std() if len(sub_s) > 1 else 0.0,
            'Submap_Open_RMSE_mean': sub_s['Submap_Avg_RMSE_open'].mean(),
            'Submap_Open_RMSE_std': sub_s['Submap_Avg_RMSE_open'].std() if len(sub_s) > 1 else 0.0,
            'Submap_All_RMSE_mean': sub_s['Submap_Avg_RMSE_all'].mean(),
            'Submap_All_RMSE_std': sub_s['Submap_Avg_RMSE_all'].std() if len(sub_s) > 1 else 0.0,
            'Pooled_Shade_RMSE_mean': sub_s['Pooled_RMSE_shade'].mean(),
            'Pooled_Shade_RMSE_std': sub_s['Pooled_RMSE_shade'].std() if len(sub_s) > 1 else 0.0,
            'Shade_MAE_mean': sub_s['MAE_shade'].mean(),
            'Shade_MAE_std': sub_s['MAE_shade'].std() if len(sub_s) > 1 else 0.0,
        })

    scaling_df = pd.DataFrame(scaling_stats)
    scaling_csv = os.path.join(results_dir, 'reanchored_9tile_3seed_scaling_summary.csv')
    scaling_df.to_csv(scaling_csv, index=False)
    print(f"Saved 3-seed scaling summary to {scaling_csv}")

    # 5. Generate Publication-Grade Scaling Curves
    print("\nGenerating 9-Tile Scaling Curves with 3-Seed Error Bands...", flush=True)
    fig_path = os.path.join(results_dir, 'reanchored_9tile_scaling_curves.png')

    fig = plt.figure(figsize=(22, 13), facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.32, wspace=0.22)

    x_sizes = scaling_df['spatial_size'].values
    shade_mean = scaling_df['Submap_Shade_RMSE_mean'].values
    shade_std = scaling_df['Submap_Shade_RMSE_std'].values
    open_mean = scaling_df['Submap_Open_RMSE_mean'].values
    open_std = scaling_df['Submap_Open_RMSE_std'].values
    all_mean = scaling_df['Submap_All_RMSE_mean'].values
    all_std = scaling_df['Submap_All_RMSE_std'].values

    # Panel A: Shade RMSE Scaling Curve
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x_sizes, shade_mean, 'o-', color='#1b7837', lw=2.5, markersize=8, label='Shade Microhabitat RMSE (Mean)', zorder=4)
    ax1.fill_between(x_sizes, shade_mean - shade_std, shade_mean + shade_std, color='#1b7837', alpha=0.22, label='±1 Std Dev (3 Seeds)', zorder=3)

    for x_val, y_val, s_val in zip(x_sizes, shade_mean, shade_std):
        ax1.annotate(f'{y_val:.2f}°C', xy=(x_val, y_val), xytext=(0, 10), textcoords='offset points',
                     ha='center', fontsize=9.5, fontweight='bold', color='#1b7837')

    ax1.set_xticks(SIZES)
    ax1.set_xticklabels([f'{s}x{s}' for s in SIZES], fontsize=10.5, fontweight='bold')
    ax1.set_xlabel('Spatial Tile Footprint (Pixels)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Submap-Averaged Shade RMSE (°C)', fontsize=11, fontweight='bold')
    ax1.set_title('(A) Shaded Ground Microhabitat RMSE vs. Spatial Tile Size (3 Seeds)', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right', framealpha=0.9, fontsize=10.5)

    # Panel B: Open Sun & Overall Scene
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(x_sizes, open_mean, 's-', color='#d95f02', lw=2.2, markersize=7, label='Open Sun Ground (Mean)', zorder=4)
    ax2.fill_between(x_sizes, open_mean - open_std, open_mean + open_std, color='#d95f02', alpha=0.18, zorder=3)

    ax2.plot(x_sizes, all_mean, '^-', color='#7570b3', lw=2.2, markersize=7, label='Full Scene (Mean)', zorder=4)
    ax2.fill_between(x_sizes, all_mean - all_std, all_mean + all_std, color='#7570b3', alpha=0.18, zorder=3)

    ax2.set_xticks(SIZES)
    ax2.set_xticklabels([f'{s}x{s}' for s in SIZES], fontsize=10.5, fontweight='bold')
    ax2.set_xlabel('Spatial Tile Footprint (Pixels)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Submap-Averaged RMSE (°C)', fontsize=11, fontweight='bold')
    ax2.set_title('(B) Open Sun and Overall Scene RMSE vs. Spatial Tile Size (3 Seeds)', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right', framealpha=0.9, fontsize=10.5)

    # Panel C: Shade MAE Scaling
    ax3 = fig.add_subplot(gs[1, 0])
    mae_mean = scaling_df['Shade_MAE_mean'].values
    mae_std = scaling_df['Shade_MAE_std'].values
    ax3.plot(x_sizes, mae_mean, 'D-', color='#006837', lw=2.2, markersize=7, label='Shade MAE (Mean)', zorder=4)
    ax3.fill_between(x_sizes, mae_mean - mae_std, mae_mean + mae_std, color='#006837', alpha=0.20, zorder=3)

    for x_val, y_val in zip(x_sizes, mae_mean):
        ax3.annotate(f'{y_val:.2f}°C', xy=(x_val, y_val), xytext=(0, 10), textcoords='offset points',
                     ha='center', fontsize=9.5, fontweight='bold', color='#006837')

    ax3.set_xticks(SIZES)
    ax3.set_xticklabels([f'{s}x{s}' for s in SIZES], fontsize=10.5, fontweight='bold')
    ax3.set_xlabel('Spatial Tile Footprint (Pixels)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Global Shade MAE (°C)', fontsize=11, fontweight='bold')
    ax3.set_title('(C) Shade Mean Absolute Error vs. Spatial Tile Size', fontsize=12, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.legend(loc='upper right', framealpha=0.9, fontsize=10.5)

    # Panel D: Per-Flight Trajectory as Tile Size Expands
    ax4 = fig.add_subplot(gs[1, 1])
    sub_l1_df = submap_df[submap_df['checkpoint'].str.contains(LOSS_TYPE)].copy()
    flights = sorted(list(sub_l1_df['flight'].unique()))

    cmap = plt.get_cmap('tab10')
    for f_idx, fl in enumerate(flights):
        fl_data = sub_l1_df[sub_l1_df['flight'] == fl]
        fl_means = [fl_data[fl_data['spatial_size'] == s]['rmse_shade'].mean() for s in SIZES]
        short_fl = fl.replace('Zeelim_', '')
        ax4.plot(SIZES, fl_means, 'o-', color=cmap(f_idx), lw=1.6, markersize=5.5, label=short_fl, alpha=0.85)

    ax4.set_xticks(SIZES)
    ax4.set_xticklabels([f'{s}' for s in SIZES], fontsize=10.5, fontweight='bold')
    ax4.set_xlabel('Tile Size S', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Mean Shade RMSE (°C)', fontsize=11, fontweight='bold')
    ax4.set_title('(D) Per-Flight Shade Error Trajectory Across Tile Sizes', fontsize=12, fontweight='bold')
    ax4.grid(True, linestyle='--', alpha=0.5)
    ax4.legend(loc='upper right', bbox_to_anchor=(1.28, 1.02), fontsize=9, framealpha=0.9)

    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Generated scaling curves figure: {fig_path}", flush=True)

    print("\n" + "=" * 85)
    print("FINAL 9-TILE SPATIAL SCALING SUMMARY (3 SEEDS MEAN ± STD)")
    print("=" * 85)
    print(scaling_df.to_string(index=False))
    print("=" * 85 + "\n")

if __name__ == '__main__':
    main()
