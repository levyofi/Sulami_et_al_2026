#!/usr/bin/env python3
"""
run_parallel_inference_ablation.py

Master Parallel Orchestrator for Full Tier-1 Inference Ablation on SELF-ANCHORED metrics:
- Spawns parallel workers across spatial sizes on Apple Silicon MPS or CUDA.
- Monitors progress across all workers.
- Aggregates anchored metrics into master CSV files.
- Computes mean +/- std across 3 random seeds.
- Computes Delta RMSE, Delta MAE, and % degradation relative to Baseline.
- Saves results to results/ablation/, data/dnn_evaluation_outputs/, and code/statistical_analysis/data/.
"""

import os
import sys
import time
import glob
import shutil
import subprocess
import argparse
import numpy as np
import pandas as pd

_current_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_current_dir))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

SPATIAL_SIZES = [1, 5, 9, 15, 21, 31, 47, 63, 81]

def main():
    parser = argparse.ArgumentParser(description="Master Parallel Inference Ablation Orchestrator (Anchored)")
    parser.add_argument('--sizes', type=int, nargs='+', default=SPATIAL_SIZES, help="Spatial tile sizes to evaluate")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help="Random seeds to evaluate")
    parser.add_argument('--gpu', type=int, default=0, help="CUDA device index (default: 0)")
    parser.add_argument('--max_concurrent', type=int, default=3, help="Max concurrent processes (default: 3)")
    parser.add_argument('--models_dir', type=str, default=os.path.join(_repo_root, 'models'))
    parser.add_argument('--testset_pkl', type=str, default=os.path.join(_repo_root, 'data', 'cache', 'verified_testset.pkl'))
    parser.add_argument('--test_indices_pkl', type=str, default=os.path.join(_repo_root, 'data', 'cache', 'test_eligible_indices_stride5.pkl'))
    parser.add_argument('--norm_path', type=str, default=os.path.join(_repo_root, 'data', 'metadata', 'normalization_stats.json'))
    args = parser.parse_args()

    python_bin = sys.executable
    scratch_dir = os.path.join(_repo_root, 'results', 'ablation_scratch')
    results_dir = os.path.join(_repo_root, 'results', 'ablation')
    rev_results_dir = os.path.join(_repo_root, 'data', 'dnn_evaluation_outputs')
    stat_data_dir = os.path.join(_repo_root, 'code', 'statistical_analysis', 'data')
    os.makedirs(stat_data_dir, exist_ok=True)
    logs_dir = os.path.join(scratch_dir, 'logs')
    os.makedirs(scratch_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(rev_results_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("=" * 80)
    print("MASTER PARALLEL INFERENCE ABLATION ORCHESTRATOR (SELF-ANCHORED)")
    print(f"Sizes to evaluate: {args.sizes}")
    print(f"Seeds:             {args.seeds}")
    print(f"Python Binary:     {python_bin}")
    print(f"Max Concurrent:    {args.max_concurrent}")
    print("=" * 80, flush=True)

    worker_script = os.path.join(_current_dir, 'run_inference_ablation_worker.py')
    tasks = {}
    pending = list(args.sizes)

    t0_global = time.time()

    def launch_worker(s):
        log_file = os.path.join(logs_dir, f"worker_size_{s}.log")
        seeds_str = " ".join(map(str, args.seeds))
        cmd = (
            [
            python_bin, worker_script,
            "--size", str(s), "--seeds", *map(str, args.seeds),
            "--gpu", str(args.gpu), "--output_dir", scratch_dir,
            "--models_dir", args.models_dir, "--testset_pkl", args.testset_pkl,
            "--test_indices_pkl", args.test_indices_pkl, "--norm_path", args.norm_path
        ]
        )
        print(f"[{time.strftime('%H:%M:%S')}] Launching Worker: Size {s:>2}x{s:<2} -> {log_file}", flush=True)
        f_log = open(log_file, 'w')
        p = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT)
        return p, f_log

    # Initial launch
    while len(tasks) < args.max_concurrent and len(pending) > 0:
        s = pending.pop(0)
        tasks[s] = launch_worker(s)
        time.sleep(1)

    # Monitor tasks
    completed = []
    while len(tasks) > 0:
        time.sleep(3)
        finished_now = []
        for s, (p, f_log) in tasks.items():
            ret = p.poll()
            if ret is not None:
                f_log.close()
                finished_now.append(s)
                status = "SUCCESS" if ret == 0 else f"FAILED (code {ret})"
                print(f"[{time.strftime('%H:%M:%S')}] Worker Size {s:>2}x{s:<2} Finished: {status}", flush=True)
                completed.append(s)

        for s in finished_now:
            del tasks[s]
            if len(pending) > 0:
                next_s = pending.pop(0)
                tasks[next_s] = launch_worker(next_s)

    print("\n" + "=" * 80)
    print(f"ALL WORKERS FINISHED in {time.time() - t0_global:.1f}s! AGGREGATING RESULTS...")
    print("=" * 80, flush=True)

    # Aggregating summary files
    summary_files = glob.glob(os.path.join(scratch_dir, "ablation_summary_size_*.csv"))
    submap_files = glob.glob(os.path.join(scratch_dir, "ablation_submaps_size_*.csv"))

    if not summary_files:
        print("Error: No worker summary files found in scratch directory!")
        return

    df_summary = pd.concat([pd.read_csv(f) for f in summary_files], ignore_index=True)
    df_submaps = pd.concat([pd.read_csv(f) for f in submap_files], ignore_index=True)

    # Sort
    df_summary = df_summary.sort_values(['spatial_size', 'seed', 'condition'])
    df_submaps = df_submaps.sort_values(['spatial_size', 'seed', 'condition', 'flight', 'submap'])

    master_summary_csv = os.path.join(results_dir, "inference_ablation_all_runs.csv")
    master_submaps_csv = os.path.join(results_dir, "inference_ablation_submaps.csv")
    df_summary.to_csv(master_summary_csv, index=False)
    df_submaps.to_csv(master_submaps_csv, index=False)

    # Copy to revision_workspace
    shutil.copy2(master_summary_csv, os.path.join(rev_results_dir, "inference_ablation_all_runs.csv"))
    shutil.copy2(master_submaps_csv, os.path.join(rev_results_dir, "inference_ablation_submaps.csv"))
    shutil.copy2(master_submaps_csv, os.path.join(stat_data_dir, "inference_ablation_submaps.csv"))

    # Aggregate across 3 seeds: Mean +/- Std
    agg_df = df_summary.groupby(['spatial_size', 'condition']).agg({
        'rmse_all': ['mean', 'std'],
        'rmse_shade': ['mean', 'std'],
        'rmse_open': ['mean', 'std'],
        'mae_all': ['mean', 'std'],
        'mae_shade': ['mean', 'std'],
        'mae_open': ['mean', 'std']
    }).reset_index()

    # Flatten column multi-index
    agg_df.columns = [
        '_'.join(col).strip('_') for col in agg_df.columns.values
    ]

    # Compute Delta RMSE and % change relative to Baseline
    importance_records = []
    for s, grp in agg_df.groupby('spatial_size'):
        base_row = grp[grp['condition'] == 'baseline']
        if base_row.empty:
            continue
        base_rmse_all = base_row['rmse_all_mean'].values[0]
        base_rmse_shade = base_row['rmse_shade_mean'].values[0]
        base_rmse_open = base_row['rmse_open_mean'].values[0]

        for _, row in grp.iterrows():
            c = row['condition']
            d_all = row['rmse_all_mean'] - base_rmse_all
            d_shade = row['rmse_shade_mean'] - base_rmse_shade
            d_open = row['rmse_open_mean'] - base_rmse_open

            pct_all = 100.0 * d_all / base_rmse_all if base_rmse_all > 0 else 0.0
            pct_shade = 100.0 * d_shade / base_rmse_shade if base_rmse_shade > 0 else 0.0
            pct_open = 100.0 * d_open / base_rmse_open if base_rmse_open > 0 else 0.0

            importance_records.append({
                'spatial_size': s,
                'condition': c,
                'rmse_all_mean': round(row['rmse_all_mean'], 4),
                'rmse_all_std': round(row['rmse_all_std'], 4),
                'rmse_shade_mean': round(row['rmse_shade_mean'], 4),
                'rmse_shade_std': round(row['rmse_shade_std'], 4),
                'rmse_open_mean': round(row['rmse_open_mean'], 4),
                'rmse_open_std': round(row['rmse_open_std'], 4),
                'delta_rmse_all': round(d_all, 4),
                'delta_rmse_shade': round(d_shade, 4),
                'delta_rmse_open': round(d_open, 4),
                'pct_change_all': round(pct_all, 2),
                'pct_change_shade': round(pct_shade, 2),
                'pct_change_open': round(pct_open, 2)
            })

    importance_df = pd.DataFrame(importance_records)
    importance_csv = os.path.join(results_dir, "inference_ablation_scaling_summary.csv")
    importance_df.to_csv(importance_csv, index=False)
    shutil.copy2(importance_csv, os.path.join(rev_results_dir, "inference_ablation_scaling_summary.csv"))
    print(f"Saved master scaling summary to {importance_csv}")

    # Print summary table for Size 1 and Size 81
    print("\n" + "=" * 80)
    print("ANCHORED ABLATION RESULTS SUMMARY: SIZE 1x1 vs. SIZE 81x81")
    print("=" * 80)
    for target_s in [1, 81]:
        sub = importance_df[importance_df['spatial_size'] == target_s]
        if not sub.empty:
            print(f"\n--- Spatial Tile Size {target_s}x{target_s} ---")
            print(f"{'Condition':<20} | {'Anch RMSE All':<14} | {'Delta All':<10} | {'% All':<8} | {'Shade RMSE':<14} | {'% Shade':<8}")
            print("-" * 84)
            for _, r in sub.iterrows():
                print(f"{r['condition']:<20} | {r['rmse_all_mean']:.4f}±{r['rmse_all_std']:.4f} | {r['delta_rmse_all']:+8.4f} | {r['pct_change_all']:+6.2f}% | {r['rmse_shade_mean']:.4f}±{r['rmse_shade_std']:.4f} | {r['pct_change_shade']:+6.2f}%")

    print("\n" + "=" * 80)
    print("Anchored Inference Ablation Completed Successfully!")
    print("=" * 80)

if __name__ == '__main__':
    main()
