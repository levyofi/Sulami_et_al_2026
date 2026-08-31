import os
import sys
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Configuration
python_bin = "/home/ofir/.local/share/mamba/envs/microclimate_cuda13/bin/python"
spatial_sizes = [5, 9, 15, 21, 31, 47, 63, 81]
os.makedirs('plots', exist_ok=True)

print("=== STARTING MODEL TEST EVALUATION ACROSS ALL 8 SPATIAL SCALES ===")

# 2. Run model_tester.py for each spatial size
for size in spatial_sizes:
    csv_file = f"error_maps_model_size_{size}.csv"
    if os.path.exists(csv_file) and os.path.getsize(csv_file) > 100:
        print(f"Skipping prediction for size {size}x{size} (CSV already exists: {csv_file})")
        continue
    
    print(f"\n--- Running Test Set Evaluation for Tile Size {size}x{size} ---")
    cmd = f"CUDA_VISIBLE_DEVICES=0 {python_bin} code/model_tester.py --size {size}"
    res = subprocess.run(cmd, shell=True, executable="/bin/bash")
    if res.returncode != 0:
        print(f"Warning: model_tester exited with code {res.returncode} for size {size}")

print("\n=== AGGREGATING TEST RESULTS & GENERATING PERFORMANCE PLOTS ===")

# 3. Aggregate all results
records = []
for size in spatial_sizes:
    csv_file = f"error_maps_model_size_{size}.csv"
    if not os.path.exists(csv_file):
        print(f"Warning: {csv_file} not found. Skipping size {size}.")
        continue
    
    df = pd.read_csv(csv_file)
    for hab in ['all', 'shade', 'open']:
        sub_df = df[df['microhabitat'] == hab]
        if len(sub_df) == 0:
            continue
        mae_mean = sub_df['MAE'].mean()
        mse_mean = sub_df['MSE'].mean()
        rmse_mean = np.sqrt(mse_mean)
        me_mean = sub_df['ME'].mean()
        
        records.append({
            'Spatial_Size': size,
            'Microhabitat': hab,
            'MAE': mae_mean,
            'MSE': mse_mean,
            'RMSE': rmse_mean,
            'ME': me_mean
        })

summary_df = pd.DataFrame(records)
if summary_df.empty:
    print("Error: No test results were collected!")
    sys.exit(1)

summary_df.to_csv('plots/test_metrics_summary.csv', index=False)
print("Saved aggregated summary to 'plots/test_metrics_summary.csv'")

# 4. Publication-quality Plotting
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# Figure 1: Test MAE & RMSE vs Spatial Scale
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

colors = {'all': '#2b5c8f', 'shade': '#2ca02c', 'open': '#d62728'}
markers = {'all': 'o', 'shade': 's', 'open': '^'}

for hab in ['all', 'shade', 'open']:
    hab_df = summary_df[summary_df['Microhabitat'] == hab].sort_values('Spatial_Size')
    if not hab_df.empty:
        ax1.plot(hab_df['Spatial_Size'], hab_df['MAE'], marker=markers[hab], label=f'{hab.capitalize()} Microhabitat', color=colors[hab], linewidth=2.2, markersize=8)
        ax2.plot(hab_df['Spatial_Size'], hab_df['RMSE'], marker=markers[hab], label=f'{hab.capitalize()} Microhabitat', color=colors[hab], linewidth=2.2, markersize=8)

ax1.set_title("Test Set Mean Absolute Error (MAE) vs. Tile Size", fontsize=13, fontweight='bold', pad=10)
ax1.set_xlabel("Spatial Tile Size (Pixels)", fontsize=11, fontweight='bold')
ax1.set_ylabel("MAE (°C)", fontsize=11, fontweight='bold')
ax1.set_xticks(spatial_sizes)
ax1.grid(True, linestyle=':', alpha=0.7)
ax1.legend(fontsize=10, loc='best')

ax2.set_title("Test Set Root Mean Square Error (RMSE) vs. Tile Size", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("Spatial Tile Size (Pixels)", fontsize=11, fontweight='bold')
ax2.set_ylabel("RMSE (°C)", fontsize=11, fontweight='bold')
ax2.set_xticks(spatial_sizes)
ax2.grid(True, linestyle=':', alpha=0.7)
ax2.legend(fontsize=10, loc='best')

fig.tight_layout()
fig.savefig('plots/test_mae_rmse_across_scales.png', dpi=300)
plt.close(fig)

# Figure 2: Grouped Bar Chart of MAE by Microhabitat
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(spatial_sizes))
width = 0.25

all_mae = [summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='all')]['MAE'].values[0] if len(summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='all')]) > 0 else 0 for s in spatial_sizes]
shade_mae = [summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='shade')]['MAE'].values[0] if len(summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='shade')]) > 0 else 0 for s in spatial_sizes]
open_mae = [summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='open')]['MAE'].values[0] if len(summary_df[(summary_df['Spatial_Size']==s) & (summary_df['Microhabitat']=='open')]) > 0 else 0 for s in spatial_sizes]

rects1 = ax.bar(x - width, all_mae, width, label='All Pixels', color='#2b5c8f', edgecolor='black', linewidth=0.5)
rects2 = ax.bar(x, shade_mae, width, label='Shade Pixels', color='#2ca02c', edgecolor='black', linewidth=0.5)
rects3 = ax.bar(x + width, open_mae, width, label='Open Pixels', color='#d62728', edgecolor='black', linewidth=0.5)

ax.set_title("Comparative Test Set MAE Across Spatial Scales & Microhabitats", fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel("Spatial Tile Size (Pixels)", fontsize=12, fontweight='bold')
ax.set_ylabel("Mean Absolute Error (°C)", fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f"{s}x{s}" for s in spatial_sizes], fontsize=10)
ax.legend(fontsize=11)
ax.grid(True, axis='y', linestyle=':', alpha=0.7)

fig.tight_layout()
fig.savefig('plots/test_microhabitat_comparison.png', dpi=300)
plt.close(fig)

print("\n--- ALL TEST PLOTS & METRICS SUCCESSFULLY GENERATED IN 'plots/' ---")
