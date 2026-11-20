import os
import sys
import pickle
import json
import time
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import argparse
_current_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_current_dir))
DEFAULT_MODELS_DIR = os.path.join(_repo_root, 'models')
DEFAULT_RESULTS_DIR = os.path.join(_repo_root, 'results', 'dnn_model')
DEFAULT_TESTSET_PKL = os.path.join(_repo_root, 'data', 'cache', 'verified_testset.pkl')
DEFAULT_TEST_INDICES_PKL = os.path.join(_repo_root, 'data', 'cache', 'test_eligible_indices_stride5.pkl')
DEFAULT_NORM_PATH = os.path.join(_repo_root, 'data', 'metadata', 'normalization_stats.json')

if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from model import build_fullres_model

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def evaluate_reanchored_models(models_dir=DEFAULT_MODELS_DIR, results_dir=DEFAULT_RESULTS_DIR,
                               testset_pkl=DEFAULT_TESTSET_PKL, test_indices_pkl=DEFAULT_TEST_INDICES_PKL,
                               norm_path=DEFAULT_NORM_PATH):
    os.makedirs(results_dir, exist_ok=True)
    TESTSET_PKL = testset_pkl
    TEST_INDICES_PKL = test_indices_pkl
    NORM_PATH = norm_path
    print(f"Loading normalization statistics from {NORM_PATH}...", flush=True)
    with open(NORM_PATH, 'r') as f:
        norm_stats = json.load(f)
    maps_mean = torch.tensor(norm_stats['maps_mean'], dtype=torch.float32, device=device).view(1, 5, 1, 1)
    maps_std = torch.tensor(norm_stats['maps_std'], dtype=torch.float32, device=device).view(1, 5, 1, 1)
    met_mean = torch.tensor(norm_stats['met_mean'], dtype=torch.float32, device=device).view(1, 8)
    met_std = torch.tensor(norm_stats['met_std'], dtype=torch.float32, device=device).view(1, 8)

    print(f"Loading test dataset from {TESTSET_PKL}...", flush=True)
    class DummyDataset: pass
    class CustomUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name == 'Dataset': return DummyDataset
            return super().find_class(module, name)

    with open(TESTSET_PKL, 'rb') as f:
        ts = CustomUnpickler(f).load()

    # Precompute open sand references for all 50 test submaps
    test_open_sand_refs = []
    test_maps_list = []
    test_mets_list = []

    ts_data = ts['data'] if isinstance(ts, dict) else ts.data
    for idx, item in enumerate(ts_data):
        raw_m = item[0].to(torch.float32).unsqueeze(0).to(device)
        norm_m = (raw_m - maps_mean) / maps_std
        test_maps_list.append(norm_m.squeeze(0))

        raw_met = item[1].to(torch.float32).unsqueeze(0).to(device)
        norm_met = (raw_met - met_mean) / met_std
        test_mets_list.append(norm_met.squeeze(0))

        # Re-anchoring reference
        ir = item[2][0] if item[2].dim() == 3 else item[2]
        h = item[0][0]
        sh = item[0][1] > 0.5
        valid = torch.isfinite(ir) & (ir > -100.0)
        open_sand = valid & (~sh) & (h < 0.20)
        if open_sand.sum() < 50: open_sand = valid & (~sh)
        if open_sand.sum() < 10: open_sand = valid
        test_open_sand_refs.append(float(ir[open_sand].mean().item()))

    test_maps = torch.stack(test_maps_list, dim=0)
    test_mets = torch.stack(test_mets_list, dim=0)
    print(f"Test GPU Bank ready: maps {test_maps.shape} on {device}", flush=True)

    print(f"Loading precomputed test indices from {TEST_INDICES_PKL}...", flush=True)
    with open(TEST_INDICES_PKL, 'rb') as f:
        test_cache = pickle.load(f)

    test_coords = torch.tensor(test_cache['coords'], dtype=torch.long, device=device)
    coords_np = test_cache['coords']
    test_shades = test_cache['shades']
    test_flights = test_cache['flights']
    test_submap_names = test_cache['submap_names']
    n_test = len(test_coords)

    # Re-anchored ground truth targets
    reanchored_targets = []
    for (sub_idx, r, c) in coords_np:
        ir_sub = ts_data[sub_idx][2]
        val = float(ir_sub[0, r, c].item() if ir_sub.dim() == 3 else ir_sub[r, c].item())
        reanchored_targets.append(val - test_open_sand_refs[sub_idx])
    reanchored_targets = np.array(reanchored_targets, dtype=np.float32)

    test_var_all = float(np.mean(reanchored_targets ** 2))
    test_var_shade = float(np.mean(reanchored_targets[test_shades] ** 2))
    test_var_open = float(np.mean(reanchored_targets[~test_shades] ** 2))
    test_mae_null_all = float(np.mean(np.abs(reanchored_targets)))
    test_mae_null_shade = float(np.mean(np.abs(reanchored_targets[test_shades])))
    test_mae_null_open = float(np.mean(np.abs(reanchored_targets[~test_shades])))

    print(f"\nRe-Anchored Test Null References ({n_test:,} pixels, {sum(test_shades):,} shade [{100*sum(test_shades)/n_test:.2f}%]):", flush=True)
    print(f"  MSE Nulls: All={test_var_all:.4f}, Shade={test_var_shade:.4f}, Open={test_var_open:.4f}", flush=True)
    print(f"  MAE Nulls: All={test_mae_null_all:.4f}, Shade={test_mae_null_shade:.4f}, Open={test_mae_null_open:.4f}", flush=True)

    def gather_test_batch(coord_indices, spatial_size=47):
        coords = test_coords[coord_indices]
        B = len(coords)
        sub_idx, ci, cj = coords[:, 0], coords[:, 1], coords[:, 2]

        if spatial_size == 1:
            patches = test_maps[sub_idx, :, ci, cj].unsqueeze(2).unsqueeze(3)
        else:
            half = spatial_size // 2
            offsets = torch.arange(-half, half + 1, device=device)
            rows = ci.unsqueeze(1) + offsets.unsqueeze(0)
            cols = cj.unsqueeze(1) + offsets.unsqueeze(0)
            batch_sub = sub_idx.view(B, 1, 1, 1)
            batch_c = torch.arange(5, device=device).view(1, 5, 1, 1)
            batch_r = rows.view(B, 1, spatial_size, 1)
            batch_w = cols.view(B, 1, 1, spatial_size)
            patches = test_maps[batch_sub, batch_c, batch_r, batch_w]
        mets = test_mets[sub_idx]
        return patches, mets

    ckpts = [f for f in os.listdir(models_dir) if f.startswith('best_reanchored_') and f.endswith('.pth')]
    print(f"\nFound {len(ckpts)} reanchored checkpoints in {models_dir}:", flush=True)
    for c in sorted(ckpts):
        print(f"  {c}", flush=True)

    results_summary = []
    submap_records = []
    batch_size = 4096
    test_steps = int(np.ceil(n_test / batch_size))

    for ckpt_name in sorted(ckpts):
        ckpt_path = os.path.join(models_dir, ckpt_name)
        cp = torch.load(ckpt_path, map_location=device)
        s = cp.get('size', 47)
        loss_t = cp.get('loss_type', 'unknown')
        best_ep = cp.get('epoch', cp.get('best_epoch', -1))

        print(f"\n--- Testing {ckpt_name} (Size {s}x{s}, Loss: {loss_t}, Best Ep: {best_ep}) on {n_test:,} pixels ---", flush=True)

        model = build_fullres_model(spatial_size=s).to(device)
        model.load_state_dict(cp['state_dict'])
        model.eval()

        preds_all = []
        t0 = time.time()
        with torch.no_grad():
            for ts_step in range(test_steps):
                start = ts_step * batch_size
                end = min(start + batch_size, n_test)
                idx_slice = torch.arange(start, end, device=device)
                patches, mets = gather_test_batch(idx_slice, spatial_size=s)
                preds = model(patches, mets)
                preds_all.append(preds.cpu().numpy())

        y_pred = np.concatenate(preds_all)
        print(f"  Inference done in {time.time()-t0:.1f}s", flush=True)

        diff = y_pred - reanchored_targets
        se = diff ** 2
        ae = np.abs(diff)

        # 1. Global Pooled
        mse_all = float(np.mean(se))
        mse_shade = float(np.mean(se[test_shades]))
        mse_open = float(np.mean(se[~test_shades]))

        mae_all = float(np.mean(ae))
        mae_shade = float(np.mean(ae[test_shades]))
        mae_open = float(np.mean(ae[~test_shades]))

        rmse_all = np.sqrt(mse_all)
        rmse_shade = np.sqrt(mse_shade)
        rmse_open = np.sqrt(mse_open)

        l2_skill_all = 1.0 - (mse_all / test_var_all)
        l2_skill_shade = 1.0 - (mse_shade / test_var_shade)
        l2_skill_open = 1.0 - (mse_open / test_var_open)
        l2_skill_bal = 0.5 * (l2_skill_open + l2_skill_shade)

        # 2. Submap-Averaged
        df_eval = pd.DataFrame({
            'flight': test_flights,
            'submap': test_submap_names,
            'se': se,
            'ae': ae,
            'is_shade': test_shades
        })

        sub_all_rmse = df_eval.groupby('submap')['se'].mean().apply(np.sqrt)
        sub_shade_rmse = df_eval[df_eval['is_shade']].groupby('submap')['se'].mean().apply(np.sqrt)
        sub_open_rmse = df_eval[~df_eval['is_shade']].groupby('submap')['se'].mean().apply(np.sqrt)

        submap_avg_rmse_all = float(sub_all_rmse.mean())
        submap_avg_rmse_shade = float(sub_shade_rmse.mean())
        submap_avg_rmse_open = float(sub_open_rmse.mean())

        seed = cp.get('seed', 0)

        for sm, grp in df_eval.groupby('submap'):
            fl = grp['flight'].iloc[0]
            sh_g = grp[grp['is_shade']]
            op_g = grp[~grp['is_shade']]
            submap_records.append({
                'checkpoint': ckpt_name,
                'spatial_size': s,
                'seed': seed,
                'flight': fl,
                'submap': sm,
                'rmse_all': np.sqrt(grp['se'].mean()),
                'rmse_shade': np.sqrt(sh_g['se'].mean()) if len(sh_g)>0 else np.nan,
                'rmse_open': np.sqrt(op_g['se'].mean()) if len(op_g)>0 else np.nan,
                'n_shade': len(sh_g),
                'n_open': len(op_g)
            })

        print(f"  [Global Pooled]    RMSE All: {rmse_all:.4f}°C | Shade: {rmse_shade:.4f}°C | Open: {rmse_open:.4f}°C | Skill: {l2_skill_bal:+.4f}", flush=True)
        print(f"  [Submap-Averaged]  RMSE All: {submap_avg_rmse_all:.4f}°C | Shade: {submap_avg_rmse_shade:.4f}°C | Open: {submap_avg_rmse_open:.4f}°C", flush=True)

        results_summary.append({
            'checkpoint': ckpt_name,
            'spatial_size': s,
            'seed': seed,
            'loss_type': loss_t,
            'best_epoch': best_ep,
            'Pooled_RMSE_all': round(rmse_all, 4),
            'Pooled_RMSE_shade': round(rmse_shade, 4),
            'Pooled_RMSE_open': round(rmse_open, 4),
            'Submap_Avg_RMSE_all': round(submap_avg_rmse_all, 4),
            'Submap_Avg_RMSE_shade': round(submap_avg_rmse_shade, 4),
            'Submap_Avg_RMSE_open': round(submap_avg_rmse_open, 4),
            'MAE_all': round(mae_all, 4),
            'MAE_shade': round(mae_shade, 4),
            'MAE_open': round(mae_open, 4),
            'L2_skill_balanced': round(l2_skill_bal, 4),
            'L2_skill_shade': round(l2_skill_shade, 4),
            'L2_skill_open': round(l2_skill_open, 4)
        })

    summary_df = pd.DataFrame(results_summary)
    summary_df.to_csv(os.path.join(results_dir, 'reanchored_test_evaluation_summary.csv'), index=False)
    
    submap_df = pd.DataFrame(submap_records)
    submap_df.to_csv(os.path.join(results_dir, 'per_submap_rmse_reanchored.csv'), index=False)

    print(f"\nSaved evaluation summary to {os.path.join(results_dir, 'reanchored_test_evaluation_summary.csv')}", flush=True)
    return summary_df, submap_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained CNN checkpoints on held-out test blocks.')
    parser.add_argument('--models_dir', default=DEFAULT_MODELS_DIR)
    parser.add_argument('--results_dir', default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--testset_pkl', default=DEFAULT_TESTSET_PKL)
    parser.add_argument('--test_indices_pkl', default=DEFAULT_TEST_INDICES_PKL)
    parser.add_argument('--norm_path', default=DEFAULT_NORM_PATH)
    args = parser.parse_args()
    evaluate_reanchored_models(
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        testset_pkl=args.testset_pkl,
        test_indices_pkl=args.test_indices_pkl,
        norm_path=args.norm_path,
    )
