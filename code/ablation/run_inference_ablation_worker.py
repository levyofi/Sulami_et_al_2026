#!/usr/bin/env python3
"""
run_inference_ablation_worker.py

Evaluates pre-trained FullResDilatedCNN models for a single spatial tile size
across all 3 seeds and 13 ablation conditions on SELF-ANCHORED metrics:
  1. baseline (unablated)
  2. height (channel 0 permuted)
  3. shade (channel 1 permuted)
  4. real_solar (channel 2 permuted)
  5. skyview (channel 3 permuted)
  6. TGI (channel 4 permuted)
  7. shade_and_solar (channels 1 & 2 permuted)
  8. shade_and_tgi (channels 1 & 4 permuted)
  9. height_and_skyview (channels 0 & 3 permuted)
  10. meteo_zero (weather features set to 0)
  11. no_pooling (spatial mean & max pooled context zeroed out)
  12. no_film (FiLM weather conditioning deactivated)
  13. no_skip (raw center pixel skip zeroed out)

Crucially, all errors (MSE, RMSE, MAE) are calculated using self-anchoring per submap
(subtracting the predicted and true open-ground mean per submap), which isolates
spatial skill from flight-level bulk offsets.
"""

import os
import sys
import time
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import torch

_current_dir = os.path.dirname(os.path.abspath(__file__))
_code_dir = os.path.dirname(_current_dir)
_repo_root = os.path.dirname(_code_dir)
for p in (_current_dir, os.path.join(_code_dir, 'dnn_model')):
    if p not in sys.path:
        sys.path.insert(0, p)

from model import build_fullres_model

class DummyDataset: pass
class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'Dataset': return DummyDataset
        return super().find_class(module, name)


def main():
    parser = argparse.ArgumentParser(description="Inference Ablation Worker for Single Spatial Size")
    parser.add_argument('--size', type=int, required=True, help="Spatial tile size (e.g. 1, 5, 9, ... 81)")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help="List of random seeds to evaluate")
    parser.add_argument('--gpu', type=int, default=0, help="CUDA device ID (default: 0)")
    parser.add_argument('--batch_size', type=int, default=4096, help="Batch size for inference")
    parser.add_argument('--output_dir', type=str, default=None, help="Output directory for CSV metrics")
    parser.add_argument('--models_dir', type=str, default=os.path.join(_repo_root, 'models'))
    parser.add_argument('--testset_pkl', type=str, default=os.path.join(_repo_root, 'data', 'cache', 'verified_testset.pkl'))
    parser.add_argument('--test_indices_pkl', type=str, default=os.path.join(_repo_root, 'data', 'cache', 'test_eligible_indices_stride5.pkl'))
    parser.add_argument('--norm_path', type=str, default=os.path.join(_repo_root, 'data', 'metadata', 'normalization_stats.json'))
    args = parser.parse_args()

    s = args.size
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    output_dir = args.output_dir or os.path.join(_repo_root, 'results', 'ablation_scratch')
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== Starting Anchored Inference Ablation Worker: Size {s}x{s} on {device} ===", flush=True)

    # 1. Load Data and Normalization
    testset_pkl = args.testset_pkl
    test_indices_pkl = args.test_indices_pkl
    norm_path = args.norm_path

    with open(norm_path, 'r') as f:
        norm_stats = json.load(f)
    maps_mean = torch.tensor(norm_stats['maps_mean'], dtype=torch.float32, device=device).view(1, 5, 1, 1)
    maps_std = torch.tensor(norm_stats['maps_std'], dtype=torch.float32, device=device).view(1, 5, 1, 1)
    met_mean = torch.tensor(norm_stats['met_mean'], dtype=torch.float32, device=device).view(1, 8)
    met_std = torch.tensor(norm_stats['met_std'], dtype=torch.float32, device=device).view(1, 8)

    with open(testset_pkl, 'rb') as f:
        ts = CustomUnpickler(f).load()

    test_maps_list, test_mets_list = [], []
    test_open_sand_refs = []
    ts_data = ts['data'] if isinstance(ts, dict) else ts.data
    for idx, item in enumerate(ts_data):
        raw_m = item[0].to(torch.float32).unsqueeze(0).to(device)
        norm_m = (raw_m - maps_mean) / maps_std
        test_maps_list.append(norm_m.squeeze(0))
        raw_met = item[1].to(torch.float32).unsqueeze(0).to(device)
        norm_met = (raw_met - met_mean) / met_std
        test_mets_list.append(norm_met.squeeze(0))
        ir = item[2][0] if item[2].dim() == 3 else item[2]
        h = item[0][0]
        sh = item[0][1] > 0.5
        valid = torch.isfinite(ir) & (ir > -100.0)
        open_sand = valid & (~sh) & (h < 0.20)
        if open_sand.sum() < 50: open_sand = valid & (~sh)
        if open_sand.sum() < 10: open_sand = valid
        test_open_sand_refs.append(float(ir[open_sand].mean().item()))

    test_maps = torch.stack(test_maps_list, dim=0) # (50, 5, 1024, 1024)
    test_mets = torch.stack(test_mets_list, dim=0) # (50, 8)

    with open(test_indices_pkl, 'rb') as f:
        test_cache = pickle.load(f)

    test_coords = torch.tensor(test_cache['coords'], dtype=torch.long, device=device)
    coords_np = test_cache['coords']
    test_shades = np.array(test_cache['shades'], dtype=bool)
    test_flights = test_cache['flights']
    test_submap_names = test_cache['submap_names']
    n_test = len(test_coords)

    reanchored_targets = []
    for (sub_idx, r, c) in coords_np:
        ir_sub = ts_data[sub_idx][2]
        val = float(ir_sub[0, r, c].item() if ir_sub.dim() == 3 else ir_sub[r, c].item())
        reanchored_targets.append(val - test_open_sand_refs[sub_idx])
    reanchored_targets = np.array(reanchored_targets, dtype=np.float32)

    # Open sand mask over eligible test pixels
    raw_heights = (test_maps[:, 0] * maps_std[0, 0, 0, 0] + maps_mean[0, 0, 0, 0])
    px_height = raw_heights[test_coords[:, 0], test_coords[:, 1], test_coords[:, 2]].cpu().numpy()
    test_open_sand_px = (~np.asarray(test_shades, dtype=bool)) & (px_height < 0.20)

    # Adaptive batch size depending on spatial size
    batch_size = args.batch_size
    if s >= 47 and batch_size > 2048:
        batch_size = 2048

    def get_condition_maps(cond_name):
        if cond_name in ['baseline', 'meteo_zero', 'no_pooling', 'no_film', 'no_skip']:
            return test_maps

        maps_eval = test_maps.clone()
        channel_map = {
            'height': [0],
            'shade': [1],
            'real_solar': [2],
            'skyview': [3],
            'TGI': [4],
            'shade_and_solar': [1, 2],
            'shade_and_tgi': [1, 4],
            'height_and_skyview': [0, 3]
        }
        channels = channel_map.get(cond_name, [])
        for ch in channels:
            for s_idx in range(50):
                torch.manual_seed(1000 + ch * 100 + s_idx)
                flat = maps_eval[s_idx, ch].view(-1)
                perm = torch.randperm(flat.numel(), device=device)
                maps_eval[s_idx, ch] = flat[perm].view(1024, 1024)
        return maps_eval

    permuted_conditions = [
        'height',
        'shade',
        'real_solar',
        'skyview',
        'TGI'
    ]

    half = s // 2
    offsets = torch.arange(-half, half + 1, device=device)
    test_steps = int(np.ceil(n_test / batch_size))

    summary_records = []
    submap_records = []

    models_dir = args.models_dir

    for seed in args.seeds:
        ckpt_name = f"best_reanchored_size_{s}_l1_50_50_seed_{seed}.pth"
        ckpt_path = os.path.join(models_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            print(f"Warning: Checkpoint {ckpt_path} not found. Skipping.", flush=True)
            continue

        print(f"\nEvaluating Size {s}x{s} | Seed {seed} ({ckpt_name})...", flush=True)
        cp = torch.load(ckpt_path, map_location=device)
        model = build_fullres_model(spatial_size=s).to(device)
        model.load_state_dict(cp['state_dict'])
        model.eval()

        # ----------------------------------------------------------------------
        # Phase 1: Unpermuted conditions (Baseline, No FiLM, Meteo Zero, No Pooling, No Skip)
        # Computed in a single forward pass over unablated patches for maximum speed.
        # ----------------------------------------------------------------------
        t0_unperm = time.time()
        preds_unperm = {
            'baseline': [],
            'no_film': [],
            'meteo_zero': [],
            'no_pooling': [],
            'no_skip': []
        }

        with torch.no_grad():
            for step in range(test_steps):
                start = step * batch_size
                end = min(start + batch_size, n_test)
                sub_idx = test_coords[start:end, 0]
                ci = test_coords[start:end, 1]
                cj = test_coords[start:end, 2]
                B = len(sub_idx)

                if s == 1:
                    patches = test_maps[sub_idx, :, ci, cj].unsqueeze(2).unsqueeze(3)
                    centre_pixel = patches[:, :, 0, 0]
                else:
                    rows = ci.unsqueeze(1) + offsets.unsqueeze(0)
                    cols = cj.unsqueeze(1) + offsets.unsqueeze(0)
                    batch_sub = sub_idx.view(B, 1, 1, 1)
                    batch_c = torch.arange(5, device=device).view(1, 5, 1, 1)
                    batch_r = rows.view(B, 1, s, 1)
                    batch_w = cols.view(B, 1, 1, s)
                    patches = test_maps[batch_sub, batch_c, batch_r, batch_w]
                    centre_pixel = patches[:, :, half, half]

                mets = test_mets[sub_idx]
                f = model.body(patches)

                # Baseline
                film_out = model.film(mets)
                gamma = 1.0 + torch.tanh(film_out[:, :model.width])
                beta = film_out[:, model.width:]
                f_base = f * gamma[:, :, None, None] + beta[:, :, None, None]
                fc_base = f_base[:, :, 0, 0] if s == 1 else f_base[:, :, half, half]
                f_mean_base = f_base.mean(dim=(2, 3))
                f_max_base = f_base.amax(dim=(2, 3))
                p_base = model.fc_layers(torch.cat([fc_base, f_mean_base, f_max_base, centre_pixel], dim=1)).view(B)
                preds_unperm['baseline'].append(p_base.cpu().numpy())

                # No Film
                fc_nf = f[:, :, 0, 0] if s == 1 else f[:, :, half, half]
                f_mean_nf = f.mean(dim=(2, 3))
                f_max_nf = f.amax(dim=(2, 3))
                p_nf = model.fc_layers(torch.cat([fc_nf, f_mean_nf, f_max_nf, centre_pixel], dim=1)).view(B)
                preds_unperm['no_film'].append(p_nf.cpu().numpy())

                # Meteo Zero
                film_out_z = model.film(torch.zeros_like(mets))
                gamma_z = 1.0 + torch.tanh(film_out_z[:, :model.width])
                beta_z = film_out_z[:, model.width:]
                f_z = f * gamma_z[:, :, None, None] + beta_z[:, :, None, None]
                fc_z = f_z[:, :, 0, 0] if s == 1 else f_z[:, :, half, half]
                f_mean_z = f_z.mean(dim=(2, 3))
                f_max_z = f_z.amax(dim=(2, 3))
                p_z = model.fc_layers(torch.cat([fc_z, f_mean_z, f_max_z, centre_pixel], dim=1)).view(B)
                preds_unperm['meteo_zero'].append(p_z.cpu().numpy())

                # No Pooling
                p_np = model.fc_layers(torch.cat([fc_base, torch.zeros_like(f_mean_base), torch.zeros_like(f_max_base), centre_pixel], dim=1)).view(B)
                preds_unperm['no_pooling'].append(p_np.cpu().numpy())

                # No Skip
                p_ns = model.fc_layers(torch.cat([fc_base, f_mean_base, f_max_base, torch.zeros_like(centre_pixel)], dim=1)).view(B)
                preds_unperm['no_skip'].append(p_ns.cpu().numpy())

        elapsed_unperm = (time.time() - t0_unperm) / 5.0

        for cond_name in ['baseline', 'meteo_zero', 'no_pooling', 'no_film', 'no_skip']:
            y_pred = np.concatenate(preds_unperm[cond_name])

            # Self-anchoring
            _df_a = pd.DataFrame({'submap': test_submap_names, 'pred': y_pred,
                                  'targ': reanchored_targets, 'os': test_open_sand_px})
            _grp_os = _df_a[_df_a['os']].groupby('submap')
            _anchor_p = _df_a['submap'].map(_grp_os['pred'].mean())
            _anchor_t = _df_a['submap'].map(_grp_os['targ'].mean())
            _anchor_p = _anchor_p.fillna(_df_a.groupby('submap')['pred'].transform('mean'))
            _anchor_t = _anchor_t.fillna(_df_a.groupby('submap')['targ'].transform('mean'))
            diff_anch = (y_pred - _anchor_p.values) - (reanchored_targets - _anchor_t.values)
            se_anch = diff_anch ** 2
            ae_anch = np.abs(diff_anch)

            diff_raw = y_pred - reanchored_targets
            se_raw = diff_raw ** 2
            ae_raw = np.abs(diff_raw)

            mse_all = float(np.mean(se_anch))
            mse_shade = float(np.mean(se_anch[test_shades]))
            mse_open = float(np.mean(se_anch[~test_shades]))

            rmse_all = np.sqrt(mse_all)
            rmse_shade = np.sqrt(mse_shade)
            rmse_open = np.sqrt(mse_open)

            mae_all = float(np.mean(ae_anch))
            mae_shade = float(np.mean(ae_anch[test_shades]))
            mae_open = float(np.mean(ae_anch[~test_shades]))

            raw_rmse_all = float(np.sqrt(np.mean(se_raw)))

            summary_records.append({
                'spatial_size': s,
                'seed': seed,
                'condition': cond_name,
                'rmse_all': round(rmse_all, 4),
                'rmse_shade': round(rmse_shade, 4),
                'rmse_open': round(rmse_open, 4),
                'mae_all': round(mae_all, 4),
                'mae_shade': round(mae_shade, 4),
                'mae_open': round(mae_open, 4),
                'raw_rmse_all': round(raw_rmse_all, 4),
                'elapsed_s': round(elapsed_unperm, 2)
            })

            df_eval = pd.DataFrame({
                'flight': test_flights,
                'submap': test_submap_names,
                'se_anch': se_anch,
                'ae_anch': ae_anch,
                'se_raw': se_raw,
                'is_shade': test_shades
            })

            for sm, grp in df_eval.groupby('submap'):
                fl = grp['flight'].iloc[0]
                sh_g = grp[grp['is_shade']]
                op_g = grp[~grp['is_shade']]
                submap_records.append({
                    'spatial_size': s,
                    'seed': seed,
                    'condition': cond_name,
                    'flight': fl,
                    'submap': sm,
                    'rmse_all': round(float(np.sqrt(grp['se_anch'].mean())), 4),
                    'rmse_shade': round(float(np.sqrt(sh_g['se_anch'].mean())), 4) if len(sh_g) > 0 else np.nan,
                    'rmse_open': round(float(np.sqrt(op_g['se_anch'].mean())), 4) if len(op_g) > 0 else np.nan,
                    'mse_all': round(float(grp['se_anch'].mean()), 4),
                    'mse_shade': round(float(sh_g['se_anch'].mean()), 4) if len(sh_g) > 0 else np.nan,
                    'mse_open': round(float(op_g['se_anch'].mean()), 4) if len(op_g) > 0 else np.nan,
                    'mae_all': round(float(grp['ae_anch'].mean()), 4),
                    'mae_shade': round(float(sh_g['ae_anch'].mean()), 4) if len(sh_g) > 0 else np.nan,
                    'mae_open': round(float(op_g['ae_anch'].mean()), 4) if len(op_g) > 0 else np.nan,
                    'raw_rmse_all': round(float(np.sqrt(grp['se_raw'].mean())), 4),
                    'n_shade': len(sh_g),
                    'n_open': len(op_g)
                })

            print(f"  [{cond_name:<18}] Anchored RMSE All: {rmse_all:.4f}°C | Shade: {rmse_shade:.4f}°C | Open: {rmse_open:.4f}°C (Raw: {raw_rmse_all:.4f}°C, {elapsed_unperm:.1f}s)", flush=True)

        # ----------------------------------------------------------------------
        # Phase 2: Permuted conditions (height, shade, real_solar, skyview, TGI, etc.)
        # ----------------------------------------------------------------------
        for cond_name in permuted_conditions:
            maps_tensor = get_condition_maps(cond_name)
            t0 = time.time()
            preds_all = []

            with torch.no_grad():
                for step in range(test_steps):
                    start = step * batch_size
                    end = min(start + batch_size, n_test)
                    sub_idx = test_coords[start:end, 0]
                    ci = test_coords[start:end, 1]
                    cj = test_coords[start:end, 2]
                    B = len(sub_idx)

                    if s == 1:
                        patches = maps_tensor[sub_idx, :, ci, cj].unsqueeze(2).unsqueeze(3)
                        centre_pixel = patches[:, :, 0, 0]
                    else:
                        rows = ci.unsqueeze(1) + offsets.unsqueeze(0)
                        cols = cj.unsqueeze(1) + offsets.unsqueeze(0)
                        batch_sub = sub_idx.view(B, 1, 1, 1)
                        batch_c = torch.arange(5, device=device).view(1, 5, 1, 1)
                        batch_r = rows.view(B, 1, s, 1)
                        batch_w = cols.view(B, 1, 1, s)
                        patches = maps_tensor[batch_sub, batch_c, batch_r, batch_w]
                        centre_pixel = patches[:, :, half, half]

                    mets = test_mets[sub_idx]
                    f = model.body(patches)
                    film_out = model.film(mets)
                    gamma = 1.0 + torch.tanh(film_out[:, :model.width])
                    beta = film_out[:, model.width:]
                    f = f * gamma[:, :, None, None] + beta[:, :, None, None]

                    if s == 1:
                        fc = f[:, :, 0, 0]
                    else:
                        fc = f[:, :, half, half]

                    f_mean = f.mean(dim=(2, 3))
                    f_max = f.amax(dim=(2, 3))

                    head_input = torch.cat([fc, f_mean, f_max, centre_pixel], dim=1)
                    pred = model.fc_layers(head_input).view(B)
                    preds_all.append(pred.cpu().numpy())

            y_pred = np.concatenate(preds_all)
            elapsed = time.time() - t0

            # Self-anchoring
            _df_a = pd.DataFrame({'submap': test_submap_names, 'pred': y_pred,
                                  'targ': reanchored_targets, 'os': test_open_sand_px})
            _grp_os = _df_a[_df_a['os']].groupby('submap')
            _anchor_p = _df_a['submap'].map(_grp_os['pred'].mean())
            _anchor_t = _df_a['submap'].map(_grp_os['targ'].mean())
            _anchor_p = _anchor_p.fillna(_df_a.groupby('submap')['pred'].transform('mean'))
            _anchor_t = _anchor_t.fillna(_df_a.groupby('submap')['targ'].transform('mean'))
            diff_anch = (y_pred - _anchor_p.values) - (reanchored_targets - _anchor_t.values)
            se_anch = diff_anch ** 2
            ae_anch = np.abs(diff_anch)

            diff_raw = y_pred - reanchored_targets
            se_raw = diff_raw ** 2

            mse_all = float(np.mean(se_anch))
            mse_shade = float(np.mean(se_anch[test_shades]))
            mse_open = float(np.mean(se_anch[~test_shades]))

            rmse_all = np.sqrt(mse_all)
            rmse_shade = np.sqrt(mse_shade)
            rmse_open = np.sqrt(mse_open)

            mae_all = float(np.mean(ae_anch))
            mae_shade = float(np.mean(ae_anch[test_shades]))
            mae_open = float(np.mean(ae_anch[~test_shades]))

            raw_rmse_all = float(np.sqrt(np.mean(se_raw)))

            summary_records.append({
                'spatial_size': s,
                'seed': seed,
                'condition': cond_name,
                'rmse_all': round(rmse_all, 4),
                'rmse_shade': round(rmse_shade, 4),
                'rmse_open': round(rmse_open, 4),
                'mae_all': round(mae_all, 4),
                'mae_shade': round(mae_shade, 4),
                'mae_open': round(mae_open, 4),
                'raw_rmse_all': round(raw_rmse_all, 4),
                'elapsed_s': round(elapsed, 2)
            })

            df_eval = pd.DataFrame({
                'flight': test_flights,
                'submap': test_submap_names,
                'se_anch': se_anch,
                'ae_anch': ae_anch,
                'se_raw': se_raw,
                'is_shade': test_shades
            })

            for sm, grp in df_eval.groupby('submap'):
                fl = grp['flight'].iloc[0]
                sh_g = grp[grp['is_shade']]
                op_g = grp[~grp['is_shade']]
                submap_records.append({
                    'spatial_size': s,
                    'seed': seed,
                    'condition': cond_name,
                    'flight': fl,
                    'submap': sm,
                    'rmse_all': round(float(np.sqrt(grp['se_anch'].mean())), 4),
                    'rmse_shade': round(float(np.sqrt(sh_g['se_anch'].mean())), 4) if len(sh_g) > 0 else np.nan,
                    'rmse_open': round(float(np.sqrt(op_g['se_anch'].mean())), 4) if len(op_g) > 0 else np.nan,
                    'mse_all': round(float(grp['se_anch'].mean()), 4),
                    'mse_shade': round(float(sh_g['se_anch'].mean()), 4) if len(sh_g) > 0 else np.nan,
                    'mse_open': round(float(op_g['se_anch'].mean()), 4) if len(op_g) > 0 else np.nan,
                    'mae_all': round(float(grp['ae_anch'].mean()), 4),
                    'mae_shade': round(float(sh_g['ae_anch'].mean()), 4) if len(sh_g) > 0 else np.nan,
                    'mae_open': round(float(op_g['ae_anch'].mean()), 4) if len(op_g) > 0 else np.nan,
                    'raw_rmse_all': round(float(np.sqrt(grp['se_raw'].mean())), 4),
                    'n_shade': len(sh_g),
                    'n_open': len(op_g)
                })

            print(f"  [{cond_name:<18}] Anchored RMSE All: {rmse_all:.4f}°C | Shade: {rmse_shade:.4f}°C | Open: {rmse_open:.4f}°C (Raw: {raw_rmse_all:.4f}°C, {elapsed:.1f}s)", flush=True)
            del maps_tensor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

    summary_df = pd.DataFrame(summary_records)
    submaps_df = pd.DataFrame(submap_records)

    out_summary_csv = os.path.join(output_dir, f"ablation_summary_size_{s}.csv")
    out_submaps_csv = os.path.join(output_dir, f"ablation_submaps_size_{s}.csv")

    summary_df.to_csv(out_summary_csv, index=False)
    submaps_df.to_csv(out_submaps_csv, index=False)
    print(f"\nWorker Size {s} Complete! Saved to {out_summary_csv} and {out_submaps_csv}", flush=True)


if __name__ == '__main__':
    main()
