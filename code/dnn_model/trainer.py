import os
import sys
import time
import json
import argparse
import csv
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim

_current_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_current_dir))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from model import build_fullres_model
from sampler import compute_stratified_shade_weights
from dataset import ReanchoredDataBank


def set_seeds(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_skill(mse, null_var):
    if mse is None or null_var is None or null_var <= 0:
        return float('nan')
    return 1.0 - (mse / null_var)


def train_reanchored_model(size=47, epochs=200, batch_size=1024, lr=3e-5, weight_decay=1e-2,
                           shade_frac=0.30, max_oversample=8.0, flight_balance=0.0,
                           loss_type='l1_50_50', lambda_shade=1.0, patience=30,
                           seed=0, shuffle_layer=None, save_dir=None, results_dir=None, bank=None,
                           pkl_path=None, norm_path=None, indices_path=None):
    set_seeds(seed)
    save_dir = save_dir or os.path.join(_repo_root, 'models')
    os.makedirs(save_dir, exist_ok=True)
    results_dir = results_dir or os.path.join(_repo_root, 'results', 'dnn_model')
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

    if bank is None:
        bank_kw = dict(device=device, val_all_flights=True)
        if pkl_path: bank_kw['pkl_path'] = pkl_path
        if norm_path: bank_kw['norm_path'] = norm_path
        if indices_path: bank_kw['indices_path'] = indices_path
        bank = ReanchoredDataBank(**bank_kw)

    # Layer Ablation: Permute channel per map before training
    channel_map = {
        'height': 0,
        'shade': 1,
        'real_solar': 2,
        'skyview': 3,
        'TGI': 4
    }
    if shuffle_layer and shuffle_layer in channel_map:
        ch = channel_map[shuffle_layer]
        print(f"\n[LAYER ABLATION] Permuting input layer '{shuffle_layer}' (Channel {ch}) per-map...", flush=True)
        for s_idx in range(bank.n_submaps):
            torch.manual_seed(seed * 1000 + ch * 100 + s_idx)
            flat = bank.maps[s_idx, ch].view(-1)
            perm = torch.randperm(flat.numel(), device=bank.device)
            bank.maps[s_idx, ch] = flat[perm].view(1024, 1024)

    # 1. Stratified Shade Sampler
    print("\nInitializing Stratified Shade Sampler across ALL 23 flights (Reanchored)...", flush=True)
    train_weights = compute_stratified_shade_weights(
        flight_indices=bank.train_flights,
        is_shade=bank.train_shade,
        target_shade_frac=shade_frac,
        max_oversample=max_oversample,
        flight_balance=flight_balance
    ).to(bank.device)

    y_tr = bank.train_labels
    sh_tr = bank.train_shade
    train_var_open = float((y_tr[~sh_tr] ** 2).mean().item()) if (~sh_tr).any() else 1.0
    train_var_shade = float((y_tr[sh_tr] ** 2).mean().item()) if sh_tr.any() else 1.0
    train_mae_open = float(torch.abs(y_tr[~sh_tr]).mean().item()) if (~sh_tr).any() else 1.0
    train_mae_shade = float(torch.abs(y_tr[sh_tr]).mean().item()) if sh_tr.any() else 1.0

    y_val = bank.val_labels
    sh_val = bank.val_shade
    val_var_all = float((y_val ** 2).mean().item())
    val_var_shade = float((y_val[sh_val] ** 2).mean().item()) if sh_val.any() else 1.0
    val_var_open = float((y_val[~sh_val] ** 2).mean().item()) if (~sh_val).any() else 1.0
    val_mae_null_all = float(torch.abs(y_val).mean().item())
    val_mae_null_shade = float(torch.abs(y_val[sh_val]).mean().item()) if sh_val.any() else 1.0
    val_mae_null_open = float(torch.abs(y_val[~sh_val]).mean().item()) if (~sh_val).any() else 1.0

    if shuffle_layer and shuffle_layer != 'none':
        model_tag = f"reanchored_size_{size}_ablate_{shuffle_layer}_{loss_type}_seed_{seed}"
    else:
        model_tag = f"reanchored_size_{size}_{loss_type}_seed_{seed}"

    print(f"\n--- Training Reanchored FullResDilatedCNN ({model_tag}) ---", flush=True)
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} | Weight Decay: {weight_decay} | Patience: {patience}", flush=True)
    print(f"Train Nulls: MSE Open={train_var_open:.4f}, Shade={train_var_shade:.4f} | MAE Open={train_mae_open:.4f}, Shade={train_mae_shade:.4f}", flush=True)
    print(f"Val Nulls:   MSE All={val_var_all:.4f} (Shade={val_var_shade:.4f}, Open={val_var_open:.4f}) | MAE All={val_mae_null_all:.4f}", flush=True)

    model = build_fullres_model(spatial_size=size).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    n_train = len(bank.train_coords)
    steps_per_epoch = int(np.ceil(n_train / batch_size))

    best_val_loss = float('inf')
    best_epoch = -1
    patience_counter = 0
    min_delta = 1e-4

    loss_history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_train_loss = 0.0
        running_train_mse = 0.0
        running_train_mae = 0.0

        for step in range(steps_per_epoch):
            batch_sample_idx = torch.multinomial(train_weights, num_samples=batch_size, replacement=True)
            patches, mets, targets, is_shade = bank.gather_batch(batch_sample_idx, spatial_size=size, is_train=True)

            optimizer.zero_grad(set_to_none=True)
            preds = model(patches, mets)

            diff = preds - targets
            se = diff ** 2
            ae = torch.abs(diff)

            if loss_type == 'mse':
                loss = se.mean()
            elif loss_type == 'l1':
                loss = ae.mean()
            elif loss_type == 'skill':
                sh_mask = is_shade
                op_mask = ~is_shade
                mse_sh = se[sh_mask].mean() if sh_mask.any() else torch.tensor(0.0, device=device)
                mse_op = se[op_mask].mean() if op_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.5 * ((mse_op / train_var_open) + lambda_shade * (mse_sh / train_var_shade))
            elif loss_type == 'skill_l1':
                sh_mask = is_shade
                op_mask = ~is_shade
                mae_sh = ae[sh_mask].mean() if sh_mask.any() else torch.tensor(0.0, device=device)
                mae_op = ae[op_mask].mean() if op_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.5 * ((mae_op / train_mae_open) + lambda_shade * (mae_sh / train_mae_shade))
            elif loss_type in ('l1_50_50', 'l1_balanced', 'weighted_l1'):
                sh_mask = is_shade
                op_mask = ~is_shade
                mae_sh = ae[sh_mask].mean() if sh_mask.any() else torch.tensor(0.0, device=device)
                mae_op = ae[op_mask].mean() if op_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.5 * (mae_op + lambda_shade * mae_sh)
            elif loss_type in ('l2_50_50', 'l2_balanced', 'mse_50_50'):
                sh_mask = is_shade
                op_mask = ~is_shade
                mse_sh = se[sh_mask].mean() if sh_mask.any() else torch.tensor(0.0, device=device)
                mse_op = se[op_mask].mean() if op_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.5 * (mse_op + lambda_shade * mse_sh)
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")

            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            running_train_mse += se.mean().item()
            running_train_mae += ae.mean().item()

        scheduler.step()
        train_loss = running_train_loss / steps_per_epoch
        train_mse = running_train_mse / steps_per_epoch
        train_mae = running_train_mae / steps_per_epoch

        # --- Validation Pass ---
        model.eval()
        val_se_sum = 0.0
        val_se_shade = 0.0
        val_se_open = 0.0
        val_ae_sum = 0.0
        val_ae_shade = 0.0
        val_ae_open = 0.0

        n_val_tot = len(bank.val_coords)
        n_val_sh = int(bank.val_shade.sum().item())
        n_val_op = n_val_tot - n_val_sh

        val_batch_size = 4096
        val_steps = int(np.ceil(n_val_tot / val_batch_size))

        with torch.no_grad():
            for vs in range(val_steps):
                start = vs * val_batch_size
                end = min(start + val_batch_size, n_val_tot)
                v_idx = torch.arange(start, end, device=device)
                v_patches, v_mets, v_targets, v_sh = bank.gather_batch(v_idx, spatial_size=size, is_train=False)

                v_preds = model(v_patches, v_mets)
                v_diff = v_preds - v_targets
                se = v_diff ** 2
                ae = torch.abs(v_diff)

                val_se_sum += float(se.sum().item())
                val_ae_sum += float(ae.sum().item())

                if v_sh.any():
                    val_se_shade += float(se[v_sh].sum().item())
                    val_ae_shade += float(ae[v_sh].sum().item())
                if (~v_sh).any():
                    val_se_open += float(se[~v_sh].sum().item())
                    val_ae_open += float(ae[~v_sh].sum().item())

        val_mse = val_se_sum / n_val_tot
        val_mse_shade = val_se_shade / n_val_sh if n_val_sh > 0 else float('nan')
        val_mse_open = val_se_open / n_val_op if n_val_op > 0 else float('nan')

        val_mae = val_ae_sum / n_val_tot
        val_mae_shade = val_ae_shade / n_val_sh if n_val_sh > 0 else float('nan')
        val_mae_open = val_ae_open / n_val_op if n_val_op > 0 else float('nan')

        val_skill_all = compute_skill(val_mse, val_var_all)
        val_skill_shade = compute_skill(val_mse_shade, val_var_shade)
        val_skill_open = compute_skill(val_mse_open, val_var_open)
        val_skill_balanced = 0.5 * (val_skill_open + val_skill_shade)

        val_mae_skill_all = 1.0 - (val_mae / val_mae_null_all)
        val_mae_skill_shade = 1.0 - (val_mae_shade / val_mae_null_shade)
        val_mae_skill_open = 1.0 - (val_mae_open / val_mae_null_open)
        val_mae_skill_balanced = 0.5 * (val_mae_skill_open + val_mae_skill_shade)

        train_val_ratio = val_mse / train_mse if train_mse > 0 else float('nan')

        if loss_type == 'skill':
            val_loss = 0.5 * ((val_mse_open / val_var_open) + lambda_shade * (val_mse_shade / val_var_shade))
        elif loss_type == 'skill_l1':
            val_loss = 0.5 * ((val_mae_open / val_mae_null_open) + lambda_shade * (val_mae_shade / val_mae_null_shade))
        elif loss_type in ('l1_50_50', 'l1_balanced', 'weighted_l1'):
            val_loss = 0.5 * (val_mae_open + lambda_shade * val_mae_shade)
        elif loss_type in ('l2_50_50', 'l2_balanced', 'mse_50_50'):
            val_loss = 0.5 * (val_mse_open + lambda_shade * val_mse_shade)
        elif loss_type == 'l1':
            val_loss = val_mae
        else:
            val_loss = val_mse

        elapsed = time.time() - t0
        is_best = val_loss < (best_val_loss - min_delta)
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'size': size,
                'seed': seed,
                'loss_type': loss_type,
                'shuffle_layer': shuffle_layer,
                'state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_mse': val_mse,
                'val_mse_shade': val_mse_shade,
                'val_mse_open': val_mse_open,
                'val_mae': val_mae,
                'val_mae_shade': val_mae_shade,
                'val_mae_open': val_mae_open,
                'val_skill_balanced': val_skill_balanced,
                'val_skill_shade': val_skill_shade,
                'val_skill_open': val_skill_open,
                'train_loss': train_loss,
                'train_mse': train_mse,
                'train_mae': train_mae
            }, os.path.join(save_dir, f'best_{model_tag}.pth'))

        loss_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_mse': train_mse,
            'train_mae': train_mae,
            'val_loss': val_loss,
            'val_mse': val_mse,
            'val_mse_shade': val_mse_shade,
            'val_mse_open': val_mse_open,
            'val_mae': val_mae,
            'val_mae_shade': val_mae_shade,
            'val_mae_open': val_mae_open,
            'val_skill_all': val_skill_all,
            'val_skill_shade': val_skill_shade,
            'val_skill_open': val_skill_open,
            'val_skill_balanced': val_skill_balanced,
            'time_s': elapsed
        })

        marker = " *BEST" if is_best else ""
        patience_str = f" [patience {patience_counter}/{patience}]" if (patience and patience > 0 and not is_best) else ""
        print(f"Ep {epoch:3d}/{epochs:3d} | TrLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
              f"MSE: {val_mse:.4f} (Skill: {val_skill_balanced:+.3f}, Sh: {val_skill_shade:+.3f}) | "
              f"MAE: {val_mae:.4f} (ShMAE: {val_mae_shade:.4f}) | "
              f"{elapsed:.1f}s{marker}{patience_str}", flush=True)

        if not is_best:
            patience_counter += 1
            if patience and patience > 0 and patience_counter >= patience:
                print(f"\n[Early Stopping Triggered] Validation loss did not improve for {patience} consecutive epochs.", flush=True)
                print(f"Stopping at epoch {epoch}. Restoring best checkpoint from epoch {best_epoch}.", flush=True)
                break

    loss_df = pd.DataFrame(loss_history)
    loss_df.to_csv(os.path.join(results_dir, f'train_log_{model_tag}.csv'), index=False)

    best_summary = {
        'model_tag': model_tag,
        'size': size,
        'seed': seed,
        'loss_type': loss_type,
        'shuffle_layer': shuffle_layer,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'final_epoch': len(loss_history),
        'patience': patience
    }
    with open(os.path.join(results_dir, f'best_metrics_{model_tag}.json'), 'w') as f:
        json.dump(best_summary, f, indent=2)

    print(f"\nTraining Complete: {model_tag} | Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.4f}", flush=True)
    return best_summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=47)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--loss_type', type=str, default='l1_50_50', choices=['skill', 'skill_l1', 'l1_50_50', 'l1_balanced', 'weighted_l1', 'l2_50_50', 'l2_balanced', 'mse_50_50', 'mse', 'l1'])
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--shuffle_layer', type=str, default='none', choices=['none', 'height', 'shade', 'real_solar', 'skyview', 'TGI'])
    parser.add_argument('--pkl_path', type=str, default=None)
    parser.add_argument('--norm_path', type=str, default=None)
    parser.add_argument('--indices_path', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default=None)
    args = parser.parse_args()

    train_reanchored_model(
        size=args.size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_type=args.loss_type,
        patience=args.patience,
        seed=args.seed,
        shuffle_layer=None if args.shuffle_layer == 'none' else args.shuffle_layer,
        save_dir=args.save_dir,
        results_dir=args.results_dir,
        pkl_path=args.pkl_path,
        norm_path=args.norm_path,
        indices_path=args.indices_path,
    )
