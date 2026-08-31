import os
import sys
sys.path.append('code')
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from stage_1_dataset_creator import Dataset
from models import ResNet
import time

# Config
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.makedirs('plots', exist_ok=True)

spatial_sizes = [5, 9, 15, 21, 31, 47, 63, 81]
batch_sizes_map = {
    5: 1024,
    9: 512,
    15: 256,
    21: 128,
    31: 64,
    47: 64,
    63: 64,
    81: 64
}

dataset_path = 'data/trainset_ofir.pkl'
print("Loading trainset...")
trainset = Dataset.load_data(dataset_path)

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 4, figsize=(22, 10), sharey=False)
axes = axes.flatten()

for idx, spatial_size in enumerate(spatial_sizes):
    batch_size = batch_sizes_map[spatial_size]
    print(f"\n--- Processing Spatial Size {spatial_size}x{spatial_size} (Batch Size {batch_size}) ---")
    
    # 1. Load train loss from saved CSV if available
    train_csv = f"pixel_resnet18_modified_conv1_unfrozen_grads_size_{spatial_size}_batches_{batch_size}_100_epochs.csv"
    train_loss_dict = {}
    if os.path.exists(train_csv):
        df_train = pd.read_csv(train_csv)
        for _, row in df_train.iterrows():
            train_loss_dict[int(row['Epochs'])] = float(row['Train loss'])
    else:
        possible = [f for f in os.listdir('.') if f.startswith(f"pixel_resnet18_modified_conv1_unfrozen_grads_size_{spatial_size}_") and f.endswith(".csv")]
        if possible:
            df_train = pd.read_csv(possible[0])
            for _, row in df_train.iterrows():
                train_loss_dict[int(row['Epochs'])] = float(row['Train loss'])

    # 2. Extract Data splits
    train_data, val_data = trainset.split_maps_spatially_blocked(
        chunk_size=spatial_size,
        overlap=int(spatial_size - spatial_size * 3 / 4),
        block_size_m=50,
        buffer_size_m=6,
        to_pixel=True,
        role='train'
    )
    
    # Capped validation set (20,000 samples)
    if len(val_data) > 20000:
        np.random.seed(42)
        val_indices = np.random.choice(len(val_data), 20000, replace=False)
        val_eval_data = Subset(val_data, val_indices)
    else:
        val_eval_data = val_data
    val_loader = DataLoader(val_eval_data, batch_size=1024, shuffle=False, num_workers=4)

    # Capped train evaluation set (20,000 samples for missing train_loss fallback)
    if len(train_data) > 20000:
        np.random.seed(42)
        train_indices = np.random.choice(len(train_data), 20000, replace=False)
        train_eval_data = Subset(train_data, train_indices)
    else:
        train_eval_data = train_data
    train_loader = DataLoader(train_eval_data, batch_size=1024, shuffle=False, num_workers=4)

    # 3. Model setup
    model = ResNet(spatial_size=spatial_size).to(device)
    criterion = torch.nn.MSELoss()
    
    final_train_losses = []
    final_val_losses = []
    t0 = time.time()
    
    for epoch in range(1, 101):
        # find matching model file
        model_path = f"data/models/pixel_resnet18_modified_conv1_unfrozen_grads_size_{spatial_size}_batches_{batch_size}_{epoch}_epochs.pth"
        if not os.path.exists(model_path):
            possible_pth = [f for f in os.listdir('data/models') if f.startswith(f"pixel_resnet18_modified_conv1_unfrozen_grads_size_{spatial_size}_") and f.endswith(f"_{epoch}_epochs.pth")]
            if possible_pth:
                model_path = os.path.join('data/models', possible_pth[0])
        
        if not os.path.exists(model_path):
            print(f"Warning: Missing model for epoch {epoch}")
            final_val_losses.append(np.nan)
            final_train_losses.append(train_loss_dict.get(epoch, np.nan))
            continue
            
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        # Calculate Val Loss
        v_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                inputs, met_data, labels = tuple(chunk.to(device) if hasattr(chunk, 'to') else torch.tensor(chunk, dtype=torch.float32).to(device) for chunk in data)
                labels = labels.float()
                outputs = model(inputs, met_data)
                v_loss += criterion(outputs, labels).item() * len(labels)
        v_loss /= len(val_eval_data)
        final_val_losses.append(v_loss)

        # Calculate Train Loss if missing in CSV
        if epoch in train_loss_dict:
            t_loss = train_loss_dict[epoch]
        else:
            t_loss = 0.0
            with torch.no_grad():
                for data in train_loader:
                    inputs, met_data, labels = tuple(chunk.to(device) if hasattr(chunk, 'to') else torch.tensor(chunk, dtype=torch.float32).to(device) for chunk in data)
                    labels = labels.float()
                    outputs = model(inputs, met_data)
                    t_loss += criterion(outputs, labels).item() * len(labels)
            t_loss /= len(train_eval_data)
        final_train_losses.append(t_loss)
    
    print(f"Evaluated all 100 epochs in {time.time() - t0:.1f}s")
    
    # Save loss history dataframe
    epochs = np.arange(1, 101)
    df_combined = pd.DataFrame({
        'Epoch': epochs,
        'Train_Loss': final_train_losses,
        'Val_Loss': final_val_losses
    })
    df_combined.to_csv(f"plots/loss_history_size_{spatial_size}.csv", index=False)
    
    # Plot on combined subplot
    ax = axes[idx]
    ax.plot(epochs, final_train_losses, label='Train Loss', color='#1f77b4', linewidth=2.0)
    ax.plot(epochs, final_val_losses, label='Val Loss', color='#ff7f0e', linewidth=2.0, linestyle='--')
    ax.set_title(f"Tile Size: {spatial_size}x{spatial_size} (Batch: {batch_size})", fontsize=13, fontweight='bold', pad=8)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss (°C²)", fontsize=11)
    ax.legend(fontsize=10, loc='upper right')
    ax.set_yscale('log')
    ax.grid(True, which="both", ls=":", alpha=0.6)
    
    # Save individual plot
    fig_ind, ax_ind = plt.subplots(figsize=(7, 5))
    ax_ind.plot(epochs, final_train_losses, label='Train Loss', color='#1f77b4', linewidth=2.5)
    ax_ind.plot(epochs, final_val_losses, label='Val Loss', color='#ff7f0e', linewidth=2.5, linestyle='--')
    ax_ind.set_title(f"Train vs Validation Loss ({spatial_size}x{spatial_size} Tile)", fontsize=14, fontweight='bold')
    ax_ind.set_xlabel("Epoch", fontsize=12)
    ax_ind.set_ylabel("MSE Loss (°C²)", fontsize=12)
    ax_ind.set_yscale('log')
    ax_ind.grid(True, which="both", ls=":", alpha=0.6)
    ax_ind.legend(fontsize=12)
    fig_ind.tight_layout()
    fig_ind.savefig(f"plots/loss_curve_size_{spatial_size}.png", dpi=300)
    plt.close(fig_ind)

plt.figure(fig.number)
fig.suptitle("Training & Validation Loss Curves Across Spatial Tile Sizes (Log Scale)", fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("plots/all_tile_sizes_loss_curves.png", dpi=300)
plt.close(fig)

print("\n--- Success! All 100-epoch loss plots generated successfully in 'plots/' directory ---")
