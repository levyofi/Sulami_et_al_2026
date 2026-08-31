import sys
import os
import matplotlib.pyplot as plt
import numpy as np

sys.path.append('code')
from stage_1_dataset_creator import Dataset

def generate_histograms():
    WD = '/data/idan/complete_subimages_cropped'
    spatial_size = 31

    print("Loading trainset...")
    trainset = Dataset(WD, is_train=True, transform=False)
    trainset.load_maps()

    print("Splitting train maps...")
    train_data, val_data = trainset.split_maps_spatially_blocked(
        chunk_size=spatial_size,
        overlap=spatial_size - 10,
        to_pixel=True,
        role='train'
    )

    print("Loading testset...")
    testset = Dataset(WD, is_train=False, transform=False)
    testset.load_maps()
    
    print("Splitting test maps...")
    test_data = testset.split_maps_spatially_blocked(
        chunk_size=spatial_size,
        overlap=spatial_size - 10,
        to_pixel=True,
        role='test'
    )

    # Extract center pixel for each channel
    map_types = ['height', 'shade', 'real_solar', 'skyview', 'TGI']
    center = spatial_size // 2
    
    def extract_channels(data_list):
        # Sample every 10th tile to speed up and avoid huge memory overhead
        extracted = []
        for d in data_list[::10]:
            patch = d[0] # Shape: (5, 31, 31)
            extracted.append(patch[:, center, center].numpy())
        return np.array(extracted)

    print("Extracting channels...")
    train_vals = extract_channels(train_data)
    val_vals = extract_channels(val_data)
    test_vals = extract_channels(test_data)
    
    print("Plotting histograms...")
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    
    for i, ax in enumerate(axes):
        feature = map_types[i]
        
        # Calculate common bins for all three distributions
        all_vals = np.concatenate([train_vals[:, i], val_vals[:, i], test_vals[:, i]])
        bins = np.linspace(np.percentile(all_vals, 1), np.percentile(all_vals, 99), 50)
        
        ax.hist(train_vals[:, i], bins=bins, alpha=0.5, label='Train', density=True, histtype='stepfilled')
        ax.hist(val_vals[:, i], bins=bins, alpha=0.5, label='Val', density=True, histtype='stepfilled')
        ax.hist(test_vals[:, i], bins=bins, alpha=0.5, label='Test', density=True, histtype='stepfilled')
        
        ax.set_title(f'{feature} Distribution')
        ax.legend()
        
    plt.tight_layout()
    out_path = '/home/ofir/.gemini/antigravity/brain/4fa0f9c8-6ce2-4348-bca4-6d75eee53d88/channel_histograms.png'
    plt.savefig(out_path, dpi=150)
    print(f"Saved histograms to {out_path}")

generate_histograms()
