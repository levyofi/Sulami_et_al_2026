import sys
sys.path.append('code')
import torch
from torch.utils.data import DataLoader
from stage_1_dataset_creator import Dataset

trainset = Dataset.load_data('data/trainset_ofir.pkl')
print("Loaded trainset.")
train_data, val_data = trainset.split_maps_spatially_blocked(
    chunk_size=31, overlap=int(31 - 31 * 3 / 4), to_pixel=True, role='train'
)
print("len(train_data):", len(train_data))
