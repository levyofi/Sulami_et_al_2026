import sys
sys.path.append('code')
import torch
from torch.utils.data import DataLoader
from stage_1_dataset_creator import Dataset
trainset = Dataset.load_data('data/trainset_ofir.pkl')
train_data, val_data = trainset.split_maps_spatially_blocked(
    chunk_size=31, overlap=10, to_pixel=True, role='train'
)
loader = DataLoader(train_data, batch_size=32)
batch = next(iter(loader))
print(type(batch[2]))
if isinstance(batch[2], tuple) or isinstance(batch[2], list):
    print("It's a collection! First item type:", type(batch[2][0]))
