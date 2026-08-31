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
for i, data in enumerate(loader):
    inputs, met_data, labels = tuple(chunk.to('cpu') if hasattr(chunk, 'to') else torch.tensor(chunk, dtype=torch.float32).to('cpu') for chunk in data)
    print(inputs.shape)
    break
