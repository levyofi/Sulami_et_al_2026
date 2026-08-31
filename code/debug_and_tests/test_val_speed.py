import sys
sys.path.append('code')
import torch
import pandas as pd
from stage_1_dataset_creator import Dataset
from torch.utils.data import DataLoader
from models import ResNet
import time

dataset_path = 'data/trainset_ofir.pkl'
trainset = Dataset.load_data(dataset_path)
spatial_size = 31
_, val_data = trainset.split_maps_spatially_blocked(
    chunk_size=spatial_size,
    overlap=int(spatial_size - spatial_size * 3 / 4),
    block_size_m=50,
    buffer_size_m=6,
    to_pixel=True,
    role='train'
)
val_loader = DataLoader(val_data, batch_size=256, shuffle=False)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = ResNet(spatial_size=spatial_size).to(device)
criterion = torch.nn.MSELoss()

val_losses = []
start_total = time.time()
for epoch in range(1, 101):
    model_path = f"data/models/pixel_resnet18_modified_conv1_unfrozen_grads_size_{spatial_size}_batches_64_{epoch}_epochs.pth"
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        continue
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for data in val_loader:
            inputs, met_data, labels = tuple(chunk.to(device) if hasattr(chunk, 'to') else torch.tensor(chunk, dtype=torch.float32).to(device) for chunk in data)
            labels = labels.float()
            outputs = model(inputs, met_data)
            val_loss += criterion(outputs, labels).item()
    val_loss /= len(val_loader)
    val_losses.append(val_loss)

print(f"Evaluated {len(val_losses)} epochs in {time.time() - start_total:.2f} seconds.")
print(f"First 5 val losses: {val_losses[:5]}")
print(f"Last 5 val losses: {val_losses[-5:]}")
