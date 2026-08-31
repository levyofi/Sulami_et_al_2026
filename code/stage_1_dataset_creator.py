import numpy as np
import pandas as pd
import rasterio as rs
import os
import pickle
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class Dataset(Dataset):

    def __init__(self, wd, is_train=True, transform=True):
        self.wd = wd
        self.map_types = ['height', 'shade', 'real_solar', 'skyview', 'TGI']
        self.is_train = is_train
        self.train_test_split()
        self.transform = transform
        self.data = []

    def train_test_split(self):
        # Splits the data into train and test sets with respect to a given file
        all_maps = pd.read_csv('data/desert_maps.csv')
        self.train_list = list(all_maps[all_maps['train'] == 1]['Map'])
        self.test_list = list(all_maps[all_maps['test'] == 1]['Map'])
        self.all_maps = self.train_list + self.test_list

    def load_maps(self):
        # Loads the maps
        map_list = self.train_list if self.is_train else self.test_list
        for flight in map_list:
            met_data = torch.Tensor(
                pd.read_csv(os.path.join(self.wd, flight, 'meteorological_data.csv')).values[0][1:-3].astype('float32'))
            for i in range(1, 6):
                src = rs.open(os.path.join(self.wd, flight, f'IR_{i}.tif'))
                transform = src.transform
                labels = torch.Tensor(np.array(src.read(masked=True)))
                labels = self.fix_extreme_values(labels)
                maps = torch.Tensor(np.array(
                    [rs.open(os.path.join(self.wd, flight, f'{map_type}_{i}.tif')).read(masked=True)[0] for map_type in
                     self.map_types]))
                self.data.append((maps, met_data, labels, transform))
        if self.transform:
            self.compute_maps_transform()
            self.compute_met_data_transform()

    def fix_extreme_values(self, image):
        # Fixes extreme values by replacing them with the mean
        image[abs(image) > 1e6] = torch.mean(image[abs(image) < 1e6])
        return image

    def compute_maps_transform(self):
        # Computes the maps normalization transform
        images = torch.stack([item[0] for item in self.data], dim=3)
        images_mean = images.view(5, -1).mean(dim=1)
        images_std = images.view(5, -1).std(dim=1)
        self.maps_transform = transforms.Normalize(images_mean, images_std)

    def compute_met_data_transform(self):
        # Computes the meteorological data normalization transform
        met_data = torch.stack([item[1] for item in self.data], dim=1)
        self.met_data_transform = transforms.Normalize(met_data.mean(dim=1), met_data.std(dim=1))

    def save_data(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_data(filename):
        with open(filename, 'rb') as f:
            obj = pickle.load(f)
        return obj

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        maps, met_data, labels = self.data[index][:3]
        if self.transform:
            maps = self.maps_transform(maps)
            met_data = self.met_data_transform(met_data.view(met_data.shape[0], 1, 1)).view(met_data.shape[0])
            labels = labels - labels.mean()
        return maps, met_data, labels


    # Removed extract_validation as we now use spatial blocking for train/val splits

    # add a split function
    def split_maps_with_overlap(self, chunk_size=31, overlap=21, to_pixel=True):
        # Splits images of a dataset into chunks of a given size with a given overlap
        split_maps = []
        height, width = self[0][0].shape[1:]
        for data, met_data, labels in self:
            data_patches = []
            labels_patches = []
            for i in range(0, height - chunk_size + 1, chunk_size - overlap):
                for j in range(0, width - chunk_size + 1, chunk_size - overlap):
                    data_patches.append(data[:, i:i + chunk_size, j:j + chunk_size])
                    labels_patches.append(labels[:, i:i + chunk_size, j:j + chunk_size])
            if to_pixel:
                center = int(chunk_size / 2)
                labels_patches = list(map(lambda image: image[0][center][center].item(), labels_patches))
            split_maps += [(data_patch, met_data, labels_patch) for data_patch, labels_patch in
                           zip(data_patches, labels_patches)]
        return split_maps

    def split_maps_spatially_blocked(self, chunk_size=31, overlap=21, block_size_m=50, buffer_size_m=6, to_pixel=True, role='train'):
        """
        Splits the large orthophotos into small input chunks (e.g., 31x31 pixels) based on absolute 
        geographical coordinates. It strictly partitions the map into 50x50m blocks to prevent 
        spatial autocorrelation (leakage) between the training, validation, and testing sets.
        """
        import hashlib
        import math
        
        # Initialize lists for routing extracted tiles
        if role == 'train':
            train_maps = []
            val_maps = []
        else:
            test_maps = []
            
        for idx in range(len(self.data)):
            map_tuple = self.data[idx]
            if self.transform:
                data, met_data, labels = self[idx]
            else:
                data, met_data, labels = map_tuple[:3]
            transform = map_tuple[3] if len(map_tuple) > 3 else None
            height, width = data.shape[1:]
            
            # Slide a window across the map to extract patches
            for i in range(0, height - chunk_size + 1, chunk_size - overlap):
                for j in range(0, width - chunk_size + 1, chunk_size - overlap):
                    # Calculate the center pixel index of the current patch
                    center_i = i + chunk_size // 2
                    center_j = j + chunk_size // 2
                    
                    if transform is not None:
                        # Use affine transform to get global, real-world (x, y) coordinates
                        x, y = transform * (center_j, center_i)
                        
                        # Discretize the continuous coordinates into a 50x50m grid
                        block_x = math.floor(x / block_size_m)
                        block_y = math.floor(y / block_size_m)
                    else:
                        block_x = center_j // block_size_m  # Fallback if no transform exists
                        block_y = center_i // block_size_m

                    # Hash the unique grid coordinate to deterministically assign it a random value 0-99
                    block_hash = int(hashlib.md5(f"{block_x}_{block_y}".encode()).hexdigest(), 16) % 100
                    
                    # Global Block Allocation based on the hash:
                    # 0-14: Test set (15%)
                    # 15-29: Validation set (15%)
                    # 30-99: Training set (70%)
                    if block_hash < 15:
                        block_type = 'test'
                    elif block_hash < 30:
                        block_type = 'val'
                    else:
                        block_type = 'train'
                    
                    # Leakage Prevention: Drop tiles that do not belong in the current extraction role.
                    # For example, if we are loading Train flights, immediately discard any geographic Test blocks.
                    if role == 'train' and block_type not in ['train', 'val']:
                        continue
                    if role == 'test' and block_type != 'test':
                        continue
                        
                    # Calculate distance from the tile center to the nearest edge of its 50x50m block
                    if transform is not None:
                        dist_x = min(x - block_x * block_size_m, (block_x + 1) * block_size_m - x)
                        dist_y = min(y - block_y * block_size_m, (block_y + 1) * block_size_m - y)
                    else:
                        dist_x = min(center_j - block_x * block_size_m, (block_x + 1) * block_size_m - center_j)
                        dist_y = min(center_i - block_y * block_size_m, (block_y + 1) * block_size_m - center_i)
                        
                    # Drop tiles that fall within the buffer zone (e.g. 6 meters from the border)
                    # This ensures physical separation between Train and Test blocks even when they are adjacent.
                    if dist_x < buffer_size_m or dist_y < buffer_size_m:
                        continue
                        
                    data_patch = data[:, i:i + chunk_size, j:j + chunk_size]
                    labels_patch = labels[:, i:i + chunk_size, j:j + chunk_size]
                    
                    if to_pixel:
                        center = int(chunk_size / 2)
                        labels_patch = labels_patch[0][center][center].item()
                        
                    patch_tuple = (data_patch, met_data, labels_patch)
                    
                    if role == 'train':
                        if block_type == 'val':
                            val_maps.append(patch_tuple)
                        else:
                            train_maps.append(patch_tuple)
                    else:
                        test_maps.append(patch_tuple)
                        
        if role == 'train':
            return train_maps, val_maps
        else:
            return test_maps

    # add map normalization for the thermal maps based on a number of pixels

def main():
    WD = '/data/idan/complete_subimages_cropped'

    # create the train set - 25 flights
    trainset = Dataset(WD)
    trainset.load_maps()
    trainset_path = 'data/trainset_ofir.pkl'
    trainset.save_data(trainset_path)

    # create the test set - 7 flights
    testset = Dataset(WD, is_train=False)
    testset.load_maps()
    testset_path = 'data/testset_ofir.pkl'
    testset.save_data(testset_path)

    print("Dataset Creation Ended")


if __name__ == '__main__':
    main()
