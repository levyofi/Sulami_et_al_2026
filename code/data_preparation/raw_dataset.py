import numpy as np
import pandas as pd
import rasterio as rs
import os
import pickle
import math
import json
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from spatial_geometry import (
    compute_file_sha256,
    compute_required_clearance,
    pixel_to_world_center,
    is_valid_pixel_value,
    get_shared_eligible_centers,
    validate_normalization_stats,
    load_and_validate_submap_rasters,
    load_and_validate_meteorological_data,
    STANDARD_CHANNELS,
    MET_FEATURE_NAMES,
    UnsupportedGeometryError
)


class ActualTempDataset(Dataset):
    """
    Dataset loader for actual microclimate ground temperature prediction.
    
    Guarantees:
    - Target labels: Kept as actual temperatures in °C (NO map-mean centering, NO mean imputation).
    - Input standardization: Maps and meteorological inputs are standardized (z-scored).
    - Spatial blocking: Strict 50m block partitioning with dynamic buffer zones based on
      actual raster pixel resolution and 81x81 patch containment.
    - Zero Silent Fallbacks: Missing blocks, missing manifest paths, or unverified historical caches raise explicit errors.
    """

    def __init__(self, wd=None, is_train=True, transform=True):
        self.wd = wd
        self.map_types = list(STANDARD_CHANNELS)
        self.met_feature_names = list(MET_FEATURE_NAMES)
        self.is_train = is_train
        self.transform = transform
        self.data = []
        self._global_role_dict = None
        self.manifest_path = None
        self.manifest_hash = None
        self.normalization_stats = None
        self.schema_version = None
        if wd is not None:
            self.train_test_split()

    def train_test_split(self):
        _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        maps_csv = os.path.join(_repo_root, 'data', 'desert_maps.csv') if os.path.exists(os.path.join(_repo_root, 'data', 'desert_maps.csv')) else 'data/desert_maps.csv'
        all_maps = pd.read_csv(maps_csv)
        self.train_list = list(all_maps[all_maps['train'] == 1]['Map'])
        self.test_list = list(all_maps[all_maps['test'] == 1]['Map'])
        self.all_maps = self.train_list + self.test_list

    def load_maps(self, raw_maps_dir=None):
        base_dir = raw_maps_dir or self.wd
        if base_dir is None:
            raise ValueError("Directory containing raw maps must be provided.")

        map_list = self.train_list if self.is_train else self.test_list
        for flight in map_list:
            met_csv = os.path.join(base_dir, flight, 'meteorological_data.csv')
            if not os.path.exists(met_csv):
                met_csv = os.path.join(base_dir, flight, 'ERA5_meteorological_data.csv')
            met_data = load_and_validate_meteorological_data(met_csv)

            for i in range(1, 6):
                maps, labels, transform, crs, meta = load_and_validate_submap_rasters(
                    base_dir=base_dir,
                    flight=flight,
                    sub_idx=i,
                    map_types=self.map_types,
                    load_ir=True
                )
                self.data.append((maps, met_data, labels, transform, flight, i, crs))

        if self.transform:
            self.compute_maps_transform()
            self.compute_met_data_transform()

    def compute_maps_transform(self, strict=True, manifest_path=None,
                               block_size_m=50.0, buffer_sep_m=0.5, save_json_path=None):
        """Computes input normalization transforms strictly from designated training blocks."""
        return self.compute_strict_training_transforms(
            manifest_path=manifest_path,
            block_size_m=block_size_m,
            buffer_sep_m=buffer_sep_m,
            save_json_path=save_json_path
        )

    def compute_met_data_transform(self):
        met_data = torch.stack([item[1] for item in self.data], dim=1)
        self.met_data_transform = transforms.Normalize(met_data.mean(dim=1), met_data.std(dim=1))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        maps, met_data, labels = self.data[index][:3]
        if self.transform and getattr(self, 'maps_transform', None) is not None:
            maps = self.maps_transform(maps)
            met_data = self.met_data_transform(met_data.view(met_data.shape[0], 1, 1)).view(met_data.shape[0])
            # ACTUAL TEMPERATURE: Keep absolute temperature in °C. Do NOT subtract labels.mean()
        return maps, met_data, labels

    @classmethod
    def from_existing_dataset(cls, base_dataset):
        """Creates an ActualTempDataset instance by wrapping an existing loaded Dataset."""
        inst = cls()
        inst.wd = getattr(base_dataset, 'wd', None)
        inst.map_types = getattr(base_dataset, 'map_types', list(STANDARD_CHANNELS))
        inst.met_feature_names = getattr(base_dataset, 'met_feature_names', list(MET_FEATURE_NAMES))
        inst.is_train = getattr(base_dataset, 'is_train', True)
        inst.transform = getattr(base_dataset, 'transform', True)
        inst.data = base_dataset.data
        inst.maps_transform = getattr(base_dataset, 'maps_transform', None)
        inst.met_data_transform = getattr(base_dataset, 'met_data_transform', None)
        inst.train_test_split()
        return inst

    @staticmethod
    def load_manifest(manifest_path):
        """
        Loads a spatial split manifest into a dict: (bx, by) -> role.
        Raises descriptive errors on missing files, unknown formats, or invalid roles.
        """
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Spatial split manifest not found: {manifest_path}")

        role_dict = {}
        if manifest_path.endswith('.json'):
            with open(manifest_path, 'r') as f:
                records = json.load(f)
            for r in records:
                role_dict[(int(r['bx']), int(r['by']))] = r['role']
        elif manifest_path.endswith('.csv'):
            df = pd.read_csv(manifest_path)
            for _, r in df.iterrows():
                role_dict[(int(r['bx']), int(r['by']))] = r['role']
        elif manifest_path.endswith('.pkl'):
            with open(manifest_path, 'rb') as f:
                role_dict = pickle.load(f)
        else:
            raise ValueError(f"Unsupported manifest file extension: {manifest_path}")

        valid_roles = {'train', 'val', 'test', 'excluded'}
        for b, r in role_dict.items():
            if r not in valid_roles:
                raise ValueError(f"Invalid role '{r}' for block {b} in manifest {manifest_path}")
        return role_dict

    @staticmethod
    def load_data(filename, use_strict_transforms=True, stats_path=None, manifest_path=None,
                  allow_unverified=False):
        """
        Loads a verified dataset cache with strict provenance checking.
        Rejects historical unverified caches unless allow_unverified=True.
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Dataset pickle file not found: {filename}")

        class DatasetUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name in ('Dataset', 'ActualTempDataset'):
                    return ActualTempDataset
                return super().find_class(module, name)

        with open(filename, 'rb') as f:
            try:
                raw_loaded = DatasetUnpickler(f).load()
            except Exception:
                f.seek(0)
                raw_loaded = pickle.load(f)

        if isinstance(raw_loaded, dict) and raw_loaded.get('schema_version') == '2.0-verified':
            obj = ActualTempDataset()
            obj.schema_version = raw_loaded['schema_version']
            obj.train_list = raw_loaded.get('train_flights', [])
            obj.test_list = raw_loaded.get('test_flights', [])
            obj.all_maps = obj.train_list + obj.test_list
            obj.data = raw_loaded['data']
            obj.map_types = raw_loaded.get('map_types', list(STANDARD_CHANNELS))
            obj.met_feature_names = raw_loaded.get('met_feature_names', list(MET_FEATURE_NAMES))
            obj.cache_provenance = raw_loaded
        else:
            # Rejection of historical unverified caches
            if not allow_unverified:
                raise ValueError(
                    f"Unverified historical dataset cache rejected ({filename})!\n"
                    "Caches that predate raw mask-preservation guarantees (such as 'data/trainset_ofir.pkl') "
                    "contain potential mean-imputations and are prohibited in production.\n"
                    "Please use 'data/cache/verified_trainset.pkl' "
                    "or pass allow_unverified=True for historical reproduction."
                )
            print(f"[WARNING] Loading unverified dataset cache from {filename}.")
            if isinstance(raw_loaded, dict):
                dict_obj = ActualTempDataset()
                dict_obj.data = raw_loaded.get('data', [])
                dict_obj.train_list = raw_loaded.get('train_list', [])
                dict_obj.test_list = raw_loaded.get('test_list', [])
                obj = dict_obj
            else:
                obj = raw_loaded

        if not hasattr(obj, 'train_list') or not hasattr(obj, 'test_list'):
            obj.train_test_split()

        if manifest_path is not None:
            obj._global_role_dict = ActualTempDataset.load_manifest(manifest_path)
            obj.manifest_path = manifest_path
            obj.manifest_hash = compute_file_sha256(manifest_path)

        if use_strict_transforms:
            if stats_path is not None:
                obj.apply_strict_transforms(stats_path)
            else:
                default_stats = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'metadata', 'normalization_stats.json')
                if os.path.exists(default_stats):
                    obj.apply_strict_transforms(default_stats)
                else:
                    raise FileNotFoundError(
                        f"Strict normalization stats not found at {default_stats}. "
                        "Specify stats_path explicitly."
                    )
        return obj

    def apply_strict_transforms(self, json_path):
        """Loads and applies strict training normalization transforms after rigorous validation."""
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Normalization file not found: {json_path}")

        with open(json_path, 'r') as f:
            stats = json.load(f)

        expected_manifest_hash = getattr(self, 'manifest_hash', None)
        validate_normalization_stats(
            stats,
            expected_channels=self.map_types,
            expected_manifest_hash=expected_manifest_hash
        )

        self.maps_transform = transforms.Normalize(stats['maps_mean'], stats['maps_std'])
        self.met_data_transform = transforms.Normalize(stats['met_mean'], stats['met_std'])
        self.normalization_stats = stats
        return self

    def compute_strict_training_transforms(self, manifest_path=None, block_size_m=50.0,
                                           buffer_sep_m=0.5, max_patch_size=81, save_json_path=None):
        """
        Computes channel means and stds exclusively from valid pixels falling inside
        role == 'train' blocks outside the dynamic resolution-aware buffer zone.
        """
        if manifest_path is None:
            manifest_path = getattr(self, 'manifest_path', None)
        if manifest_path is None or not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Valid manifest path required to compute strict normalization (got {manifest_path})."
            )

        role_dict = self.load_manifest(manifest_path)
        manifest_hash = compute_file_sha256(manifest_path)
        self._global_role_dict = role_dict
        self.manifest_path = manifest_path
        self.manifest_hash = manifest_hash

        train_blocks = {b for b, r in role_dict.items() if r == 'train'}
        if not train_blocks:
            raise ValueError(f"Manifest {manifest_path} contains zero training blocks!")

        total_pixels = 0
        channel_sum = torch.zeros(5, dtype=torch.float64)
        channel_sqsum = torch.zeros(5, dtype=torch.float64)

        for idx, item in enumerate(self.data):
            maps, met, labels, transform = item[:4]
            flight_id = item[4] if len(item) > 4 else None

            # Enforce training-flights only
            if flight_id is not None and hasattr(self, 'train_list') and flight_id not in self.train_list:
                continue

            H, W = maps.shape[1:]
            pixel_res_x = abs(transform.a)
            pixel_res_y = abs(transform.e)

            clearance_x, clearance_y = compute_required_clearance(
                pixel_res_x, pixel_res_y, max_patch_size=max_patch_size, buffer_sep_m=buffer_sep_m
            )

            u = torch.arange(W, dtype=torch.float64) + 0.5
            v = torch.arange(H, dtype=torch.float64) + 0.5
            x = transform.c + u * transform.a
            y = transform.f + v * transform.e

            bx = torch.floor(x / block_size_m).to(torch.int32)
            by = torch.floor(y / block_size_m).to(torch.int32)

            dx = torch.minimum(x - bx * block_size_m, (bx + 1) * block_size_m - x) >= clearance_x
            dy = torch.minimum(y - by * block_size_m, (by + 1) * block_size_m - y) >= clearance_y
            buffer_mask = dy[:, None] & dx[None, :]

            u_bx = torch.unique(bx)
            u_by = torch.unique(by)

            train_block_mask = torch.zeros((H, W), dtype=torch.bool)
            for cur_by in u_by:
                by_val = cur_by.item()
                mask_y = (by == by_val)
                for cur_bx in u_bx:
                    bx_val = cur_bx.item()
                    if (bx_val, by_val) in train_blocks:
                        train_block_mask |= (mask_y[:, None] & (bx == bx_val)[None, :])

            finite_mask = torch.isfinite(maps).all(dim=0) & (torch.abs(maps) < 1e6).all(dim=0)
            if labels.dim() == 3:
                valid_labels = torch.isfinite(labels[0]) & (torch.abs(labels[0]) < 1e6) & (labels[0] > -50.0)
            else:
                valid_labels = torch.isfinite(labels) & (torch.abs(labels) < 1e6) & (labels > -50.0)

            valid_mask = train_block_mask & buffer_mask & finite_mask & valid_labels
            valid_pixels = maps[:, valid_mask].to(torch.float64)
            n = valid_pixels.shape[1]
            if n > 0:
                total_pixels += n
                channel_sum += valid_pixels.sum(dim=1)
                channel_sqsum += (valid_pixels ** 2).sum(dim=1)

        if total_pixels == 0:
            raise ValueError("No valid training pixels found to compute strict normalization transforms!")

        strict_mean = channel_sum / total_pixels
        raw_var = (channel_sqsum / total_pixels) - (strict_mean ** 2)

        for ch_idx, (ch_name, v) in enumerate(zip(self.map_types, raw_var)):
            if v.item() <= 1e-12:
                raise ValueError(
                    f"Channel '{ch_name}' has zero standard deviation ({v.item():.2e}) across training data! "
                    "Constant channels cannot be normalized."
                )

        strict_std = torch.sqrt(torch.clamp(raw_var, min=1e-8))

        train_mets = []
        for item in self.data:
            flight_id = item[4] if len(item) > 4 else None
            if flight_id is None or (hasattr(self, 'train_list') and flight_id in self.train_list):
                met_t = item[1].to(torch.float64)
                if torch.isfinite(met_t).all():
                    train_mets.append(met_t)

        if not train_mets:
            raise ValueError("No valid training flight meteorological observations found!")

        all_met = torch.stack(train_mets, dim=0)
        met_mean = all_met.mean(dim=0)
        met_var = all_met.var(dim=0, unbiased=False)
        if (met_var <= 1e-12).any():
            bad_met_idx = torch.where(met_var <= 1e-12)[0].tolist()
            raise ValueError(f"Meteorological variable(s) {bad_met_idx} have zero variance in training flights!")
        met_std = torch.sqrt(torch.clamp(met_var, min=1e-8))

        stats = {
            'total_training_pixels': int(total_pixels),
            'channels': self.map_types,
            'met_features': list(MET_FEATURE_NAMES),
            'maps_mean': [float(x) for x in strict_mean],
            'maps_std': [float(x) for x in strict_std],
            'met_mean': [float(x) for x in met_mean],
            'met_std': [float(x) for x in met_std],
            'manifest_used': os.path.abspath(manifest_path),
            'manifest_hash': manifest_hash,
            'geometry': {
                'block_size_m': float(block_size_m),
                'buffer_sep_m': float(buffer_sep_m),
                'max_patch_size': int(max_patch_size)
            },
            'description': f'Strictly fitted on {len(train_blocks)} training blocks with dynamic resolution clearance.'
        }
        self.normalization_stats = stats

        if save_json_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_json_path)), exist_ok=True)
            with open(save_json_path, 'w') as f:
                json.dump(stats, f, indent=4)
            self.apply_strict_transforms(json_path=save_json_path)

        return stats

    def split_maps_spatially_blocked(self, chunk_size=31, overlap=21, fixed_stride=15,
                                     max_chunk_size=81, block_size_m=50.0, buffer_sep_m=0.5,
                                     to_pixel=True, role='train', manifest_path=None):
        """
        Extracts spatial patches strictly using immutable 50x50m block assignments.
        Uses get_shared_eligible_centers from spatial_geometry as single source of truth.
        """
        if manifest_path is not None:
            self._global_role_dict = self.load_manifest(manifest_path)
            self.manifest_path = manifest_path
            self.manifest_hash = compute_file_sha256(manifest_path)
        elif getattr(self, '_global_role_dict', None) is None:
            default_manifest = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'metadata', 'spatial_split_manifest.json')
            if os.path.exists(default_manifest):
                self._global_role_dict = self.load_manifest(default_manifest)
                self.manifest_path = default_manifest
                self.manifest_hash = compute_file_sha256(default_manifest)
            else:
                raise FileNotFoundError("Spatial split manifest not found. Explicit manifest_path required.")

        if role == 'train':
            train_maps = []
            val_maps = []
        else:
            test_maps = []

        half_chunk = chunk_size // 2
        stride = fixed_stride if fixed_stride is not None else (max_chunk_size - overlap)

        # Fast-path: Check for precomputed spatial indices cache to skip repeated validity checks
        cached_indices = None
        if manifest_path is not None and role == 'train':
            candidate_cache = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), 'train_val_eligible_indices.pkl')
            if os.path.exists(candidate_cache):
                try:
                    with open(candidate_cache, 'rb') as f:
                        cache_data = pickle.load(f)
                    if (cache_data.get('manifest_hash') == self.manifest_hash and
                        cache_data.get('stride') == stride and
                        cache_data.get('max_chunk_size') == max_chunk_size and
                        len(cache_data.get('submaps', {})) == len(self.data)):
                        cached_indices = cache_data['submaps']
                except Exception:
                    cached_indices = None

        if cached_indices is not None and role == 'train':
            for idx in range(len(self.data)):
                item = self.data[idx]
                if self.transform and getattr(self, 'maps_transform', None) is not None:
                    data, met_data, labels = self[idx]
                else:
                    data, met_data, labels = item[:3]
                sub_info = cached_indices.get(idx, {'train': [], 'val': []})
                for center_i, center_j in sub_info.get('train', []):
                    i = center_i - half_chunk
                    j = center_j - half_chunk
                    data_patch = data[:, i : i + chunk_size, j : j + chunk_size]
                    lbl = labels[0, center_i, center_j].item() if labels.dim() == 3 else labels[center_i, center_j].item()
                    train_maps.append((data_patch, met_data, lbl))
                for center_i, center_j in sub_info.get('val', []):
                    i = center_i - half_chunk
                    j = center_j - half_chunk
                    data_patch = data[:, i : i + chunk_size, j : j + chunk_size]
                    lbl = labels[0, center_i, center_j].item() if labels.dim() == 3 else labels[center_i, center_j].item()
                    val_maps.append((data_patch, met_data, lbl))
            return train_maps, val_maps

        for idx in range(len(self.data)):
            item = self.data[idx]
            if self.transform and getattr(self, 'maps_transform', None) is not None:
                data, met_data, labels = self[idx]
            else:
                data, met_data, labels = item[:3]
            transform = item[3] if len(item) > 3 else None
            crs = item[6] if len(item) > 6 else None

            if transform is None:
                raise ValueError("Raster affine transform is required for spatial blocking!")

            target_role_filter = 'all' if role == 'train' else 'test'

            eligible_centers, eligible_coords, _ = get_shared_eligible_centers(
                maps_tensor=data,
                labels_tensor=labels,
                transform=transform,
                role_dict=self._global_role_dict,
                target_role=target_role_filter,
                max_patch_size=max_chunk_size,
                block_size_m=block_size_m,
                buffer_sep_m=buffer_sep_m,
                stride=stride,
                crs=crs,
                manifest_path=self.manifest_path
            )

            for (center_i, center_j), (x, y) in zip(eligible_centers, eligible_coords):
                bx = math.floor(x / block_size_m)
                by = math.floor(y / block_size_m)
                block_type = self._global_role_dict[(int(bx), int(by))]

                if role == 'train' and block_type not in ['train', 'val']:
                    continue
                if role == 'test' and block_type != 'test':
                    continue

                target_val = labels[0, center_i, center_j] if labels.dim() == 3 else labels[center_i, center_j]

                i = center_i - half_chunk
                j = center_j - half_chunk
                data_patch = data[:, i : i + chunk_size, j : j + chunk_size]

                if to_pixel:
                    labels_patch = target_val.item()
                else:
                    labels_patch = labels[:, i : i + chunk_size, j : j + chunk_size]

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
