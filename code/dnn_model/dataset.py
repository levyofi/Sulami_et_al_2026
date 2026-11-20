import os
import sys
import json
import pickle
import torch
import numpy as np

# Project directories
_current_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_current_dir))

DEFAULT_MANIFEST = os.environ.get('SPATIAL_MANIFEST', os.path.join(_repo_root, 'data', 'metadata', 'spatial_split_manifest.json'))
DEFAULT_NORM = os.environ.get('NORM_STATS_PATH', os.path.join(_repo_root, 'data', 'metadata', 'normalization_stats.json'))
DEFAULT_PKL = os.environ.get('TRAINSET_PKL', os.path.join(_repo_root, 'data', 'cache', 'verified_trainset.pkl'))
DEFAULT_INDICES = os.environ.get('TRAIN_INDICES_PKL', os.path.join(_repo_root, 'data', 'cache', 'train_val_eligible_indices_stride5.pkl'))

DEFAULT_VAL_FLIGHTS = [
    'Zeelim_29.5.19_0830', 'Zeelim_29.5.19_1650', 'Zeelim_29.5.19_1730',
    'Zeelim_7.11.19_1030', 'Zeelim_7.11.19_1100', 'Zeelim_7.11.19_1310',
    'Zeelim_7.11.19_1550', 'Zeelim_7.11.19_1640'
]


class ReanchoredDataBank:
    """GPU-resident data bank with target re-anchoring relative to local bare open sand.
    
    Target anomaly:
        ΔT(x, y) = T_IR(x, y) - T_open_sand
        where T_open_sand = mean(T_IR | shade == 0 and height < 0.20m).
        
    All 23 flights are included in training using strictly their 'train' blocks.
    Validation is evaluated strictly on 'val' blocks.
    """

    def __init__(self, pkl_path=DEFAULT_PKL, norm_path=DEFAULT_NORM,
                 indices_path=DEFAULT_INDICES, val_flights=None,
                 val_all_flights=True, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.val_flights = set(val_flights or DEFAULT_VAL_FLIGHTS)
        self.val_all_flights = val_all_flights

        # 1. Load strict normalization statistics
        with open(norm_path, 'r') as f:
            self.norm_stats = json.load(f)
        maps_mean = torch.tensor(self.norm_stats['maps_mean'], dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        maps_std = torch.tensor(self.norm_stats['maps_std'], dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        met_mean = torch.tensor(self.norm_stats['met_mean'], dtype=torch.float32, device=self.device).view(1, -1)
        met_std = torch.tensor(self.norm_stats['met_std'], dtype=torch.float32, device=self.device).view(1, -1)

        # 2. Load verified submaps dataset cache
        print(f"Loading dataset cache: {pkl_path}...")
        with open(pkl_path, 'rb') as f:
            raw_cache = pickle.load(f)

        data = raw_cache['data']
        self.n_submaps = len(data)

        maps_list, labels_list, mets_list = [], [], []
        raw_shade_list = []
        self.submap_flights = []
        self.flight_to_id = {}
        self.flight_names = []
        self.open_sand_refs = []

        for idx, item in enumerate(data):
            # item: (maps_tensor, met_tensor, labels_tensor, transform, flight_id, sub_idx, crs)
            raw_maps = item[0].to(torch.float32)  # (5, H, W)
            met = item[1].to(torch.float32)       # (8,)
            ir = item[2][0] if item[2].dim() == 3 else item[2]  # (H, W)
            flight_id = item[4]

            if flight_id not in self.flight_to_id:
                self.flight_to_id[flight_id] = len(self.flight_names)
                self.flight_names.append(flight_id)

            # Standardize maps
            norm_maps = (raw_maps.unsqueeze(0).to(self.device) - maps_mean) / maps_std
            maps_list.append(norm_maps.squeeze(0))

            # Ground truth masks
            raw_height = raw_maps[0]
            raw_shade = (raw_maps[1] > 0.5)
            raw_shade_list.append(raw_shade.to(self.device))

            valid = torch.isfinite(ir) & (torch.abs(ir) < 1e6) & (ir > -100.0)

            # --- Target Re-Anchoring Relative to Local Bare Open Sand ---
            open_sand_mask = valid & (~raw_shade) & (raw_height < 0.20)
            if open_sand_mask.sum() < 50:
                open_sand_mask = valid & (~raw_shade)
            if open_sand_mask.sum() < 10:
                open_sand_mask = valid

            open_sand_ref = float(ir[open_sand_mask].mean().item()) if open_sand_mask.any() else 0.0
            self.open_sand_refs.append(open_sand_ref)

            # Re-anchored target anomaly
            label_anomaly = torch.where(valid, ir - open_sand_ref, torch.full_like(ir, float('nan')))
            labels_list.append(label_anomaly.to(self.device))

            # Standardize meteorology
            norm_met = (met.unsqueeze(0).to(self.device) - met_mean) / met_std
            mets_list.append(norm_met.squeeze(0))
            self.submap_flights.append(flight_id)

        self.maps = torch.stack(maps_list, dim=0)          # (N_submaps, 5, 1024, 1024)
        self.labels = torch.stack(labels_list, dim=0)      # (N_submaps, 1024, 1024)
        self.mets = torch.stack(mets_list, dim=0)          # (N_submaps, 8)
        self.raw_shade = torch.stack(raw_shade_list, dim=0)# (N_submaps, 1024, 1024) bool

        # 3. Load eligible center coordinates
        print(f"Loading eligible center indices: {indices_path}...")
        with open(indices_path, 'rb') as f:
            cache_indices = pickle.load(f)

        train_coords = []
        val_coords = []

        for idx in range(self.n_submaps):
            flight = self.submap_flights[idx]
            info = cache_indices['submaps'].get(idx, {})

            # ALL 23 flights contribute their 'train' blocks to training
            for ci, cj in info.get('train', []):
                train_coords.append((idx, ci, cj))

            # Validation is strictly on 'val' blocks
            if self.val_all_flights or (flight in self.val_flights):
                for ci, cj in info.get('val', []):
                    val_coords.append((idx, ci, cj))

        self.train_coords = torch.tensor(train_coords, dtype=torch.long, device=self.device)
        self.val_coords = torch.tensor(val_coords, dtype=torch.long, device=self.device)

        self.train_flights = torch.tensor([self.flight_to_id[self.submap_flights[idx]]
                                           for idx, _, _ in train_coords], dtype=torch.long, device=self.device)
        self.val_flights_idx = torch.tensor([self.flight_to_id[self.submap_flights[idx]]
                                             for idx, _, _ in val_coords], dtype=torch.long, device=self.device)

        self.train_shade = self.raw_shade[self.train_coords[:, 0], self.train_coords[:, 1], self.train_coords[:, 2]]
        self.val_shade = self.raw_shade[self.val_coords[:, 0], self.val_coords[:, 1], self.val_coords[:, 2]]

        self.train_labels = self.labels[self.train_coords[:, 0], self.train_coords[:, 1], self.train_coords[:, 2]]
        self.val_labels = self.labels[self.val_coords[:, 0], self.val_coords[:, 1], self.val_coords[:, 2]]

        print(f"ReanchoredDataBank ready: {self.n_submaps} submaps loaded on {self.device}.")
        print(f"  Train: {len(self.train_coords):,} tiles | {int(self.train_shade.sum()):,} shade ({100*float(self.train_shade.float().mean()):.2f}%)")
        print(f"  Val:   {len(self.val_coords):,} tiles | {int(self.val_shade.sum()):,} shade ({100*float(self.val_shade.float().mean()):.2f}%)")
        print(f"  Train Target Stats: Open Mean={self.train_labels[~self.train_shade].mean():.3f}°C | Shade Mean={self.train_labels[self.train_shade].mean():.3f}°C")

    def gather_batch(self, coord_indices, spatial_size=47, is_train=True):
        coords = self.train_coords[coord_indices] if is_train else self.val_coords[coord_indices]
        B = len(coords)
        sub_idx = coords[:, 0]
        ci = coords[:, 1]
        cj = coords[:, 2]

        half_s = spatial_size // 2

        if spatial_size == 1:
            patches = self.maps[sub_idx, :, ci, cj].unsqueeze(2).unsqueeze(3)  # (B, 5, 1, 1)
        else:
            row_offsets = torch.arange(-half_s, half_s + 1, device=self.device)
            col_offsets = torch.arange(-half_s, half_s + 1, device=self.device)
            grid_r = ci.unsqueeze(1).unsqueeze(2) + row_offsets.unsqueeze(0).unsqueeze(2)
            grid_c = cj.unsqueeze(1).unsqueeze(2) + col_offsets.unsqueeze(0).unsqueeze(1)
            sub_expanded = sub_idx.unsqueeze(1).unsqueeze(2).expand(-1, spatial_size, spatial_size)
            patches = self.maps[sub_expanded.unsqueeze(1), :, grid_r.unsqueeze(1), grid_c.unsqueeze(1)]
            patches = patches.squeeze(1).permute(0, 3, 1, 2)  # (B, 5, S, S)

        mets = self.mets[sub_idx]
        targets = self.labels[sub_idx, ci, cj]
        shade_flags = self.raw_shade[sub_idx, ci, cj]

        return patches, mets, targets, shade_flags
