"""
Shared spatial geometry, footprint containment, coordinate generation,
nodata validation, hashing, and provenance verification engine.

Provides a single source of truth across dataset extraction, model training,
evaluation/testing, diagnostics, and result aggregation.
"""

import os
import math
import json
import hashlib
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import rasterio as rs
from rasterio.transform import Affine


MET_FEATURE_NAMES = [
    'wind_speed', 'wind_dir', 'air_temp', 'rh', 'dewpoint', 'pressure', 'radiation', 'ground_temp'
]

STANDARD_CHANNELS = ['height', 'shade', 'real_solar', 'skyview', 'TGI']


class IncompatibleCheckpointError(Exception):
    """Raised when a model checkpoint does not match the active experiment provenance."""
    pass


class UnsupportedGeometryError(Exception):
    """Raised when a raster CRS or affine transform violates assumptions."""
    pass


def compute_file_sha256(filepath: str) -> str:
    """Computes standard hex-encoded SHA-256 hash of a file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found for hash computation: {filepath}")
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_data_sha256(data_bytes: bytes) -> str:
    """Computes standard hex-encoded SHA-256 hash of raw bytes."""
    return hashlib.sha256(data_bytes).hexdigest()


def compute_coords_hash(coords: List[Tuple[float, float]]) -> str:
    """
    Computes a deterministic SHA-256 hash of a list of (X, Y) world coordinates.
    Sorts coordinates and formats to 4 decimal places (0.1 mm precision) to guarantee
    exact mathematical comparison across patch sizes and evaluations.
    """
    sorted_coords = sorted(coords, key=lambda p: (round(p[0], 4), round(p[1], 4)))
    coord_str = ";".join([f"{p[0]:.4f},{p[1]:.4f}" for p in sorted_coords])
    return hashlib.sha256(coord_str.encode('utf-8')).hexdigest()


def validate_raster_geometry(transform: Affine, crs: Any, width: int, height: int) -> None:
    """
    Validates raster coordinate reference system and affine transformation.
    Requires a known projected CRS with linear units strictly in metres and north-up orientation.
    Explicitly rejects geographic CRS (degrees), projected CRS in feet, non-north-up orientations,
    and shear or rotation transforms.
    """
    if crs is None:
        raise UnsupportedGeometryError("Raster CRS is missing. A projected CRS in metres is required.")

    # Check if CRS is projected (e.g. UTM)
    if hasattr(crs, 'is_projected') and not crs.is_projected:
        raise UnsupportedGeometryError(
            f"Raster CRS {crs} is geographic (degrees). Projected CRS in metres is required."
        )

    # Check linear units strictly in metres
    units = None
    if hasattr(crs, 'linear_units'):
        units = str(crs.linear_units).lower()
    elif hasattr(crs, 'to_dict'):
        units = str(crs.to_dict().get('units', '')).lower()

    if units is None or units == '':
        if hasattr(crs, 'to_wkt'):
            wkt = crs.to_wkt().lower()
            if 'unit["metre"' in wkt or 'unit["meter"' in wkt:
                units = 'metre'
            elif 'unit["foot"' in wkt or 'unit["us survey foot"' in wkt:
                units = 'foot'

    if units not in ['metre', 'meter', 'm']:
        raise UnsupportedGeometryError(
            f"Raster CRS linear units must be metres, found: '{units}' (CRS: {crs}). Feet or degrees are rejected."
        )

    # Strict north-up check: pixel width a > 0, pixel height e < 0 (pointing south)
    if transform.a <= 0:
        raise UnsupportedGeometryError(f"Raster pixel width transform.a must be strictly positive (got {transform.a}).")
    if transform.e >= 0:
        raise UnsupportedGeometryError(f"Raster pixel height transform.e must be strictly negative (pointing south, got {transform.e}).")

    # Check for rotation or shear
    if abs(transform.b) > 1e-7 or abs(transform.d) > 1e-7:
        raise UnsupportedGeometryError(
            f"Rotated or sheared affine transforms are not supported by the 50m block grid: "
            f"b={transform.b}, d={transform.d}. Affine must be axis-aligned."
        )


def compute_required_clearance(
    pixel_res_x: float,
    pixel_res_y: float,
    max_patch_size: int = 81,
    buffer_sep_m: float = 0.5
) -> Tuple[float, float]:
    """
    Computes required distance from block boundaries to center coordinate in meters.
    
    Formula:
      half_max = max_patch_size // 2 (e.g. 40 pixels for 81x81)
      radius_m = (half_max + 0.5) * resolution (e.g. 40.5 * res)
      clearance_m = radius_m + buffer_sep_m
      
    Guarantees:
      1. Complete footprint containment inside 50m block.
      2. Boundary separation gap of at least buffer_sep_m from block edge.
      3. Cross-split separation gap between differing block roles of at least 2 * buffer_sep_m (e.g. 1.0 m).
    """
    half_max = max_patch_size // 2
    clearance_x = (half_max + 0.5) * float(pixel_res_x) + float(buffer_sep_m)
    clearance_y = (half_max + 0.5) * float(pixel_res_y) + float(buffer_sep_m)
    return clearance_x, clearance_y


def pixel_to_world_center(c: int, r: int, transform: Affine) -> Tuple[float, float]:
    """
    Converts 0-indexed pixel grid location (col c, row r) to world coordinates (X, Y)
    using the rigorous pixel-center convention (+0.5 offset) in double precision (float64).
    """
    u = float(c) + 0.5
    v = float(r) + 0.5
    x = float(transform.c) + u * float(transform.a) + v * float(transform.b)
    y = float(transform.f) + u * float(transform.d) + v * float(transform.e)
    return x, y


def is_patch_contained_in_block(
    x: float,
    y: float,
    block_x: int,
    block_y: int,
    clearance_x: float,
    clearance_y: float,
    block_size_m: float = 50.0
) -> bool:
    """
    Tests whether an 81x81 patch centered at (x, y) is completely contained
    within block [block_x * 50, (block_x + 1) * 50] x [block_y * 50, (block_y + 1) * 50]
    with at least buffer_sep_m clearance on all four sides.
    """
    x_min = block_x * block_size_m
    x_max = (block_x + 1) * block_size_m
    y_min = block_y * block_size_m
    y_max = (block_y + 1) * block_size_m

    dist_left = x - x_min
    dist_right = x_max - x
    dist_bottom = y - y_min
    dist_top = y_max - y

    return (
        dist_left >= clearance_x and
        dist_right >= clearance_x and
        dist_bottom >= clearance_y and
        dist_top >= clearance_y
    )


def is_valid_pixel_value(val: float, nodata_val: Optional[float] = -3.4e38) -> bool:
    """Checks whether a scalar value is finite, not extreme, and not equal to nodata sentinel."""
    if not math.isfinite(val):
        return False
    if abs(val) > 1e6:
        return False
    if nodata_val is not None and abs(val - nodata_val) < 1e-4:
        return False
    return True


def load_and_validate_submap_rasters(
    base_dir: str,
    flight: str,
    sub_idx: int,
    map_types: List[str] = STANDARD_CHANNELS,
    load_ir: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Affine, Any, Dict[str, Any]]:
    """
    Unified, validated raster-loading engine shared across training, evaluation,
    normalization, and diagnostics.
    
    Guarantees:
    1. Preserves both internal/external raster masks and nodata sentinels (-3.4e38, -9999).
    2. Strictly verifies matching CRS, affine transform, dimensions, and pixel alignment across all channels and IR.
    3. Requires known projected CRS in metres and north-up orientation.
    4. Replaces invalid/masked pixels with np.nan (NEVER mean-imputed).
    """
    channel_arrays = []
    ref_transform = None
    ref_crs = None
    ref_shape = None
    ref_meta = None

    for m in map_types:
        tif_path = os.path.join(base_dir, flight, f'{m}_{sub_idx}.tif')
        if not os.path.exists(tif_path):
            raise FileNotFoundError(f"Input channel raster not found: {tif_path}")

        with rs.open(tif_path) as src:
            transform = src.transform
            crs = src.crs
            H, W = src.height, src.width
            meta = src.meta.copy()
            raw_data = src.read(1, masked=True)
            nodata = src.nodata

        validate_raster_geometry(transform, crs, W, H)

        if ref_transform is None:
            ref_transform = transform
            ref_crs = crs
            ref_shape = (H, W)
            ref_meta = meta
        else:
            # Rigorous spatial alignment validation
            if (H, W) != ref_shape:
                raise ValueError(
                    f"Dimension mismatch in {flight}_{sub_idx}: channel {m} is {H}x{W}, expected {ref_shape}"
                )
            if crs != ref_crs:
                raise ValueError(
                    f"CRS mismatch in {flight}_{sub_idx}: channel {m} has {crs}, expected {ref_crs}"
                )
            if (abs(transform.a - ref_transform.a) > 1e-3 or
                abs(transform.e - ref_transform.e) > 1e-3 or
                abs(transform.c - ref_transform.c) > 0.25 or
                abs(transform.f - ref_transform.f) > 0.25):
                raise ValueError(
                    f"Spatial alignment mismatch in {flight}_{sub_idx} between channels! "
                    f"Transform for {m} ({transform}) does not align with reference ({ref_transform}) within 0.25m."
                )

        # Preserve masks and nodata sentinels with NaN
        data_arr = np.array(raw_data.data, dtype=np.float32)
        if np.ma.is_masked(raw_data):
            data_arr[raw_data.mask] = np.nan
        if nodata is not None:
            data_arr[np.abs(data_arr - nodata) < 1e-4] = np.nan
        data_arr[np.abs(data_arr) > 1e6] = np.nan

        channel_arrays.append(data_arr)

    maps_tensor = torch.from_numpy(np.stack(channel_arrays, axis=0))

    ir_tensor = None
    if load_ir:
        ir_path = os.path.join(base_dir, flight, f'IR_{sub_idx}.tif')
        if not os.path.exists(ir_path):
            raise FileNotFoundError(f"IR target raster not found: {ir_path}")

        with rs.open(ir_path) as src_ir:
            ir_transform = src_ir.transform
            ir_crs = src_ir.crs
            ir_H, ir_W = src_ir.height, src_ir.width
            ir_raw = src_ir.read(1, masked=True)
            ir_nodata = src_ir.nodata

        validate_raster_geometry(ir_transform, ir_crs, ir_W, ir_H)

        if (ir_H, ir_W) != ref_shape:
            raise ValueError(f"IR target dimension mismatch in {flight}_{sub_idx}: {ir_H}x{ir_W} vs {ref_shape}")
        if ir_crs != ref_crs:
            raise ValueError(f"IR target CRS mismatch in {flight}_{sub_idx}: {ir_crs} vs {ref_crs}")
        if (abs(ir_transform.a - ref_transform.a) > 1e-3 or
            abs(ir_transform.e - ref_transform.e) > 1e-3 or
            abs(ir_transform.c - ref_transform.c) > 0.25 or
            abs(ir_transform.f - ref_transform.f) > 0.25):
            raise ValueError(
                f"IR target spatial alignment mismatch in {flight}_{sub_idx}! "
                f"Origin difference exceeds 0.25m tolerance (dx={abs(ir_transform.c - ref_transform.c):.3f}m, dy={abs(ir_transform.f - ref_transform.f):.3f}m)."
            )

        ir_arr = np.array(ir_raw.data, dtype=np.float32)
        if np.ma.is_masked(ir_raw):
            ir_arr[ir_raw.mask] = np.nan
        if ir_nodata is not None:
            ir_arr[np.abs(ir_arr - ir_nodata) < 1e-4] = np.nan
        ir_arr[np.abs(ir_arr) > 1e6] = np.nan

        ir_tensor = torch.from_numpy(ir_arr).unsqueeze(0)

    return maps_tensor, ir_tensor, ref_transform, ref_crs, ref_meta


def load_and_validate_meteorological_data(csv_path: str) -> torch.Tensor:
    """
    Loads meteorological observations using strict named feature selection and nonfinite validation.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Meteorological CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [c for c in MET_FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Meteorological CSV {csv_path} missing required columns: {missing}")

    vals = df[MET_FEATURE_NAMES].iloc[0].values.astype(np.float32)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Meteorological observations in {csv_path} contain nonfinite values: {vals}")
    return torch.from_numpy(vals)


def get_shared_eligible_centers(
    maps_tensor: torch.Tensor,
    labels_tensor: torch.Tensor,
    transform: Affine,
    role_dict: Dict[Tuple[int, int], str],
    target_role: str,
    max_patch_size: int = 81,
    block_size_m: float = 50.0,
    buffer_sep_m: float = 0.5,
    stride: Optional[int] = None,
    crs: Any = None,
    nodata_val: Optional[float] = -3.4e38,
    manifest_path: Optional[str] = None
) -> Tuple[List[Tuple[int, int]], List[Tuple[float, float]], str]:
    """
    Single source of truth for eligible evaluation and training patch center locations.
    Evaluates raw-value validity before any normalization.
    """
    C, H, W = maps_tensor.shape
    validate_raster_geometry(transform, crs, W, H)

    pixel_res_x = abs(transform.a)
    pixel_res_y = abs(transform.e)
    clearance_x, clearance_y = compute_required_clearance(
        pixel_res_x, pixel_res_y, max_patch_size=max_patch_size, buffer_sep_m=buffer_sep_m
    )

    half_max = max_patch_size // 2  # 40 for 81x81
    step = stride if stride is not None and stride > 0 else 1

    row_candidates = range(half_max, H - half_max, step)
    col_candidates = range(half_max, W - half_max, step)

    eligible_centers = []
    eligible_coords = []

    target_2d = labels_tensor[0] if labels_tensor.dim() == 3 else labels_tensor

    # Vectorized 81x81 footprint invalidity map (O(1) lookup per candidate instead of tensor slicing)
    invalid_2d = ~(torch.isfinite(maps_tensor).all(dim=0) & (torch.abs(maps_tensor) < 1e6).all(dim=0))
    if nodata_val is not None:
        invalid_2d |= (torch.abs(maps_tensor - nodata_val) < 1e-4).any(dim=0)
    invalid_float = invalid_2d.float().unsqueeze(0).unsqueeze(0)
    has_invalid_footprint = F.max_pool2d(
        invalid_float, kernel_size=max_patch_size, stride=1, padding=half_max
    )[0, 0] > 0

    for r in row_candidates:
        for c in col_candidates:
            x, y = pixel_to_world_center(c, r, transform)
            bx = math.floor(x / block_size_m)
            by = math.floor(y / block_size_m)
            b_key = (int(bx), int(by))

            if b_key not in role_dict:
                src_info = f" in manifest {manifest_path}" if manifest_path else ""
                raise KeyError(
                    f"Block {b_key} at UTM ({x:.2f}, {y:.2f}) is unassigned{src_info}! "
                    f"Silent fallback to train is prohibited."
                )

            block_role = role_dict[b_key]
            if block_role == 'excluded':
                continue

            if target_role != 'all':
                if target_role == 'train' and block_role != 'train':
                    continue
                elif target_role == 'val' and block_role != 'val':
                    continue
                elif target_role == 'test' and block_role != 'test':
                    continue

            if not is_patch_contained_in_block(x, y, int(bx), int(by), clearance_x, clearance_y, block_size_m):
                continue

            tgt_val = target_2d[r, c].item()
            if not is_valid_pixel_value(tgt_val, nodata_val):
                continue
            if tgt_val < -50.0 or tgt_val > 90.0:
                continue

            # Check 81x81 maximum input footprint validity via vectorized invalidity map
            if has_invalid_footprint[r, c]:
                continue

            eligible_centers.append((r, c))
            eligible_coords.append((x, y))

    coords_hash = compute_coords_hash(eligible_coords)
    return eligible_centers, eligible_coords, coords_hash


def validate_normalization_stats(
    stats: Dict[str, Any],
    expected_channels: Optional[List[str]] = STANDARD_CHANNELS,
    expected_manifest_hash: Optional[str] = None
) -> None:
    """
    Strictly validates normalization statistics:
    1. Requires manifest_hash whenever expected_manifest_hash is provided; omission FAILS.
    2. Enforces exact vector dimensions (5 channels, 8 meteorological features).
    3. Validates named meteorological feature order.
    4. Enforces finite values and strictly positive scales (> 1e-6).
    5. Validates geometry parameters.
    """
    required_keys = ['maps_mean', 'maps_std', 'met_mean', 'met_std', 'channels', 'met_features', 'geometry']
    for k in required_keys:
        if k not in stats:
            raise ValueError(f"Normalization statistics dictionary missing required key: '{k}'")

    channels = stats['channels']
    if expected_channels is not None and channels != expected_channels:
        raise ValueError(f"Normalization channel mismatch: expected {expected_channels}, got {channels}")

    if len(stats['maps_mean']) != 5 or len(stats['maps_std']) != 5:
        raise ValueError(
            f"Normalization maps statistics must have length exactly 5, "
            f"got mean={len(stats['maps_mean'])}, std={len(stats['maps_std'])}"
        )

    met_features = stats['met_features']
    if met_features != MET_FEATURE_NAMES:
        raise ValueError(
            f"Meteorological feature order mismatch in normalization stats! Expected: {MET_FEATURE_NAMES}, got: {met_features}"
        )

    if len(stats['met_mean']) != len(MET_FEATURE_NAMES) or len(stats['met_std']) != len(MET_FEATURE_NAMES):
        raise ValueError(
            f"Normalization meteorological statistics must have length {len(MET_FEATURE_NAMES)}, "
            f"got mean={len(stats['met_mean'])}, std={len(stats['met_std'])}"
        )

    maps_mean = np.array(stats['maps_mean'], dtype=np.float64)
    maps_std = np.array(stats['maps_std'], dtype=np.float64)
    met_mean = np.array(stats['met_mean'], dtype=np.float64)
    met_std = np.array(stats['met_std'], dtype=np.float64)

    if not np.all(np.isfinite(maps_mean)):
        raise ValueError("Normalization maps_mean contains non-finite values.")
    if not np.all(np.isfinite(maps_std)):
        raise ValueError("Normalization maps_std contains non-finite values.")
    if not np.all(np.isfinite(met_mean)):
        raise ValueError("Normalization met_mean contains non-finite values.")
    if not np.all(np.isfinite(met_std)):
        raise ValueError("Normalization met_std contains non-finite values.")

    if np.any(maps_std < 1e-6):
        bad_idx = np.where(maps_std < 1e-6)[0].tolist()
        bad_names = [channels[i] for i in bad_idx if i < len(channels)]
        raise ValueError(
            f"Normalization maps_std contains non-positive scale for channels: {bad_names} (values: {maps_std[bad_idx]})"
        )
    if np.any(met_std < 1e-6):
        bad_idx = np.where(met_std < 1e-6)[0].tolist()
        raise ValueError(f"Normalization met_std contains non-positive scale at indices: {bad_idx}")

    # Enforce manifest hash binding: omission MUST fail when expected_manifest_hash is provided
    if expected_manifest_hash is not None:
        if 'manifest_hash' not in stats or not stats['manifest_hash']:
            raise ValueError(
                f"Normalization stats is missing 'manifest_hash'! "
                f"Active experiment requires binding to manifest hash {expected_manifest_hash}."
            )
        if stats['manifest_hash'] != expected_manifest_hash:
            raise ValueError(
                f"Normalization stats manifest hash mismatch! "
                f"Expected: {expected_manifest_hash}, Found in stats: {stats['manifest_hash']}"
            )

    # Validate geometry
    geom = stats['geometry']
    if geom.get('block_size_m') != 50.0 or geom.get('max_patch_size') != 81 or geom.get('buffer_sep_m') != 0.5:
        raise ValueError(f"Normalization geometry settings mismatch: {geom}")


def verify_checkpoint_metadata(
    checkpoint_meta: Dict[str, Any],
    active_manifest_hash: str,
    active_norm_hash: str,
    active_size: Optional[int] = None,
    expected_channels: Optional[List[str]] = STANDARD_CHANNELS,
    active_geometry: Optional[Dict[str, Any]] = None,
    active_train_flights: Optional[List[str]] = None,
    legacy_mode: bool = False
) -> None:
    """
    Verifies checkpoint provenance against active experiment settings:
    1. Spatial size matching.
    2. Manifest and normalization hashes.
    3. Channel order and names.
    4. Geometry settings (block size, max patch size, buffer separation).
    5. Training flight identities.
    Rejects incompatible combinations unless legacy_mode is explicitly enabled.
    """
    if legacy_mode:
        print("[WARNING] LEGACY MODE ENABLED: Checkpoint provenance checks bypassed.")
        return

    if not checkpoint_meta:
        raise IncompatibleCheckpointError(
            "Checkpoint does not contain provenance metadata! "
            "Old checkpoints cannot be evaluated against new landscape splits without --legacy."
        )

    # 1. Spatial size verification
    if active_size is not None:
        ckpt_size = checkpoint_meta.get('spatial_size')
        if ckpt_size != active_size:
            raise IncompatibleCheckpointError(
                f"Checkpoint spatial size mismatch! Expected size {active_size}, but checkpoint was trained on size {ckpt_size}."
            )

    # 2. Manifest hash verification
    ckpt_manifest_hash = checkpoint_meta.get('manifest_hash')
    if not ckpt_manifest_hash or ckpt_manifest_hash != active_manifest_hash:
        raise IncompatibleCheckpointError(
            f"Checkpoint manifest hash mismatch! "
            f"Checkpoint was trained on manifest {ckpt_manifest_hash}, "
            f"but active experiment manifest is {active_manifest_hash}. "
            "Retraining required."
        )

    # 3. Normalization hash verification
    ckpt_norm_hash = checkpoint_meta.get('normalization_hash')
    if not ckpt_norm_hash or ckpt_norm_hash != active_norm_hash:
        raise IncompatibleCheckpointError(
            f"Checkpoint normalization hash mismatch! "
            f"Checkpoint was trained on normalization {ckpt_norm_hash}, "
            f"but active experiment normalization is {active_norm_hash}. "
            "Retraining required."
        )

    # 4. Channel verification
    if expected_channels is not None:
        ckpt_channels = checkpoint_meta.get('channels')
        if ckpt_channels != expected_channels:
            raise IncompatibleCheckpointError(
                f"Checkpoint channel mismatch: expected {expected_channels}, got {ckpt_channels}"
            )

    # 5. Geometry verification
    if active_geometry is not None:
        ckpt_geom = checkpoint_meta.get('geometry')
        if ckpt_geom != active_geometry:
            raise IncompatibleCheckpointError(
                f"Checkpoint geometry mismatch! Expected {active_geometry}, got {ckpt_geom}"
            )

    # 6. Training flights verification
    if active_train_flights is not None:
        ckpt_flights = sorted(checkpoint_meta.get('train_flights', []))
        if ckpt_flights != sorted(active_train_flights):
            raise IncompatibleCheckpointError(
                f"Checkpoint training flight identities mismatch!"
            )
