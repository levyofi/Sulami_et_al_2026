import argparse
import json
import os
import pickle
import sys
import time
import rasterio
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_here))
if _here not in sys.path:
    sys.path.insert(0, _here)

from spatial_geometry import get_shared_eligible_centers


class DummyDataset:
    pass


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Dataset":
            return DummyDataset
        return super().find_class(module, name)


def main():
    parser = argparse.ArgumentParser(description="Precompute eligible test-block centers (stride 5).")
    parser.add_argument("--manifest", default=os.path.join(_repo_root, "data", "metadata", "spatial_split_manifest.json"))
    parser.add_argument("--testset_pkl", default=os.path.join(_repo_root, "data", "cache", "verified_testset.pkl"))
    parser.add_argument("--output_pkl", default=os.path.join(_repo_root, "data", "cache", "test_eligible_indices_stride5.pkl"))
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    role_dict = {(b["bx"], b["by"]): b["role"] for b in manifest}

    with open(args.testset_pkl, "rb") as f:
        ts = CustomUnpickler(f).load()

    data_items = ts["data"] if isinstance(ts, dict) else ts.data
    crs = rasterio.crs.CRS.from_epsg(32636)

    test_coords, test_sub_indices, test_flights, test_submap_names, test_targets, test_shades = [], [], [], [], [], []
    t0 = time.time()
    for idx, item in enumerate(data_items):
        raw_maps, _, labels, transform = item[:4]
        if len(item) >= 6:
            flight_name = item[4]
            sub_num = int(item[5])
        else:
            test_list = ts["test_flights"] if isinstance(ts, dict) else ts.test_list
            flight_name = test_list[idx // 5]
            sub_num = (idx % 5) + 1
        submap_name = f"{flight_name}_{sub_num}"

        centres, _, _ = get_shared_eligible_centers(
            maps_tensor=raw_maps,
            labels_tensor=labels,
            transform=transform,
            role_dict=role_dict,
            target_role="test",
            max_patch_size=81,
            block_size_m=50.0,
            buffer_sep_m=0.5,
            stride=args.stride,
            crs=crs,
            manifest_path=args.manifest,
        )
        ir = labels[0] if labels.dim() == 3 else labels
        valid = ir[torch.isfinite(ir) & (ir > -100.0)]
        sub_mean = float(valid.mean().item()) if len(valid) > 0 else 0.0
        shade_channel = raw_maps[1]
        for r, c in centres:
            test_coords.append((idx, r, c))
            test_sub_indices.append(idx)
            test_flights.append(flight_name)
            test_submap_names.append(submap_name)
            test_targets.append(float(ir[r, c].item() - sub_mean))
            test_shades.append(bool(shade_channel[r, c].item() > 0.5))

    bundle = {
        "coords": test_coords,
        "sub_indices": test_sub_indices,
        "flights": test_flights,
        "submap_names": test_submap_names,
        "targets": test_targets,
        "shades": test_shades,
        "stride": args.stride,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_pkl)), exist_ok=True)
    with open(args.output_pkl, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {args.output_pkl} ({len(test_coords):,} test pixels in {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
