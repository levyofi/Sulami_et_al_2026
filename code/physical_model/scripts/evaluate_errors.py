"""Score the final physical model (with / without lateral exchange) against
the drone thermal maps on the 50 m test-block protocol.

Two scorings are written per submap and habitat (open / shade / all):
  offset = none      absolute errors
  offset = far_open  a per-submap constant (mean of prediction minus observation over open
                     test-block pixels more than 2 m from any shade) is removed first.

Usage: python code/physical_model/scripts/evaluate_errors.py
"""
import hashlib
import os
import pickle
import numpy as np
import pandas as pd
import rasterio as rs
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))


class DummyDataset:
    pass


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Dataset":
            return DummyDataset
        return super().find_class(module, name)


def compute_test_block_mask(transform, H, W, block_size_m=50, buffer_size_m=6):
    """50 m Cartesian blocks with 6 m inner buffer (MD5 < 15)."""
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    x = transform.c + j * transform.a + i * transform.b
    y = transform.f + j * transform.d + i * transform.e
    block_x = np.floor(x / block_size_m).astype(int)
    block_y = np.floor(y / block_size_m).astype(int)
    unique_blocks = np.unique(np.stack([block_x.flatten(), block_y.flatten()], axis=1), axis=0)
    test_mask = np.zeros((H, W), dtype=bool)
    for bx, by in unique_blocks:
        b_hash = int(hashlib.md5(f"{bx}_{by}".encode()).hexdigest(), 16) % 100
        if b_hash < 15:
            b_mask = (block_x == bx) & (block_y == by)
            dist_x = np.minimum(x - bx * block_size_m, (bx + 1) * block_size_m - x)
            dist_y = np.minimum(y - by * block_size_m, (by + 1) * block_size_m - y)
            test_mask |= b_mask & (dist_x >= buffer_size_m) & (dist_y >= buffer_size_m)
    return test_mask


models = {
    "Physical, no lateral": lambda fl, sub: os.path.join(ROOT, "predictions", "no_lateral", f"{fl}_{sub}.tif"),
    "Physical, with lateral": lambda fl, sub: os.path.join(ROOT, "predictions", "with_lateral", f"{fl}_{sub}.tif"),
}

testset_pkl = os.environ.get("TESTSET_PKL", os.path.join(REPO, "data", "cache", "verified_testset.pkl"))
with open(testset_pkl, "rb") as f:
    ds = CustomUnpickler(f).load()

ts_data = ds["data"] if isinstance(ds, dict) else ds.data
test_flights = ds["test_flights"] if isinstance(ds, dict) else ds.test_list

cached = []
for idx, item in enumerate(ts_data):
    maps, met, labels, transform = item[:4]
    fl = item[4] if len(item) >= 6 else test_flights[idx // 5]
    sub = int(item[5]) if len(item) >= 6 else (idx % 5) + 1
    true_map = labels[0].numpy() if labels.dim() == 3 else labels.numpy()
    shade = maps[1].numpy().astype(bool)
    H, W = true_map.shape
    test = compute_test_block_mask(transform, H, W)
    far = ~shade & (ndimage.distance_transform_edt(~shade) * 0.1556 > 2.0)
    hr = int(fl.split("_")[2][:2])
    dp = "Morning" if hr in (6, 7) else ("Evening" if hr in (17, 18) else "Noon")
    cached.append(dict(flight=fl, sub=sub, true_map=true_map, shade=shade, test=test, far=far, daypart=dp))

rows = []
for name, pathf in models.items():
    for it in cached:
        f = pathf(it["flight"], it["sub"])
        if not os.path.exists(f):
            continue
        pred = rs.open(f).read(1).astype(float)
        if np.nanmean(pred) > 150:
            pred -= 273.15
        ok = np.isfinite(pred) & np.isfinite(it["true_map"])
        tb = ok & it["test"]
        offs = {"none": 0.0}
        fo = tb & it["far"]
        if fo.sum() >= 100:
            offs["far_open"] = float((pred[fo] - it["true_map"][fo]).mean())
        for oname, off in offs.items():
            for hab, hm in (("open", ~it["shade"]), ("shade", it["shade"]), ("all", np.ones_like(it["shade"]))):
                m = tb & hm
                n = int(m.sum())
                if n == 0:
                    continue
                e = pred[m] - off - it["true_map"][m]
                rows.append(
                    dict(
                        model=name, offset=oname, flight=it["flight"], submap=it["sub"],
                        daypart=it["daypart"], microhabitat=hab, N=n, offset_C=off,
                        ME=e.mean(), MAE=np.abs(e).mean(), MSE=(e ** 2).mean(),
                    )
                )

df = pd.DataFrame(rows)
err_dir = os.path.join(ROOT, "errors")
os.makedirs(err_dir, exist_ok=True)
df.to_csv(os.path.join(err_dir, "errors_per_submap.csv"), index=False)
if not df.empty:
    summ = (
        df.groupby(["offset", "microhabitat", "model"])
        .agg(submaps=("ME", "size"), pixels=("N", "sum"), ME=("ME", "mean"), MAE=("MAE", "mean"), median_MSE=("MSE", "median"), mean_MSE=("MSE", "mean"))
        .round(3)
    )
    summ.to_csv(os.path.join(err_dir, "errors_summary.csv"))
    pd.set_option("display.width", 250)
    print(summ.to_string())
