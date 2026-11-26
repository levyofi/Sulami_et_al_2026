"""Score the final physical model (without / with lateral exchange) against
the drone thermal maps on the exact same 437,449 stride-sampled bare-ground
pixels from the CNN's 30% terrain-stratified 50 x 50 m test blocks across all
10 held-out test flights (50 open / 47 shaded submaps; 27 midday shaded).

Two scorings are written per submap and microhabitat (open / shade / all):
  offset = eq2_open  open-ground-centered error matching main-text Eq. 2
                     (centering both predicted and observed values on each
                     submap's evaluated flat open bare-ground mean:
                     SHD = 0, H < 0.20 m; fallback to all SHD = 0 if < 50 px)
  offset = none      raw uncentered absolute temperature errors

When the CNN test-block summary CSV (per_submap_rmse_reanchored_self_anchored.csv)
is available, also builds matched_2d_vs_cnn_27submaps.csv comparing 1D, 2D, and
CNN (4.65 m / 31 px tile) on the exact same 27 midday shaded submaps.

Usage:
    python code/physical_model/scripts/evaluate_errors.py \
        [--pred_root code/physical_model/predictions] \
        [--testset_pkl data/cache/verified_testset.pkl] \
        [--test_indices_pkl data/cache/test_eligible_indices_stride5.pkl] \
        [--cnn_csv data/dnn_evaluation_outputs/per_submap_rmse_reanchored_self_anchored.csv]
"""
import argparse
import os
import pickle
import numpy as np
import pandas as pd
import rasterio as rs

HERE = os.path.dirname(os.path.abspath(__file__))
PHYS_CODE_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(os.path.dirname(PHYS_CODE_DIR))


class DummyDataset:
    pass


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Dataset":
            return DummyDataset
        return super().find_class(module, name)


def load_testset(testset_pkl: str):
    """Load verified_testset.pkl (dict format or legacy Dataset object)."""
    with open(testset_pkl, "rb") as f:
        ts = CustomUnpickler(f).load()
    if isinstance(ts, dict):
        test_list = ts["test_list"]
        ts_data = ts["data"]
    else:
        test_list = ts.test_list
        ts_data = ts.data
    return test_list, ts_data


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate 1D vs. 2D physical model on CNN 30% test-block bare-ground pixels."
    )
    parser.add_argument(
        "--pred_root",
        default=os.environ.get("PRED_ROOT", os.path.join(PHYS_CODE_DIR, "predictions")),
        help="Directory containing no_lateral/ and with_lateral/ GeoTIFF predictions.",
    )
    parser.add_argument(
        "--testset_pkl",
        default=os.path.join(REPO_ROOT, "data", "cache", "verified_testset.pkl"),
        help="Path to verified_testset.pkl.",
    )
    parser.add_argument(
        "--test_indices_pkl",
        default=os.path.join(REPO_ROOT, "data", "cache", "test_eligible_indices_stride5.pkl"),
        help="Path to test_eligible_indices_stride5.pkl.",
    )
    parser.add_argument(
        "--cnn_csv",
        default=os.path.join(
            REPO_ROOT, "data", "dnn_evaluation_outputs", "per_submap_rmse_reanchored_self_anchored.csv"
        ),
        help="Optional CNN per-submap evaluation CSV to produce matched_2d_vs_cnn_27submaps.csv.",
    )
    args = parser.parse_args()

    models = {
        "Physical, no lateral": lambda fl, sub: os.path.join(args.pred_root, "no_lateral", f"{fl}_{sub}.tif"),
        "Physical, with lateral": lambda fl, sub: os.path.join(args.pred_root, "with_lateral", f"{fl}_{sub}.tif"),
    }

    test_list, ts_data = load_testset(args.testset_pkl)
    with open(args.test_indices_pkl, "rb") as f:
        tc = pickle.load(f)

    coords = tc["coords"]  # (N, 3): sub_idx, r, c
    shades_tc = np.asarray(tc["shades"], dtype=bool)

    cached = []
    sidx = 0
    for fl in test_list:
        for sub in range(1, 6):
            maps, met, labels, transform = ts_data[sidx]
            obs = labels[0].numpy().astype(float) if labels.dim() == 3 else labels.numpy().astype(float)
            h_map = maps[0].numpy().astype(float)
            sel = coords[:, 0] == sidx
            rr = coords[sel, 1]
            cc = coords[sel, 2]
            hr = int(fl.split("_")[2][:2])
            dp = "Morning" if hr in (6, 7) else ("Evening" if hr in (17, 18) else "Noon")
            cached.append(
                dict(
                    flight=fl,
                    sub=sub,
                    daypart=dp,
                    rr=rr,
                    cc=cc,
                    obs_s5=obs[rr, cc],
                    h_s5=h_map[rr, cc],
                    sh_s5=shades_tc[sel],
                )
            )
            sidx += 1

    rows = []
    contrasts = []
    for name, pathf in models.items():
        for it in cached:
            f = pathf(it["flight"], it["sub"])
            if not os.path.exists(f):
                print("missing:", f)
                continue
            with rs.open(f) as src:
                pred = src.read(1).astype(float)
            if np.nanmean(pred) > 150:
                pred -= 273.15
            p_s5 = pred[it["rr"], it["cc"]]
            o_s5 = it["obs_s5"]
            ok = np.isfinite(p_s5) & np.isfinite(o_s5)
            p_s5 = p_s5[ok]
            o_s5 = o_s5[ok]
            sh_s5 = it["sh_s5"][ok]
            h_s5 = it["h_s5"][ok]

            op_ref = (~sh_s5) & (h_s5 < 0.20)
            if op_ref.sum() < 50:
                op_ref = ~sh_s5
            off_eq2 = float((p_s5[op_ref] - o_s5[op_ref]).mean())

            if it["daypart"] == "Noon" and sh_s5.sum() > 0:
                contrasts.append(
                    dict(
                        model=name,
                        flight=it["flight"],
                        submap=it["sub"],
                        pred_contrast=float(p_s5[op_ref].mean() - p_s5[sh_s5].mean()),
                        obs_contrast=float(o_s5[op_ref].mean() - o_s5[sh_s5].mean()),
                    )
                )

            for oname, off in (("eq2_open", off_eq2), ("none", 0.0)):
                for hab, hm in (("open", ~sh_s5), ("shade", sh_s5), ("all", np.ones_like(sh_s5, dtype=bool))):
                    n = int(hm.sum())
                    if n == 0:
                        continue
                    e = (p_s5[hm] - off) - o_s5[hm]
                    rows.append(
                        dict(
                            model=name,
                            offset=oname,
                            flight=it["flight"],
                            submap=it["sub"],
                            daypart=it["daypart"],
                            microhabitat=hab,
                            N=n,
                            offset_C=off,
                            ME=float(e.mean()),
                            MAE=float(np.abs(e).mean()),
                            MSE=float((e ** 2).mean()),
                        )
                    )

    df = pd.DataFrame(rows)
    out_targets = [
        os.path.join(REPO_ROOT, "data", "physical_model_outputs"),
        os.path.join(REPO_ROOT, "code", "statistical_analysis", "data"),
    ]
    for d in out_targets:
        os.makedirs(d, exist_ok=True)
        df.to_csv(os.path.join(d, "errors_per_submap.csv"), index=False)

    summ = (
        df.groupby(["offset", "microhabitat", "model"])
        .agg(
            submaps=("MSE", "size"),
            pixels=("N", "sum"),
            ME=("ME", "mean"),
            MAE=("MAE", "mean"),
            median_MSE=("MSE", "median"),
            mean_MSE=("MSE", "mean"),
        )
        .round(3)
    )
    summ.to_csv(os.path.join(REPO_ROOT, "data", "physical_model_outputs", "errors_summary.csv"))

    pd.set_option("display.width", 250)
    print(summ.to_string())

    # Midday flat-open minus shaded contrasts (Table S5 caption)
    if contrasts:
        cdf = pd.DataFrame(contrasts)
        print("\nMidday flat-open minus shaded contrast (N = 27 submaps):")
        for mname, grp in cdf.groupby("model"):
            print(
                f"  {mname:24s}: pred = {grp['pred_contrast'].mean():.2f} +/- {grp['pred_contrast'].std(ddof=1):.2f} C "
                f"(obs = {grp['obs_contrast'].mean():.2f} +/- {grp['obs_contrast'].std(ddof=1):.2f} C)"
            )

    # Non-calibration 8 flights check (Discussion Section 4.4)
    p_noncal = df[
        (df["offset"] == "eq2_open")
        & (df["microhabitat"] == "shade")
        & (~df["flight"].isin(["Zeelim_23.9.19_1410", "Zeelim_23.9.19_1510"]))
    ]
    if not p_noncal.empty:
        piv = p_noncal.pivot(index=["flight", "submap"], columns="model", values="MSE").dropna()
        n_imp = int((piv["Physical, with lateral"] < piv["Physical, no lateral"]).sum())
        print(
            f"\nNon-calibration 8 flights (shaded, eq2_open): lowered in {n_imp}/{len(piv)} submaps, "
            f"mean MSE {piv['Physical, no lateral'].mean():.2f} -> {piv['Physical, with lateral'].mean():.2f} C^2"
        )

    # Build matched_2d_vs_cnn_27submaps.csv directly from eq2_open midday shade + CNN 4.65 m (31 px)
    if args.cnn_csv and os.path.exists(args.cnn_csv):
        cnn = pd.read_csv(args.cnn_csv)
        c31 = cnn[cnn["spatial_size"] == 31].copy()
        c31["submap_id"] = c31["submap"].astype(str)
        c31["mse_shade"] = c31["rmse_shade"] ** 2
        c31_agg = c31.groupby("submap_id", as_index=False).agg(
            mse_cnn=("mse_shade", "mean"),
            cnn_n=("n_shade", "first"),
        )

        p_mid = df[(df["offset"] == "eq2_open") & (df["microhabitat"] == "shade") & (df["daypart"] == "Noon")].copy()
        p_mid["submap_id"] = p_mid["flight"] + "_" + p_mid["submap"].astype(str)
        p1 = p_mid[p_mid["model"] == "Physical, no lateral"][["flight", "submap_id", "N", "MSE", "ME"]].rename(
            columns={"N": "n_shade", "MSE": "mse_1d", "ME": "me_1d"}
        )
        p2 = p_mid[p_mid["model"] == "Physical, with lateral"][["submap_id", "MSE", "ME"]].rename(
            columns={"MSE": "mse_2d", "ME": "me_2d"}
        )
        matched = p1.merge(p2, on="submap_id", how="inner").merge(c31_agg, on="submap_id", how="inner")
        matched = matched.sort_values("submap_id").reset_index(drop=True)

        for out_dir in (
            os.path.join(REPO_ROOT, "data", "physical_model_outputs"),
            os.path.join(REPO_ROOT, "code", "statistical_analysis", "results"),
        ):
            os.makedirs(out_dir, exist_ok=True)
            matched.to_csv(os.path.join(out_dir, "matched_2d_vs_cnn_27submaps.csv"), index=False)

        print(
            f"\nSaved matched_2d_vs_cnn_27submaps.csv (N={len(matched)}, pixels={int(matched['n_shade'].sum())}): "
            f"1D={matched['mse_1d'].mean():.2f}+/-{matched['mse_1d'].std(ddof=1):.2f}, "
            f"2D={matched['mse_2d'].mean():.2f}+/-{matched['mse_2d'].std(ddof=1):.2f}, "
            f"CNN(4.65m)={matched['mse_cnn'].mean():.2f}+/-{matched['mse_cnn'].std(ddof=1):.2f} "
            f"(CNN < 2D in {int((matched['mse_cnn'] < matched['mse_2d']).sum())}/{len(matched)})"
        )


if __name__ == "__main__":
    main()
