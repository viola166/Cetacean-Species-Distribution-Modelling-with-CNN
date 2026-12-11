from cnn.model import SpeciesCNN
from data.prepareDataset import prepare_data, get_num_in_channels
from data.prepareGridData import NUMBER_OF_PIXELS_PER_PATCH
from data.OceanData import OceanData
from pathlib import Path
import json
import xarray as xr
import pandas as pd
import matplotlib
import numpy as np
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt


def channel_names_from(channel_dss):
    # ASSUMPTION: channel order in X follows channel_dss iteration order
    # (kind -> data_vars). Check this against how prepare_data stacks channels.
    return [f"{kind}/{var}" for kind, ds in channel_dss.items() for var in ds.data_vars]

def plot_sample_patches(ds, idx, names=None, species_names=None,
                        cmap="RdBu_r", max_cols=8, has_mask=False):
    x = ds.X[idx]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    if has_mask:
        C = x.shape[0] // 2
        vals, masks = x[:C], x[C:]
    else:
        C = x.shape[0]
        vals = x
        masks = np.isfinite(x).astype(float)       # only NaNs count as invalid

    names = names if names is not None and len(names) == C else [f"ch{c}" for c in range(C)]

    ncols = min(C, max_cols)
    nrows = -(-C // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.4 * nrows), squeeze=False)

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("lightgrey")

    for c in range(C):
        ax = axes[divmod(c, ncols)]
        img = np.ma.masked_where(masks[c] < 0.5, vals[c])
        lim = np.abs(img.compressed()).max() if img.count() else 1.0
        im = ax.imshow(img, cmap=cmap_obj, vmin=-lim, vmax=lim, origin="lower")
        ax.set_title(names[c], fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    for ax in axes.ravel():
        if not ax.has_data():
            ax.axis("off")

    meta = ds.meta.iloc[idx]
    y = np.asarray(ds.Y[idx]); w = float(np.asarray(ds.W[idx])[0])
    sp = np.flatnonzero(y > 0)
    sp_txt = [species_names[s] for s in sp] if species_names is not None else sp.tolist()
    fig.suptitle(f"#{idx}  lat={meta.latitude:.2f} lon={meta.longitude:.2f} "
                 f"t={meta.time}  w={w:.2f}\nspecies: {sp_txt}", fontsize=10)
    fig.tight_layout()
    return fig


# for testing purposes, only use fraction of the dataset
# grid_data_accessor = OceanData(kinds=["ph", "salinity", "sst_low", "chlorophyll", "geo_velocity", "oxygen", "wind", "bathymetry", "dist_to_coast", "fsle", "sst_anomaly", "eddy_kinetic_e", "thermal_fronts", "thermal_front_freq"], refresh = False)
kinds = ["ph","salinity", "sst_low", "geo_velocity", "chlorophyll", "oxygen", "wind", "bathymetry", "fsle", "sst_anomaly", "thermal_fronts", "thermal_front_freq", "eddy_kinetic_e", "dist_to_coast"]
# kinds = ["chlorophyll"]
grid_data_accessor = OceanData(kinds=kinds, refresh=False)
channel_dss = grid_data_accessor.fetch_data()
for kind, ds in channel_dss.items():
    print(kind)
    grid_data_accessor.get_feature_map(kind=kind, time_index=0)
    for var in ds.data_vars:
        print(f"  {var}: {ds[var].dims} {ds[var].shape}")

skew_eps=1e-3
batch_size=64
splits_processed = prepare_data(channel_dss=channel_dss, skew_eps=skew_eps, batch_size=batch_size, incl_mask_channels=True, cache_dir="output/preprocessed_masks", refresh=False)
# data, loaders, pi, transforms, n_stats

names = channel_names_from(channel_dss)
rng = np.random.default_rng(0)

# n_folds = 0
for i, (data, loaders, pi, transforms, n_stats) in enumerate(splits_processed):
    # n_folds += 1
    # print(f"fold {i}: splits = { {k: tuple(v.X.shape) for k, v in data.items()} }")
    # for split, ds in data.items():
    #     n = len(ds.X)
    #     if n == 0:
    #         print(f"  {split}: 0 samples, nothing to plot")
    #         continue
    #     for idx in rng.choice(n, size=min(3, n), replace=False):
    #         names = list(n_stats.keys())          # same order make_patches stacks them (your channel_order)
    #         fig = plot_sample_patches(ds, idx, names=names)
    #         fig.savefig(f"fold{i}_{split}_{idx}.png", dpi=120)
    #         plt.close(fig)

    in_channels = get_num_in_channels(data)

    model = SpeciesCNN(in_channels=in_channels, head_hidden=0)

    run_dir = Path(f"runs/run26/nnpu_split_{i}")
    run_dir.mkdir(parents=True, exist_ok=True)

    model.preproc = {
        "transforms": transforms,                                   # {var: kind} from remove_skewness
        "stats": {name: {v: [float(m), float(s)] for v, (m, s) in d.items()}
                    for name, d in n_stats.items()},
        "patch_size": NUMBER_OF_PIXELS_PER_PATCH,
        "chl_lead_weeks": 12,
        "channel_order": list(n_stats.keys()),      # variable names in the exact order make_patches stacks them
        "use_mask": False,
        "skew_eps": skew_eps,
        "batch_size": batch_size,
    }

    model.train_sdm(loaders, pi=pi, loss_type="nnpu", run_dir=run_dir)

    test_auc = model.evaluate_sdm(loaders["test"])          # evaluate once, after model selection
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(test_auc, f, indent=2)

    test_boyce = model.evaluate_boyce(loaders["test"])      # <-- new
    with open(run_dir / "test_boyce.json", "w") as f:
        json.dump(test_boyce, f, indent=2)

print("folds seen:", n_folds)

rows = []
for p in sorted(Path("runs/run26").glob("nnpu_split_*/test_metrics.json")):
    m = json.load(open(p))
    m["split"] = p.parent.name
    rows.append(m)

df = pd.DataFrame(rows).set_index("split")
print(df)                                   # per-fold table
print(df.agg(["mean", "std", "min", "max"]).T)   # summary per metric
