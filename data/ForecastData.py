from data.OceanData import DatasetSpec, OceanData
from datetime import date
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data.prepareGridData import preprocess_channel, lag_time, ds_to_tensor
from data.prepareCSVData import SPECIES_LIST
from data.prepareGridData import CHL_LAG


class ForecastData(OceanData):
    ### Adapted registry with forcast dataset locations ###
    REGISTRY = {
        "ph": DatasetSpec(
            short_name="ph",
            source="cmems",
            location="cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m",
            names=("Sea Water pH Reported on Total Scale",),
            variables=("ph",),
            frequency="monthly",
            options={
                "train_spec": OceanData.REGISTRY["ph"],
            },
        ),
        "salinity": DatasetSpec(
            short_name="salinity",
            source="cmems",
            location="cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m",  # verify with cm.describe()
            names=("Sea Water Salinity",),
            variables=("so",),
            frequency="daily",
            options={
                "train_spec": OceanData.REGISTRY["salinity"],
            },
        ),
        "sst_low": DatasetSpec(
            short_name="sst_low",
            source="cmems",
            location="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
            names=("Foundation Sea Surface Temperature",),
            variables=("analysed_sst",),
            frequency="daily",
            options={
                "train_spec": OceanData.REGISTRY["sst_low"],
            },
        ),
        "geo_velocity": DatasetSpec(
            short_name="geo_velo",
            source="cmems",
            location="cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D",
            names=(
                "Absolut East-West Geostrophic Velocity", 
                "Absolut North-South Geostrophic Velocity", 
                "Anomaly East-West Geostrophic Velocity",
                "Anomaly North-South Geostrophic Velocity"
            ),
            variables=("ugos", "vgos", "ugosa", "vgosa"),
            frequency="daily",
            options={
                "function": "get_geo_speed",
                "train_spec": OceanData.REGISTRY["geo_velocity"],
            },
        ),
        "chlorophyll": DatasetSpec(
            short_name="chl",
            source="cmems",
            location="cmems_obs-oc_atl_bgc-plankton_my_l4-gapfree-multi-1km_P1D", #"cmems_obs-oc_atl_bgc-plankton_nrt_l4-gapfree-multi-1km_P1D",
            names=("Mass Concentration of Chlorophyll-a in Sea Water",),
            variables=("CHL",),
            frequency="daily",
            options={
                "time_offset": 84,
                "train_spec": OceanData.REGISTRY["chlorophyll"],
            },
        ),
        "oxygen": DatasetSpec(
            short_name="o2",
            source="cmems",
            location="cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m",
            names=("Mole Concentration of Dissolved Molecular Oxygen in Sea Water",),
            variables=("o2",),
            frequency="daily",
            options={
                "train_spec": OceanData.REGISTRY["oxygen"],
            },
        ),
        "wind": DatasetSpec(
            short_name="wind",
            source="cmems",
            location="cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H",
            names=("Sea Surface East-West Wind Speed", "Sea Surface North-South Wind Speed"),
            variables=("eastward_wind", "northward_wind"),
            frequency="hourly",
            options={
                "function": "get_wind_speed",
                "train_spec": OceanData.REGISTRY["wind"],
            },
        ),
        "bathymetry": DatasetSpec(
            short_name="bathymetry",
            source="opendap",
            location="https://dap.ceda.ac.uk/"
                        "thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc",
            names=("Bathymetry",),
            variables=("elevation",),
            frequency=None,
        ),
        "fsle": DatasetSpec(
            short_name="fsle",
            source="opendap",
            location="http://tds-odatis.aviso.altimetry.fr/"
                    "thredds/dodsC/dataset-duacs-dt-global-allsat-madt-fsle",
            names=("FSLE",),
            variables=("fsle_max",),
            frequency=None,
        ),
        "sst_anomaly": DatasetSpec(
            short_name="sst_a",
            source="cmems",
            location="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
            names=("Sea Surface Temperature Anomaly",),
            variables=("analysed_sst",),
            frequency="daily",
            # define hyperparameters for climatological means here
            options={
                "clim_period": ("1981-10-01T00:00:00", "2026-03-31T00:00:00"),
                "function": "get_sst_anomaly", 
                "function_kwargs": {
                    "frequency": "day",
                    "train_spec": OceanData.REGISTRY["sst_anomaly"],
                },
                "train_spec": OceanData.REGISTRY["sst_anomaly"],
            },
        ),
        "thermal_fronts": DatasetSpec(
            short_name="thermal_fronts",
            source="cmems",
            location="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
            names=("Distance to Thermal Fronts", "Density of Thermal Fronts", "Gradient of Thermal Fronts"),
            variables=("analysed_sst",),
            frequency="daily",
            options={
                "wide_bbox": (-27.5, -23.5, 35.8, 39.8),                       # necessary margin to compute CCA, always required (for standard bbox that is to small)
                "function" : "get_front_channels",
                "train_spec": OceanData.REGISTRY["thermal_fronts"],
                "function_kwargs": {
                    "channel": "distance",                                     # choose one channel to prevent overfitting
                }
            },
        ),
        "thermal_front_freq": DatasetSpec(
            short_name="thermal_fronts",
            source="cmems",
            location="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
            names=("Frequency of Thermal Fronts",),
            variables=("analysed_sst",),
            options={
                "time_offset": 30,
                "wide_bbox": (-27.5, -23.5, 35.8, 39.8),
                "function": "get_front_frequency",
                "function_kwargs": {
                    "window": 30,
                    "smooth_sigma": 1.0,
                },
                "train_spec": OceanData.REGISTRY["thermal_front_freq"],
            },
        ),
        "eddy_kinetic_e": DatasetSpec(
            short_name="eke",
            source="cmems",
            location="cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D",
            names=(
                "Eddy Kinetic Energy",
            ),
            variables=("ugos", "vgos"),
            frequency="daily",
            # define hyperparameters for subset and climatological means here
            options={
                "clim_period": ("1993-01-01T00:00:00", "2026-01-16T00:00:00"),
                "function": "get_eke", 
                "function_kwargs": {
                    "frequency": "day",
                    "train_spec": OceanData.REGISTRY["eddy_kinetic_e"], 
                },
                "train_spec": OceanData.REGISTRY["eddy_kinetic_e"],
            },
        ),
        "sst_high": DatasetSpec(
            short_name="sst_high",
            source="ifremer_sst",
            location="https://tds0.ifremer.fr/thredds/catalog/",
            names=("Merged High-Resolution SST composite",),
            variables=None,
            frequency=None,
            options={
                "train_spec": OceanData.REGISTRY["sst_high"],
            },
        ),
        "dist_to_coast": DatasetSpec(
            short_name="d_coast",
            source="opendap",
            location="https://dap.ceda.ac.uk/"
                        "thredds/dodsC/bodc/gebco/global/gebco_2026/sub_ice_topography_bathymetry/netcdf/GEBCO_2026_sub_ice.nc",
            names=("Distance to Coast",),
            variables=("elevation",),
            frequency=None,
            options={
                "function": "get_dist_to_coast",
            },
        )
    }

    def __init__(self, kinds, start_dt=date.today().isoformat(), end_dt=date.today().isoformat(), **kwargs):
        super().__init__(kinds, start_dt=start_dt, end_dt=end_dt, **kwargs)
        # forecast-specific setup here, after the base class has built self.specs
    
    def target_date(self, kind):
        d = pd.Timestamp(self.end_dt)
        return d - CHL_LAG if kind == "chlorophyll" else d


    @torch.no_grad()
    def visualize(self, model, time=None, ocean_kind=None, row_batch=8,
                  per_map_scale=True, save_path=None, targets=None):
        """Render one probability map per species for the given forecast time."""
        pre = model.preproc
        size = pre["patch_size"]
        half = size // 2
        time = pd.Timestamp(time if time is not None else self.end_dt)
        order = pre["channel_order"]                 # kinds, in training order
        channel_dss = self.fetch_data()

        # 1) preprocess exactly like training, then take one time slice per dataset
        blocks, ocean = [], None
        for kind in order:
            ds = channel_dss[kind]
            stats = {v: tuple(ms) for v, ms in pre["stats"][kind].items()}
            missing = [v for v in stats if v not in ds.data_vars]
            if missing:
                print(f"[{kind}] missing {missing}; dataset has {list(ds.data_vars)}")
            ds = ds[list(stats)]

            norm_ds, mask_ds = preprocess_channel(
                ds, pre["transforms"][kind], stats, pre["skew_eps"])

            # t = lag_time(norm_ds, time, list(norm_ds.data_vars))      # CHL lag handled here
            sels = []
            for d in (norm_ds, mask_ds):
                if "time" not in d.dims:
                    d = d.expand_dims("time")
                sels.append(ds_to_tensor(d))      # (1, C_k, H, W)
            vals, masks = sels

            blocks.append(vals)
            if pre["use_mask"]:
                blocks.append(masks)                                  # same interleaving as make_patches

            if kind == (ocean_kind or order[0]):                      # land mask for plotting
                ocean = masks[0, 0].numpy().astype(bool)

        x = torch.cat(blocks, dim=1)                                  # (1, C, H, W)
        assert x.shape[1] == model.in_channels, (x.shape[1], model.in_channels)
        _, C, H, W = x.shape

        # 2) zero-pad (= off-grid -> 0 in extract_patch), then slide a window over all pixels
        xp = F.pad(x, (half, half, half, half), value=0.0)
        win = xp.unfold(2, size, 1).unfold(3, size, 1)                # (1, C, H, W, size, size)

        model.eval()
        device = next(model.parameters()).device
        out = []
        for i in range(0, H, row_batch):
            p = win[0, :, i:i + row_batch]                            # (C, rb, W, s, s)
            p = p.permute(1, 2, 0, 3, 4).reshape(-1, C, size, size)
            out.append(torch.sigmoid(model.forward_logits(p.to(device))).cpu())
        probs = torch.cat(out).reshape(H, W, -1).permute(2, 0, 1).numpy()   # (S, H, W)
        probs = np.where(ocean[None], probs, np.nan)

        # 3) plot
        lats = channel_dss[order[0]]["latitude"].values
        # lons = channel_dss[order[0]]["longitude"].values
        # fig, axes = plt.subplots(2, 5, figsize=(22, 8), sharex=True, sharey=True)
        # for s, ax in enumerate(axes.ravel()):
        #     vmax = np.nanmax(probs[s]) if per_map_scale else 1.0
        #     im = ax.pcolormesh(lons, lats, probs[s], vmin=0, vmax=vmax,
        #                        cmap="viridis", shading="nearest")
        #     ax.set_title(SPECIES_LIST[s], fontsize=9)
        #     ax.set_aspect(1 / np.cos(np.deg2rad(lats.mean())))
        #     fig.colorbar(im, ax=ax, fraction=0.046)
        # fig.suptitle(f"Predicted occurrence probability, {time:%Y-%m-%d}")
        # fig.tight_layout()
        # if save_path:
        #     fig.savefig(save_path, dpi=150)
        # plt.show()
        # return probs

                # 3) plot
        lats = channel_dss[order[0]]["latitude"].values
        lons = channel_dss[order[0]]["longitude"].values
        obs = sightings_by_species(targets, time) if targets is not None else {}

        fig, axes = plt.subplots(2, 5, figsize=(22, 8), sharex=True, sharey=True)
        for s, ax in enumerate(axes.ravel()):
            species = SPECIES_LIST[s]
            vmax = np.nanmax(probs[s]) if per_map_scale else 1.0
            im = ax.pcolormesh(lons, lats, probs[s], vmin=0, vmax=vmax,
                               cmap="viridis", shading="nearest")

            n_obs = 0
            if species in obs:
                o_lon, o_lat = obs[species]
                n_obs = len(o_lon)
                ax.scatter(o_lon, o_lat, s=28, c="red", edgecolors="white",
                           linewidths=0.8, zorder=3, label="sighting")

            ax.set_xlim(lons.min(), lons.max())      # scatter must not change the extent
            ax.set_ylim(lats.min(), lats.max())
            ax.set_title(f"{species} (n={n_obs})", fontsize=9)
            ax.set_aspect(1 / np.cos(np.deg2rad(lats.mean())))
            fig.colorbar(im, ax=ax, fraction=0.046)

        n_total = sum(len(v[0]) for v in obs.values())
        fig.suptitle(f"Predicted occurrence probability, {time:%Y-%m-%d}"
                     + (f"  |  {n_total} sightings" if targets is not None else ""))
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        plt.show()
        return probs


def sightings_by_species(targets, date):
    """{scientificName: (lons, lats)} for all records on the given calendar day."""
    day = pd.Timestamp(date).date()
    out = {}
    for rec in targets.values():
        if rec["eventDate"].date() != day:
            continue
        lons, lats = out.setdefault(rec["scientificName"], ([], []))
        lons.append(rec["decimalLongitude"])
        lats.append(rec["decimalLatitude"])
    return {sp: (np.array(lo), np.array(la)) for sp, (lo, la) in out.items()}

