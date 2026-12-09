from utils.caching import subset_path
import xarray as xr
from utils.dataCropper import nearest_date
from data.prepareGridData import to_target_grid

# transforming geo directional variables to speed data to ensure flips and rotations don't affect information


def get_geo_speed(data, spec, user_trange, user_bbox, refresh=False, train_spec=None, no_alternative=False, frequency=None):
    path = subset_path(spec=spec, bbox=user_bbox, trange=user_trange, name="geoSpeed")
    if path.exists() and refresh is False:
        return xr.load_dataset(path)

    data_variables = list(spec.variables)
    
    u_name, v_name, u_anom, v_anom = data_variables
    min_lon, max_lon, min_lat, max_lat = user_bbox

    geo_data = data[[u_name, v_name, u_anom, v_anom]].sel(longitude=slice(min_lon, max_lon),
                                    latitude=slice(min_lat, max_lat))

    subset = nearest_date(geo_data, user_trange, no_alternative=no_alternative, frequency=frequency)

    if subset.sizes["time"] == 0:
        raise ValueError(f"No data inside {user_trange}")

    speed_abs = (subset[u_name]**2 + subset[v_name]**2)**0.5
    speed_anom = (subset[u_anom]**2 + subset[v_anom]**2)**0.5
    speed_ds = xr.Dataset({"geoAbs": speed_abs, "geoAnom": speed_anom})
    speed_ds = to_target_grid(speed_ds)
    speed_ds.to_netcdf(path)
    return speed_ds


    