from utils.caching import subset_path
import xarray as xr
from utils.dataCropper import nearest_date
from data.prepareGridData import to_target_grid

# transforming geo directional variables to speed data to ensure flips and rotations don't affect information


def get_wind_speed(data, spec, user_trange, user_bbox, refresh=False, train_spec=None, no_alternative=False, frequency=None):
    path = subset_path(spec=spec, bbox=user_bbox, trange=user_trange, name="windSpeed")
    if path.exists() and refresh is False:
        return xr.load_dataset(path)

    data_variables = list(spec.variables)
    
    u_name, v_name = data_variables
    min_lon, max_lon, min_lat, max_lat = user_bbox

    wind_data = data[[u_name, v_name]].sel(longitude=slice(min_lon, max_lon),
                                    latitude=slice(min_lat, max_lat))

    subset = nearest_date(wind_data, user_trange, no_alternative=no_alternative, frequency=frequency)

    if subset.sizes["time"] == 0:
        raise ValueError(f"No data inside {user_trange}")

    subset = subset.resample(time="1D").mean(keep_attrs=True)

    speed = (subset[u_name]**2 + subset[v_name]**2)**0.5
    speed_ds = speed.to_dataset(name="windSpeed")
    speed_ds = to_target_grid(speed_ds)
    speed_ds.to_netcdf(path)
    return speed_ds


    