import pandas as pd
import time
import xarray as xr
import numpy as np
import requests

def widen_bbox(bbox, wide):
    """Smallest box containing both `bbox` and `wide` (lon0, lon1, lat0, lat1)."""
    if wide is None:
        return bbox
    return (min(bbox[0], wide[0]), max(bbox[1], wide[1]),
            min(bbox[2], wide[2]), max(bbox[3], wide[3]))


def widen_trange(trange, wide, time_offset=None, window=None):
    """Smallest range containing `trange` and `wide`, padded back by the window."""
    t0 = pd.Timestamp(trange[0])
    t1 = pd.Timestamp(trange[1])

    if time_offset is not None:               # shift, don't widen
        shift = pd.Timedelta(days=int(time_offset))
        t0, t1 = t0 - shift, t1 - shift

    if wide is not None:
        t0 = min(t0, pd.Timestamp(wide[0]))
        t1 = max(t1, pd.Timestamp(wide[1]))

    if window is not None:
        t0 = t0 - pd.Timedelta(days=int(window) - 1)

    return (t0.isoformat(), t1.isoformat())


def select_monthly(ds, start, end, no_alternative=True):
    """Pick the monthly step(s) covering [start, end] and relabel to daily."""
    month_start = start.to_period("M").start_time
    month_end = end.to_period("M").end_time
    sub = ds.sel(time=slice(month_start, month_end))

    if sub.sizes["time"] == 0:                       # no stamp in the requested month(s)
        t = ds.indexes["time"]
        if not no_alternative:                       # fallback spec exists -> let it run
            raise DataUnavailableError(
                f"No monthly step for {month_start:%Y-%m}..{month_end:%Y-%m} "
                f"(dataset covers {t.min():%Y-%m} to {t.max():%Y-%m})"
            )
        sub = ds                                     # no alternative: use the nearest month

    days = pd.date_range(start, end, freq="D")
    return sub.sel(time=days, method="nearest").assign_coords(time=days)


def nearest_date(ds, trange, in_chunks=False, no_alternative=True, frequency=None):
    start_dt, end_dt = trange
    start, end = (pd.Timestamp(t).normalize() for t in trange)

    if frequency == "monthly":
        return select_monthly(ds, start, end, no_alternative)

    if start == end:              # forecast request: nearest available step
        ts = pd.Timestamp(start_dt)
        subset = ds.sel(time=[pd.Timestamp(start_dt)], method="nearest")
        gap = abs(pd.Timestamp(subset.time.values[0]) - pd.Timestamp(start_dt))
        print(f"Nearest step is {gap} from {start_dt}")

        # check that the nearest step is within the dataset's time extent
        # if not, raise an error that is caught in load_any and triggers a fallback to the next spec
        t_index = ds.indexes["time"]                      # in memory, no data loaded
        t_min, t_max = t_index.min().normalize(), t_index.max().normalize()
        if not (t_min <= start <= t_max or no_alternative):
            raise DataUnavailableError(
                f"{start:%Y-%m-%d} is outside the dataset's time extent "
                f"({t_min:%Y-%m-%d} to {t_max:%Y-%m-%d})"
            )
        
        if gap > pd.Timedelta(days=5):                                      # don't silently use stale data
            subset = average_day(ds, start_dt)
    elif in_chunks is False:                                                # no forcast: just crop the time range (may be empty)
        subset = ds.sel(time=slice(start_dt, end_dt))
    elif in_chunks is True:                                                 # no forecast, but load in chunks to avoid memory issues (e.g. for climatology)
        subset = load_in_time_chunks(ds, trange)
    if frequency == "hourly":                                               # for hourly data, average to daily (e.g. wind)
        subset = subset.resample(time="1D").mean(keep_attrs=True)

    return subset


def average_day(ds, day, doy_window=0, step=1):     # With pydap, xarray downloads everything between the first and last index and picks the rows afterwards
    target = pd.Timestamp(day)
    doy = ds["time"].dt.dayofyear
    diff = np.abs((doy - target.dayofyear + 183) % 366 - 183)
    idx = np.flatnonzero(diff.values <= doy_window)    # ndarray of positions

    if len(idx) == 0:                                   # not idx.sizes[...]
        raise ValueError(
            f"No data for day-of-year {target.dayofyear} "
            f"(+/- {doy_window}); data ends {ds.time.max().values}")

    print(f"Using day-of-year mean ({len(idx)} samples) instead of the nearest step")

    total, count = None, None
    for i in range(0, len(idx), step):
        print(f"Loading {i}-{min(i + step, len(idx))} of {len(idx)}")
        part = robust_load(ds.isel(time=idx[i:i + step]))
        s = part.sum("time", skipna=True)
        c = part.notnull().sum("time")
        total = s if total is None else total + s
        count = c if count is None else count + c

    return (total / count.where(count > 0)).expand_dims(time=[target])


RETRYABLE = (OSError, TimeoutError, ConnectionError, requests.exceptions.RequestException)

def robust_load(ds, retries=5, wait=10):
    for i in range(retries):
        try:
            return ds.load()
        except RETRYABLE as e:  # requests.ConnectionError / TimeoutError
            if i == retries - 1:
                raise
            print(f"Attempt {i+1} failed ({e.__class__.__name__}), retrying in {wait*(i+1)}s")
            time.sleep(wait * (i + 1))


def load_in_time_chunks(ds, trange, step=30):
    print("in load in time chunks")
    ds = ds.sel(time=slice(*trange))          # label-based: dates, inclusive on both ends
    n = ds.sizes["time"]
    if n == 0:
        raise ValueError(f"No data in time range {trange}")

    parts = []
    for i in range(0, n, step):               # integer positions from here on
        print(f"Loading time steps {i}-{min(i + step, n)} of {n}")
        parts.append(robust_load(ds.isel(time=slice(i, i + step))))
    return xr.concat(parts, dim="time")


class DataUnavailableError(ValueError):
    """Requested time is outside the dataset's extent."""