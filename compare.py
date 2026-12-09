from pathlib import Path
from data.prepareCSVData import load_csv_data, SPECIES_LIST
import pandas as pd
from data.ForecastData import ForecastData
from cnn.model import SpeciesCNN


### model prediction map

day = "2017-04-15T00:00:00"

dir = "runs/run1/nnpu_split_0"
map_dir = Path(dir, "maps")
map_file = map_dir / f"map_{day[:10]}_targets.png"


model, meta = SpeciesCNN.load_run(run_dir=dir)
pre = meta["preprocessing"]
channel_order = pre["channel_order"]

### sighting

targets = load_csv_data()
# `dataset` and `model` are whatever you already build for visualize()
forecast_accessor = ForecastData(kinds=channel_order, start_dt=day, end_dt=day, refresh=False)
probs = forecast_accessor.visualize(
    model,
    time=day,
    targets=targets,
    save_path=map_file,
)