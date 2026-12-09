from data.ForecastData import ForecastData
from cnn.model import SpeciesCNN
from pathlib import Path

day = "2026-10-21T00:00:00"

dir = "runs/run1/nnpu_split_0"
map_dir = Path(dir, "maps")
map_dir.mkdir(parents=True, exist_ok=True)
map_file = map_dir / f"map_{day[:10]}.png"

model, meta = SpeciesCNN.load_run(run_dir=dir)
pre = meta["preprocessing"]
channel_order = pre["channel_order"]

grid_data_accessor = ForecastData(kinds=channel_order, start_dt=day, end_dt=day, refresh=False)
grid_data_accessor.visualize(model=model, save_path=map_file)

