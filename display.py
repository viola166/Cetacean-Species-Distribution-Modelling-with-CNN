import pandas as pd
from pathlib import Path
import json

rows = []
for p in sorted(Path("runs/run25").glob("nnpu_split_*/test_metrics.json")):
    m = json.load(open(p))
    m["split"] = p.parent.name
    rows.append(m)

df = pd.DataFrame(rows).set_index("split")
print(df)                                   # per-fold table
print(df.agg(["mean", "std", "min", "max"]).T)   # summary per metric
