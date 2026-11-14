from pathlib import Path

import numpy as np

from shoplens.config import load_config
from shoplens.data.dataset import read_partition

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])

df = read_partition(cfg["data"]["root"])
g = df[df["evaluation_status"] == "gallery"].reset_index(drop=True)
emb = np.load(art / "ft_gallery_emb.npy")
assert len(g) == len(emb), f"rows differ: {len(g)} vs {len(emb)}"

g[["image_name", "item_id"]].to_csv(art / "gallery_meta.csv", index=False)
print("saved gallery_meta.csv:", len(g), "rows")
