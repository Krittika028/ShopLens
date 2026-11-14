import faiss, torch, timm
from shoplens.config import load_config, set_seed, get_device

cfg = load_config()
set_seed(cfg["seed"])
print("device:", get_device())
print("torch:", torch.__version__, "| timm:", timm.__version__)
print("faiss OK, dim test:", faiss.IndexFlatL2(cfg["model"]["embed_dim"]).d)