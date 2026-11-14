import numpy as np
import torch
from pathlib import Path

from shoplens.config import load_config, get_device
from shoplens.data.dataset import get_dataloader
from shoplens.eval import extract_embeddings
from shoplens.models.encoder import Encoder

cfg = load_config()
device = get_device()
art = Path(cfg["paths"]["artifacts"])

model = Encoder(cfg["model"]["backbone"], embed_dim=cfg["model"]["embed_dim"], pretrained=False)
model.load_state_dict(torch.load(art / "triplet_best.pt", map_location="cpu"))

for split in ["query", "gallery"]:
    emb, lab = extract_embeddings(model, get_dataloader(cfg, split), device)
    np.save(art / f"ft_{split}_emb.npy", emb.numpy().astype("float32"))
    np.save(art / f"ft_{split}_lab.npy", lab.numpy())
    print(split, emb.shape)
