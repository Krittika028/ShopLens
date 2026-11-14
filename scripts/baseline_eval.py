import json
from pathlib import Path

import numpy as np

from shoplens.config import load_config, set_seed, get_device
from shoplens.data.dataset import get_dataloader
from shoplens.eval import extract_embeddings, recall_at_k
from shoplens.models.encoder import Encoder

cfg = load_config()
set_seed(cfg["seed"])
device = get_device()

# Baseline: pretrained backbone, NO projection head, NO training
model = Encoder(cfg["model"]["backbone"], embed_dim=None, pretrained=True)
print("embedding dim:", model.out_dim)

q_emb, q_lab = extract_embeddings(model, get_dataloader(cfg, "query"), device)
g_emb, g_lab = extract_embeddings(model, get_dataloader(cfg, "gallery"), device)

results = recall_at_k(q_emb, q_lab, g_emb, g_lab,
                      ks=cfg["eval"]["k_values"], device=device.type)
print(results)

out = Path(cfg["paths"]["artifacts"])
out.mkdir(parents=True, exist_ok=True)
(out / "baseline_results.json").write_text(json.dumps(results, indent=2))
np.save(out / "baseline_gallery_emb.npy", g_emb.numpy())
np.save(out / "baseline_gallery_lab.npy", g_lab.numpy())
