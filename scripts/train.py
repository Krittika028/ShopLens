import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from shoplens.config import load_config, set_seed, get_device
from shoplens.data.dataset import DeepFashionInShop, build_transforms, get_dataloader
from shoplens.data.sampler import PKBatchSampler
from shoplens.eval import extract_embeddings, recall_at_k
from shoplens.models.encoder import Encoder
from shoplens.models.losses import LOSSES

cfg = load_config()
set_seed(cfg["seed"])
device = get_device()
tc, dc = cfg["train"], cfg["data"]

# ---- data ----
train_ds = DeepFashionInShop(dc["root"], "train", build_transforms(dc["image_size"], train=True))
sampler = PKBatchSampler(train_ds.labels, tc["P"], tc["K"], cfg["seed"])
train_loader = DataLoader(train_ds, batch_sampler=sampler,
                          num_workers=dc["num_workers"], pin_memory=True)
q_loader = get_dataloader(cfg, "query")
g_loader = get_dataloader(cfg, "gallery")

# ---- model / optimizer ----
model = Encoder(cfg["model"]["backbone"], embed_dim=cfg["model"]["embed_dim"]).to(device)
optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": tc["lr_backbone"]},
    {"params": model.head.parameters(), "lr": tc["lr_head"]},
], weight_decay=1e-4)
total_steps = tc["epochs"] * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
use_cuda = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
loss_fn = LOSSES[tc["loss"]]

out = Path(cfg["paths"]["artifacts"])
out.mkdir(parents=True, exist_ok=True)
best_r10 = 0.0

for epoch in range(1, tc["epochs"] + 1):
    model.train()
    running, n = 0.0, 0
    for imgs, labs in tqdm(train_loader, desc=f"epoch {epoch}/{tc['epochs']}"):
        imgs, labs = imgs.to(device, non_blocking=True), labs.to(device)
        with torch.autocast(device_type=device.type, enabled=use_cuda):
            emb = model(imgs)
        loss = loss_fn(emb.float(), labs, tc["margin"])   # loss in fp32 for stability

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running += loss.item()
        n += 1

    # ---- evaluate on the held-out query/gallery items ----
    q_emb, q_lab = extract_embeddings(model, q_loader, device)
    g_emb, g_lab = extract_embeddings(model, g_loader, device)
    res = recall_at_k(q_emb, q_lab, g_emb, g_lab,
                      ks=cfg["eval"]["k_values"], device=device.type)
    print(f"epoch {epoch}: train_loss={running / n:.4f}  {res}")

    if res["recall@10"] > best_r10:
        best_r10 = res["recall@10"]
        torch.save(model.state_dict(), out / f"{tc['loss']}_best.pt")
        (out / f"{tc['loss']}_results.json").write_text(json.dumps(res, indent=2))
        print(f"  saved new best (recall@10={best_r10})")
