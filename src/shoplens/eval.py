import torch
from tqdm import tqdm


@torch.no_grad()
def extract_embeddings(model, loader, device):
    """Run the model over a DataLoader. Returns (embeddings, labels) as tensors."""
    model.eval().to(device)
    embs, labels = [], []
    for imgs, labs in tqdm(loader, desc="embedding"):
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            e = model(imgs)
        embs.append(e.float().cpu())
        labels.append(labs)
    return torch.cat(embs), torch.cat(labels)


@torch.no_grad()
def recall_at_k(q_emb, q_lab, g_emb, g_lab, ks=(1, 5, 10, 20), chunk=1024, device="cuda"):
    """Fraction of queries with a same-item image in the top-k gallery results.

    Embeddings must be L2-normalized, so dot product == cosine similarity.
    Done in chunks so the full query x gallery matrix never has to fit in memory.
    """
    g_emb, g_lab = g_emb.to(device), g_lab.to(device)
    max_k = max(ks)
    hits = {k: 0 for k in ks}

    for i in range(0, len(q_emb), chunk):
        q = q_emb[i:i + chunk].to(device)
        ql = q_lab[i:i + chunk].to(device)
        sims = q @ g_emb.T                                # (chunk, n_gallery)
        top_idx = sims.topk(max_k, dim=1).indices         # (chunk, max_k)
        match = g_lab[top_idx] == ql[:, None]             # True where label matches
        for k in ks:
            hits[k] += match[:, :k].any(dim=1).sum().item()

    return {f"recall@{k}": round(100.0 * hits[k] / len(q_emb), 2) for k in ks}
