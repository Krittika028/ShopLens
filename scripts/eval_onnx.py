import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from shoplens.config import load_config
from shoplens.data.dataset import DeepFashionInShop, build_transforms
from shoplens.eval import recall_at_k

# Usage: python scripts/eval_onnx.py [model names]   e.g.  int8_v2   or   fp32 int8_v2
names = sys.argv[1:] or ["fp32", "int8"]

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])
dc = cfg["data"]
tf = build_transforms(dc["image_size"], train=False)
q_ds = DeepFashionInShop(dc["root"], "query", tf)
g_ds = DeepFashionInShop(dc["root"], "gallery", tf)

# Same 600-product subset every run, so results are comparable across models
rng = np.random.RandomState(cfg["seed"])
items = sorted(set(q_ds.labels))
keep = set(rng.choice(items, 600, replace=False).tolist())
q_sub = Subset(q_ds, [i for i, l in enumerate(q_ds.labels) if l in keep])
g_sub = Subset(g_ds, [i for i, l in enumerate(g_ds.labels) if l in keep])
print("subset sizes: query", len(q_sub), "gallery", len(g_sub))


def embed(sess, ds):
    embs, labs = [], []
    for imgs, l in tqdm(DataLoader(ds, batch_size=32, num_workers=2), leave=False):
        e = sess.run(None, {"image": imgs.numpy()})[0]
        embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
        labs.append(l.numpy())
    return torch.from_numpy(np.concatenate(embs)), torch.from_numpy(np.concatenate(labs))


def latency(path, n=200):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1           # mimic a small container
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, dc["image_size"], dc["image_size"]).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"image": x})
    t = []
    for _ in range(n):
        s = time.perf_counter()
        sess.run(None, {"image": x})
        t.append((time.perf_counter() - s) * 1000)
    return np.percentile(t, 50), np.percentile(t, 95)


rows = []
for name in names:
    path = art / f"encoder_{name}.onnx"
    if not path.exists():
        print(f"skipping {name}: {path} not found")
        continue
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    q_emb, q_lab = embed(sess, q_sub)
    g_emb, g_lab = embed(sess, g_sub)
    res = recall_at_k(q_emb, q_lab, g_emb, g_lab, ks=(1, 10), device="cpu")
    p50, p95 = latency(path)
    rows.append({"model": name, "size_MB": path.stat().st_size / 1e6,
                 "recall@1": res["recall@1"], "recall@10": res["recall@10"],
                 "p50_ms": p50, "p95_ms": p95})

df = pd.DataFrame(rows).round(2)
print(df.to_string(index=False))
df.to_csv(art / f"onnx_results_{'_'.join(names)}.csv", index=False)
