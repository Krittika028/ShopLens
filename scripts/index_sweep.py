import time
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shoplens.config import load_config

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])
q = np.ascontiguousarray(np.load(art / "ft_query_emb.npy"))
g = np.ascontiguousarray(np.load(art / "ft_gallery_emb.npy"))
q_lab = np.load(art / "ft_query_lab.npy")
g_lab = np.load(art / "ft_gallery_lab.npy")
d, K = g.shape[1], 10
IP = faiss.METRIC_INNER_PRODUCT
faiss.omp_set_num_threads(1)

def recall10(I):
    return 100.0 * (g_lab[I[:, :K]] == q_lab[:, None]).any(axis=1).mean()

def p50_ms(index, n=500):
    for i in range(30):
        index.search(q[i:i + 1], K)
    times = []
    for i in range(n):
        t = time.perf_counter()
        index.search(q[i:i + 1], K)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50))

rows = []

# IVF: build once, sweep nprobe
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 128, IP)
ivf.train(g); ivf.add(g)
for nprobe in [1, 2, 4, 8, 16, 32, 64]:
    ivf.nprobe = nprobe
    _, I = ivf.search(q, K)
    rows.append({"index": "IVF", "setting": f"nprobe={nprobe}",
                 "recall@10": recall10(I), "p50_ms": p50_ms(ivf)})

# HNSW: build once, sweep efSearch
hnsw = faiss.IndexHNSWFlat(d, 32, IP)
hnsw.hnsw.efConstruction = 200
hnsw.add(g)
for ef in [8, 16, 32, 64, 128, 256]:
    hnsw.hnsw.efSearch = ef
    _, I = hnsw.search(q, K)
    rows.append({"index": "HNSW", "setting": f"efSearch={ef}",
                 "recall@10": recall10(I), "p50_ms": p50_ms(hnsw)})

# Flat reference
flat = faiss.IndexFlatIP(d); flat.add(g)
_, I = flat.search(q, K)
flat_r, flat_t = recall10(I), p50_ms(flat)

df = pd.DataFrame(rows).round(3)
print(df.to_string(index=False))
print(f"\nFlat reference: recall@10={flat_r:.3f}  p50={flat_t:.3f} ms")
df.to_csv(art / "faiss_sweep.csv", index=False)

# Plot
plt.figure(figsize=(7, 4.5))
for name, marker in [("IVF", "o"), ("HNSW", "s")]:
    sub = df[df["index"] == name]
    plt.plot(sub["p50_ms"], sub["recall@10"], marker=marker, label=name)
plt.scatter([flat_t], [flat_r], color="black", marker="*", s=150, label="Flat (exact)", zorder=5)
plt.xscale("log")
plt.xlabel("p50 latency per query (ms, log scale)")
plt.ylabel("recall@10 (%)")
plt.title("Recall vs latency: FAISS index settings")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig(art / "faiss_sweep.png", dpi=150, bbox_inches="tight")
print("saved plot")
