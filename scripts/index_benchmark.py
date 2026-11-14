import time
from pathlib import Path

import faiss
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
IP = faiss.METRIC_INNER_PRODUCT          # vectors are L2-normalized: IP == cosine

faiss.omp_set_num_threads(1)             # fair single-query latency, like a small server

def make_indexes():
    nlist = 128                           # ~ sqrt(12.6k)
    idx = {}
    idx["Flat"] = faiss.IndexFlatIP(d)

    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, IP)
    ivf.nprobe = 8
    idx["IVF"] = ivf

    hnsw = faiss.IndexHNSWFlat(d, 32, IP)   # 32 links per node
    hnsw.hnsw.efConstruction = 200
    hnsw.hnsw.efSearch = 64
    idx["HNSW"] = hnsw

    pq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, 32, 8, IP)  # 32 bytes/vector
    pq.nprobe = 8
    idx["IVF-PQ"] = pq
    return idx

def label_recall(I, k):
    return 100.0 * (g_lab[I[:, :k]] == q_lab[:, None]).any(axis=1).mean()

def latency_ms(index, n=1000):
    for i in range(50):                   # warm-up
        index.search(q[i:i + 1], K)
    times = []
    for i in range(n):
        t = time.perf_counter()
        index.search(q[i:i + 1], K)
        times.append((time.perf_counter() - t) * 1000)
    return np.percentile(times, 50), np.percentile(times, 95)

rows, I_flat = [], None
for name, index in make_indexes().items():
    t = time.perf_counter()
    if not index.is_trained:
        index.train(g)
    index.add(g)
    build_s = time.perf_counter() - t

    _, I = index.search(q, K)
    if name == "Flat":
        I_flat = I
    overlap = 100.0 * ((I[:, :, None] == I_flat[:, None, :]).any(2).sum(1) / K).mean()
    p50, p95 = latency_ms(index)
    mem_mb = len(faiss.serialize_index(index)) / 1e6

    rows.append({"index": name, "recall@1": label_recall(I, 1), "recall@10": label_recall(I, 10),
                 "overlap_vs_flat@10": overlap, "p50_ms": p50, "p95_ms": p95,
                 "memory_MB": mem_mb, "build_s": build_s})

df = pd.DataFrame(rows).round(3)
print(df.to_string(index=False))
df.to_csv(art / "faiss_results.csv", index=False)
