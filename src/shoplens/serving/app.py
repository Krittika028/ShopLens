import io
import os
import time
from contextlib import asynccontextmanager

import faiss
import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

CFG_PATH = os.environ.get("SHOPLENS_CONFIG", "configs/default.yaml")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
state = {}


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    """Same steps as training/eval: RGB, resize, scale to 0-1, ImageNet normalize."""
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None]                      # (1, 3, H, W)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = yaml.safe_load(open(CFG_PATH))
    sv, ix = cfg["serving"], cfg["index"]

    so = ort.SessionOptions()
    so.intra_op_num_threads = sv["threads"]
    state["sess"] = ort.InferenceSession(
        sv["model_path"], so, providers=["CPUExecutionProvider"])

    emb = np.ascontiguousarray(np.load(sv["gallery_emb"]).astype("float32"))
    index = faiss.IndexHNSWFlat(emb.shape[1], ix["M"], faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ix["ef_construction"]
    index.add(emb)
    index.hnsw.efSearch = ix["ef_search"]
    state["index"] = index

    state["meta"] = pd.read_csv(sv["gallery_meta"])
    state["size"] = cfg["data"]["image_size"]
    state["sv"] = sv
    yield
    state.clear()


app = FastAPI(title="ShopLens", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "gallery_size": int(state["index"].ntotal)}


@app.post("/search")
async def search(file: UploadFile = File(...), k: int = Query(None, ge=1)):
    sv = state["sv"]
    k = min(k or sv["default_k"], sv["max_k"])

    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the upload as an image")

    t0 = time.perf_counter()
    x = preprocess(img, state["size"])
    q = state["sess"].run(None, {"image": x})[0]
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype("float32")
    t1 = time.perf_counter()

    # Fetch extra candidates, then keep the best image per product
    scores, ids = state["index"].search(q, k * 5)
    t2 = time.perf_counter()

    meta, results, seen = state["meta"], [], set()
    for score, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        row = meta.iloc[int(i)]
        if row["item_id"] in seen:
            continue
        seen.add(row["item_id"])
        results.append({"rank": len(results) + 1, "item_id": row["item_id"],
                        "image": row["image_name"], "score": round(float(score), 4)})
        if len(results) == k:
            break

    return {"results": results,
            "timing_ms": {"encode": round((t1 - t0) * 1000, 1),
                          "search": round((t2 - t1) * 1000, 2)}}
