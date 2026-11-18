import io
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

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
EXACT_MAX = 3000        # filtered subsets up to this size are searched exactly
state = {}


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    """Same steps as training/eval: RGB, resize, scale to 0-1, ImageNet normalize."""
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None]                      # (1, 3, H, W)


def _norm(s: str) -> str:
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def _canonical(value: Optional[str], valid, field: str) -> Optional[str]:
    """Case-insensitive match against the allowed values; 400 if unknown."""
    if value is None or value.strip() == "":
        return None
    lookup = {_norm(v): v for v in valid}
    hit = lookup.get(_norm(value))
    if hit is None:
        raise HTTPException(status_code=400, detail={
            "error": f"Unknown {field}: '{value}'", "valid_values": sorted(valid)})
    return hit


def candidate_ids(gender: Optional[str], category: Optional[str]):
    """Gallery row ids allowed by the filters (cached). None means no filter."""
    if gender is None and category is None:
        return None
    key = (gender, category)
    cache = state["filter_cache"]
    if key not in cache:
        meta = state["meta"]
        mask = np.ones(len(meta), dtype=bool)
        if gender:
            mask &= meta["gender"].values == gender
        if category:
            mask &= meta["category"].values == category
        ids = np.flatnonzero(mask).astype("int64")
        # Only build an HNSW selector when the subset is too big to scan exactly
        sel = faiss.IDSelectorBatch(ids) if len(ids) > EXACT_MAX else None
        cache[key] = (ids, sel)
    return cache[key]


def run_search(q: np.ndarray, n: int, allowed):
    """Return (scores, ids), shape (1, n). Handles filtered and unfiltered search."""
    index = state["index"]
    if allowed is None:
        return index.search(q, n)
    ids, sel = allowed
    n = min(n, len(ids))
    if n == 0:
        return np.zeros((1, 0), dtype="float32"), np.zeros((1, 0), dtype="int64")
    if sel is None:                                       # small subset: exact search
        sims = state["emb"][ids] @ q[0]
        top = np.argsort(-sims)[:n]
        return sims[top][None].astype("float32"), ids[top][None]
    params = faiss.SearchParametersHNSW()                 # large subset: filtered HNSW
    params.sel = sel
    params.efSearch = max(state["ef_search"], n)
    return index.search(q, n, params=params)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = yaml.safe_load(open(CFG_PATH))
    sv, ix = cfg["serving"], cfg["index"]

    # --- encoder (int8 ONNX) ---
    so = ort.SessionOptions()
    so.intra_op_num_threads = sv["threads"]
    state["sess"] = ort.InferenceSession(
        sv["model_path"], so, providers=["CPUExecutionProvider"])

    # --- catalogue: gallery embeddings + metadata (paths come from the config) ---
    emb = np.ascontiguousarray(np.load(sv["gallery_emb"]).astype("float32"))
    meta = pd.read_csv(sv["gallery_meta"])
    if len(meta) != len(emb):
        raise RuntimeError(
            f"Catalogue mismatch: {len(emb)} embeddings vs {len(meta)} metadata rows "
            f"({sv['gallery_emb']} / {sv['gallery_meta']})")

    index = faiss.IndexHNSWFlat(emb.shape[1], ix["M"], faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ix["ef_construction"]
    index.add(emb)
    index.hnsw.efSearch = ix["ef_search"]
    state["index"], state["emb"], state["ef_search"] = index, emb, ix["ef_search"]

    # gender / category are parsed from the path: img/<GENDER>/<Category>/id_x/file
    parts = meta["image_name"].str.split("/")
    meta["gender"] = parts.str[1]
    meta["category"] = parts.str[2]
    state["meta"] = meta
    state["genders"] = sorted(meta["gender"].unique())
    state["categories"] = sorted(meta["category"].unique())
    state["cats_by_gender"] = {
        g: sorted(meta.loc[meta["gender"] == g, "category"].unique())
        for g in state["genders"]}
    state["filter_cache"] = {}
    state["size"] = cfg["data"]["image_size"]
    state["sv"] = sv
    yield
    state.clear()


app = FastAPI(title="ShopLens", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "gallery_size": int(state["index"].ntotal)}


@app.get("/filters")
def filters():
    """Valid filter values, with gallery image counts."""
    meta = state["meta"]
    return {
        "genders": meta["gender"].value_counts().to_dict(),
        "categories": {g: meta[meta["gender"] == g]["category"].value_counts().to_dict()
                       for g in state["genders"]},
    }


@app.post("/search")
async def search(
    file: UploadFile = File(...),
    k: int = Query(None, ge=1),
    gender: Optional[str] = Query(None, description="MEN or WOMEN (case-insensitive)"),
    category: Optional[str] = Query(None, description="e.g. Dresses, Tees_Tanks; see /filters"),
):
    sv = state["sv"]
    k = min(k or sv["default_k"], sv["max_k"])

    # Validate filters before doing any model work
    gender = _canonical(gender, state["genders"], "gender")
    category = _canonical(
        category, state["cats_by_gender"][gender] if gender else state["categories"], "category")
    if gender and category and category not in state["cats_by_gender"][gender]:
        raise HTTPException(status_code=400, detail={
            "error": f"No '{category}' items for gender '{gender}'",
            "valid_categories": state["cats_by_gender"][gender]})

    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the upload as an image")

    t0 = time.perf_counter()
    x = preprocess(img, state["size"])
    q = state["sess"].run(None, {"image": x})[0]
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype("float32")
    t1 = time.perf_counter()

    allowed = candidate_ids(gender, category)
    # Fetch extra candidates, then keep the best image per product
    scores, ids = run_search(q, k * 5, allowed)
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
                        "image": row["image_name"], "gender": row["gender"],
                        "category": row["category"], "score": round(float(score), 4)})
        if len(results) == k:
            break

    return {"filters": {"gender": gender, "category": category,
                        "candidate_images": int(len(allowed[0])) if allowed else int(len(meta))},
            "results": results,
            "timing_ms": {"encode": round((t1 - t0) * 1000, 1),
                          "search": round((t2 - t1) * 1000, 2)}}
