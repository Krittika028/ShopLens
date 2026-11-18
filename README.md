# ShopLens: Visual Fashion Search

Upload a photo of a clothing item and get the most similar products from a catalogue. ShopLens covers the full pipeline: metric-learning fine-tuning, ANN indexing, INT8 quantization, a filtered search API, Docker and AWS EC2 deployment.

**Tech stack:** PyTorch, timm, FAISS, ONNX Runtime, FastAPI, Docker, AWS EC2

## Results

Dataset: DeepFashion In-shop (25,882 training images, 14,218 query images, 12,612 gallery images). Model: ResNet50, 256-d embeddings.

| Stage | Result |
|---|---|
| Baseline (ImageNet ResNet50) | recall@1 29.79 / recall@10 53.19 |
| Contrastive loss | recall@1 26.64 / recall@10 59.97 |
| **Batch-hard triplet** | **recall@1 62.56 / recall@10 87.09** |
| HNSW index | recall@10 87.05 (Flat: 87.09), ~8× faster (0.085 vs 0.686 ms) |
| IVF-PQ index | index memory 12.9 MB → 0.9 MB, recall@10 82.9 |
| INT8 mixed-precision ONNX* | 96.05 → 39.5 MB, recall@10 95.06 → 93.57, p50 116.5 → 85.6 ms |
| Gender + category filter | recall@1 62.56 → 72.05, recall@10 87.09 → 93.56 |

*Measured on a 600-product subset on a Colab CPU, so compare only fp32 against INT8.
Filter results use the true gender and category of each query, so they are an upper bound that assumes the user picks the correct filter.

## Key findings

- **Filtering:** gender alone adds little (+0.4 recall@1). Category drives the gain.
- **Failure analysis:** of about 5,320 top-1 errors, 51.2% are same-gender wrong-category, 44.3% are right-category wrong-item, and 4.6% are cross-gender. About 56% are fixable by filtering. The rest are same-category near-misses.
- **Confidence:** the top-1 score is a weak signal. Correct matches peak near 0.88 and wrong ones near 0.83, with heavy overlap. Street photos score lower (0.52–0.83), so a fixed threshold isn't reliable.
- **Real photos:** filters fixed the shorts query. The coat matched well without a filter. The graphic tee showed that overlapping categories (Tees_Tanks vs Graphic_Tees) can hide the best match.

## Project structure

```
shoplens/
├── configs/default.yaml      # model, training, index and path settings
├── src/shoplens/
│   ├── data/                 # dataset loading, P×K sampler
│   ├── models/               # encoder, losses
│   ├── index/                # FAISS indexes
│   ├── serving/app.py        # FastAPI service
│   └── eval.py               # recall@k
├── scripts/                  # training, evaluation, export, quantization
├── tests/                    # real-photo test queries
├── artifacts/                # embeddings, models, results (not in git)
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Download DeepFashion In-shop and set `data.root` in `configs/default.yaml`.

## Usage

Run from the project root with `PYTHONPATH=src`.

```bash
python scripts/check_data.py          # verify the dataset
python scripts/baseline_eval.py       # untrained baseline
python scripts/train.py               # fine-tune (loss set in configs/default.yaml)
python scripts/embed.py               # embed gallery and queries
python scripts/index_benchmark.py     # compare Flat, IVF, HNSW, IVF-PQ
python scripts/index_sweep.py         # recall vs latency sweep
python scripts/export_onnx.py         # export fp32 ONNX
python scripts/quantize.py minmax     # INT8 (minmax, percentile or entropy)
python scripts/eval_onnx.py fp32 int8_rr_minmax
python scripts/build_catalog.py       # build gallery_meta.csv
python scripts/eval_filtered.py       # recall with gender/category filters
```

## API

Start the server:

```bash
uvicorn shoplens.serving.app:app --app-dir src --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and gallery size |
| `GET /filters` | Valid genders and categories with counts |
| `POST /search?k=5&gender=WOMEN&category=Dresses` | Upload an image (`file`) and get the top-k matches |

`gender` and `category` are optional and case-insensitive. Invalid values return an error listing the valid options.

```bash
curl -X POST "localhost:8000/search?k=5&gender=WOMEN&category=Blouses_Shirts" -F "file=@photo.jpg"
```

Response: ranked results with `item_id`, `image`, `gender`, `category` and `score`, plus encode and search timings in ms.

## Docker

```bash
docker build -t shoplens .
docker run -p 8000:8000 shoplens
```

## Future work

- CLIP or DINOv2 backbone.
- Garment cropping before embedding.
- Re-ranking of the top candidates.
- Street-photo training data and a small street-photo benchmark.
- Index the full 52.7k images.
- Calibrate a confidence threshold on real photos.
