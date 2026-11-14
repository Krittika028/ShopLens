from shoplens.config import load_config, set_seed
from shoplens.data.dataset import DeepFashionInShop, get_dataloader

cfg = load_config()
set_seed(cfg["seed"])

for split in ["train", "query", "gallery"]:
    ds = DeepFashionInShop(cfg["data"]["root"], split)
    print(f"{split:8s} images={len(ds):6d}  unique items={len(set(ds.labels))}")

loader = get_dataloader(cfg, "train", train=True)
imgs, labels = next(iter(loader))
print("batch:", imgs.shape, labels.shape)
