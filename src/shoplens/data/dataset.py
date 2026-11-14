from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_partition(root: str) -> pd.DataFrame:
    """Parse list_eval_partition.txt into a DataFrame.

    Columns: image_name, item_id, evaluation_status (train/query/gallery).
    The first line of the file is just the image count, so we skip it.
    """
    path = Path(root) / "list_eval_partition.txt"
    return pd.read_csv(path, sep=r"\s+", skiprows=1)


def build_transforms(image_size: int = 224, train: bool = False):
    if train:
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class DeepFashionInShop(Dataset):
    """Returns (image_tensor, label) where label is an integer per item_id."""

    def __init__(self, root: str, split: str, transform=None):
        assert split in {"train", "query", "gallery"}
        self.root = Path(root)
        df = read_partition(root)

        all_ids = sorted(df["item_id"].unique())
        self.id_to_label = {item_id: i for i, item_id in enumerate(all_ids)}

        self.df = df[df["evaluation_status"] == split].reset_index(drop=True)
        self.paths = self.df["image_name"].tolist()
        self.labels = [self.id_to_label[i] for i in self.df["item_id"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.root / self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def get_dataloader(cfg: dict, split: str, train: bool = False) -> DataLoader:
    d = cfg["data"]
    ds = DeepFashionInShop(
        d["root"], split, build_transforms(d["image_size"], train=train)
    )
    return DataLoader(
        ds,
        batch_size=d["batch_size"],
        shuffle=train,
        num_workers=d["num_workers"],
        pin_memory=True,
        drop_last=train,
    )
