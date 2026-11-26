"""PyTorch dataset and image transforms for movie posters."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config


def get_transforms(train: bool):
    """Light augmentation for training. No colour jitter: colour is a key genre cue."""
    norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.6, 0.8)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(), norm,
    ])


class PosterDataset(Dataset):
    """Returns (image_tensor, label_index) for each row of a split CSV."""

    def __init__(self, frame: pd.DataFrame, poster_dir: Path, transform):
        self.frame = frame.reset_index(drop=True)
        self.poster_dir = Path(poster_dir)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        img = Image.open(self.poster_dir / f"{row.imdb_id}.jpg").convert("RGB")
        return self.transform(img), int(row.label_idx)


def load_split(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / f"{name}.csv")


def load_classes(data_dir: Path):
    return (Path(data_dir) / "classes.txt").read_text().split("\n")


def make_loader(frame, poster_dir, train: bool, batch_size=config.BATCH_SIZE, workers=2):
    ds = PosterDataset(frame, poster_dir, get_transforms(train))
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers, pin_memory=True)
