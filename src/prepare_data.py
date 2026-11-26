"""Download, clean, label and split the movie poster dataset.

Usage:
    python -m src.prepare_data                     # download everything and build the splits
    python -m src.prepare_data --skip-download     # posters already in data/posters

Outputs (in data/): train.csv, val.csv, test.csv, classes.txt, genre_counts.csv
"""
import argparse
import io
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src import config

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_csv(data_dir: Path) -> Path:
    """Download the Kaggle CSV with kagglehub (set KAGGLE_API_TOKEN if prompted for auth)."""
    import kagglehub
    path = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(path, data_dir, dirs_exist_ok=True)
    return data_dir / config.CSV_NAME


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Load the CSV, drop unusable rows, and split genre strings into lists."""
    df = pd.read_csv(csv_path, encoding="ISO-8859-1")   # file is not UTF-8
    df = df.rename(columns={"imdbId": "imdb_id", "Title": "title", "IMDB Score": "imdb_score",
                            "Genre": "genre", "Poster": "poster_url"})
    df = df[["imdb_id", "title", "imdb_score", "genre", "poster_url"]]
    df = df.dropna(subset=["genre", "poster_url"]).drop_duplicates(subset="imdb_id")
    df["year"] = df["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    df["genres"] = df["genre"].str.split("|")
    return df.reset_index(drop=True)


def _download_one(imdb_id, url, poster_dir: Path) -> bool:
    import requests
    path = poster_dir / f"{imdb_id}.jpg"
    if path.exists():
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return False
        img = Image.open(io.BytesIO(r.content)).convert("RGB")   # raises if not a real image
        if min(img.size) < 50:                                   # skip placeholder thumbnails
            return False
        img.save(path, "JPEG", quality=90)
        return True
    except Exception:
        return False


def download_posters(df: pd.DataFrame, poster_dir: Path, workers: int = 32) -> None:
    poster_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, r.imdb_id, r.poster_url, poster_dir)
                   for r in df.itertuples()]
        ok = sum(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc="posters"))
    print(f"Downloaded {ok:,} of {len(df):,} posters ({ok / max(len(df), 1):.0%})")


def assign_labels(df: pd.DataFrame, target_genres=config.TARGET_GENRES) -> pd.DataFrame:
    """Give each film one label: the RAREST of its target genres.

    Broad genres like Drama and Comedy are attached to many films, while the rarer genre
    (e.g. Animation in "Animation|Comedy") is usually what the poster is selling.
    """
    totals = df["genres"].explode().value_counts()
    priority = sorted(target_genres, key=lambda g: totals.get(g, 0))

    def pick(genres):
        for g in priority:
            if g in genres:
                return g
        return None

    out = df.copy()
    out["label"] = out["genres"].apply(pick)
    return out.dropna(subset=["label"]).reset_index(drop=True)


def balance(df: pd.DataFrame, max_per_genre=config.MAX_PER_GENRE, seed=config.SEED) -> pd.DataFrame:
    if not max_per_genre:
        return df
    return (df.sample(frac=1, random_state=seed)
              .groupby("label").head(max_per_genre)
              .reset_index(drop=True))


def split(df: pd.DataFrame, classes, seed=config.SEED):
    df = df.copy()
    df["label_idx"] = df["label"].map({g: i for i, g in enumerate(classes)})
    train_frac, val_frac, test_frac = config.SPLIT
    train, rest = train_test_split(df, test_size=val_frac + test_frac,
                                   stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=test_frac / (val_frac + test_frac),
                                 stratify=rest["label"], random_state=seed)
    return train, val, test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--csv", type=Path, help="path to MovieGenre.csv (skips the Kaggle download)")
    p.add_argument("--skip-download", action="store_true", help="posters are already downloaded")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    poster_dir = args.data_dir / "posters"
    csv_path = args.csv or (args.data_dir / config.CSV_NAME)
    if not csv_path.exists():
        csv_path = fetch_csv(args.data_dir)

    df = load_and_clean(csv_path)
    print(f"{len(df):,} films after cleaning")

    if not args.skip_download:
        download_posters(df, poster_dir, args.workers)
    df = df[df["imdb_id"].apply(lambda i: (poster_dir / f"{i}.jpg").exists())].reset_index(drop=True)
    print(f"{len(df):,} films with a valid poster")

    df["genres"].explode().value_counts().rename("films").to_csv(args.data_dir / "genre_counts.csv")

    labeled = balance(assign_labels(df))
    classes = sorted(config.TARGET_GENRES)
    print("\nPosters per genre:\n" + labeled["label"].value_counts().to_string())

    train, val, test = split(labeled, classes)
    cols = ["imdb_id", "title", "year", "imdb_score", "genre", "label", "label_idx"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_csv(args.data_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(part):,}")
    (args.data_dir / "classes.txt").write_text("\n".join(classes))


if __name__ == "__main__":
    main()
