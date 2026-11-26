"""Shared settings for the poster genre project."""
from pathlib import Path

# Folders (override any of these with command-line flags)
DATA_DIR = Path("data")                 # raw CSV, posters and splits
POSTER_DIR = DATA_DIR / "posters"
RESULTS_DIR = Path("results")           # metrics, figures, predictions
CHECKPOINT_DIR = Path("checkpoints")    # model weights

# Kaggle dataset (IMDb poster links + genres)
KAGGLE_DATASET = "neha1703/movie-genre-from-its-poster"
CSV_NAME = "MovieGenre.csv"

# Genres the model learns to tell apart.
# A film with several of these genres is labelled with the rarest one (see prepare_data.py).
TARGET_GENRES = ["Action", "Adventure", "Animation", "Comedy",
                 "Drama", "Horror", "Romance", "Sci-Fi"]

MAX_PER_GENRE = 3000          # cap so broad genres (Drama, Comedy) don't dominate
SPLIT = (0.70, 0.15, 0.15)    # train / validation / test
SEED = 42

# Images
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training
BATCH_SIZE = 64
HEAD_EPOCHS = 3          # stage 1: train only the new output layer
FINETUNE_EPOCHS = 8      # stage 2: fine-tune the whole network
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 3             # early stopping on validation accuracy
