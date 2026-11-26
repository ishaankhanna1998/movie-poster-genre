# Judging a Movie by Its Cover

**Predicting film genre from posters with convolutional neural networks**

A movie poster has a few seconds to tell an audience what kind of film it is. This project trains a CNN to classify a film's genre from its poster image alone, and uses the model as a **marketing consistency check**: if a model can't recognize the intended genre from a poster, the design may not be sending a clear message.

[Project page](https://YOUR-USERNAME.github.io/movie-poster-genre/)

---

## Motivation

Posters follow strong visual conventions: dark palettes and isolated figures for horror, bright colours and smiling faces for comedy, explosions and vehicles for action. Studios rely on these cues to reach the right audience. A horror film whose poster reads as a drama risks attracting the wrong viewers and losing the right ones.

The project asks two questions:

1. **Can a CNN learn genre conventions well enough to predict genre from a poster?**
2. **Which genres have a consistent visual identity, and which blur into each other?**

## Hypothesis

- Genres with strong visual conventions (**Horror, Animation, Sci-Fi**) are recognized much more reliably than broad genres (**Drama, Comedy**).
- **Action and Adventure** are frequently confused, because they share a visual language.
- The model bases its predictions on imagery (faces, colour, composition) rather than on title text.

## Data

[Movie Genre from its Poster](https://www.kaggle.com/datasets/neha1703/movie-genre-from-its-poster) (Kaggle), built from IMDb.

| | |
|---|---|
| Observation | One film: poster image + IMDb metadata |
| Size | About 40,000 films with poster links |
| Input | Poster image, resized to 224 × 224 RGB |
| Target | One of 8 genres: Action, Adventure, Animation, Comedy, Drama, Horror, Romance, Sci-Fi |

**Labeling rule.** Most films carry two or three genres. Each film is assigned the **rarest of its target genres** (e.g. "Animation | Comedy" → Animation, "Comedy | Romance" → Romance). Broad genres like Drama and Comedy are attached to most films, while the rarer genre is usually what the poster is selling. Each genre is capped at 3,000 posters to limit imbalance, and the loss is class-weighted for what remains.

## Approach

```
posters ──► clean & label ──► split 70/15/15 ──► ResNet-50 (ImageNet) ──► genre probabilities
                                                    │
                                     stage 1: train new output layer only
                                     stage 2: fine-tune whole network
```

- **Model:** ResNet-50 pretrained on ImageNet, with its 1,000-class output layer replaced by an 8-genre layer (with dropout).
- **Training:** two stages, first the new layer only (backbone frozen, lr 1e-3), then the full network (lr 1e-4), with AdamW, class-weighted cross-entropy, mixed precision and early stopping on validation accuracy.
- **Augmentation:** random crops and horizontal flips. No colour jitter, since colour is one of the main genre cues.
- **Baselines:** always predicting the most common genre, and random guessing.
- **Explainability:** Grad-CAM heatmaps show which regions of each poster drive the prediction.

## Repository structure

```
movie-poster-genre/
├── src/
│   ├── config.py          # genres, paths, hyperparameters
│   ├── prepare_data.py    # download, clean, label, balance, split
│   ├── dataset.py         # PyTorch Dataset and transforms
│   ├── model.py           # pretrained ResNet with a new output layer
│   ├── train.py           # two-stage fine-tuning with checkpointing
│   ├── evaluate.py        # test metrics, confusion matrix, Grad-CAM
│   └── gradcam.py         # Grad-CAM implementation
├── notebooks/
│   ├── 01_data_preparation.ipynb   # Colab version of prepare_data
│   └── 02_training.ipynb           # Colab version of train + evaluate
├── docs/                  # project page (GitHub Pages)
├── results/               # metrics and figures written by evaluate.py
└── requirements.txt
```

## How to run

**Google Colab (recommended, free GPU):** open the notebooks in order. Set the runtime to T4 GPU and add your Kaggle API token as a Colab secret named `KAGGLE_API_TOKEN`.

**Command line:**

```bash
pip install -r requirements.txt
export KAGGLE_API_TOKEN=...          # from kaggle.com/settings/api

python -m src.prepare_data           # download CSV + posters, label, split  → data/
python -m src.train                  # fine-tune ResNet-50                    → checkpoints/
python -m src.evaluate               # metrics, figures, predictions          → results/
```

Quick run on a smaller model: `python -m src.train --arch resnet18 --head-epochs 1 --finetune-epochs 2`

Training checkpoints after every epoch and resumes automatically if interrupted.

**Outputs written to `results/`:** `metrics.json` (accuracy vs. baselines), `per_genre.csv`, `confusion_matrix.png`, `top_confusions.csv`, `learning_curves.png`, `gradcam_examples.png`, `test_predictions.csv`.

## Interpreting the outcomes

| If the evaluation shows… | It suggests… |
|---|---|
| Accuracy well above the baselines | Posters carry consistent, learnable genre signals, so a model can serve as a marketing check |
| Accuracy close to the baselines | Posters signal genre weakly; studios may rely more on title, cast and trailers than on design |
| High recall for Horror, Animation, Sci-Fi; low for Drama | Some genres have strong visual conventions while broad genres lack a visual identity |
| Frequent Action ↔ Adventure confusion | The two share a visual language, a challenge for a studio trying to stand out |
| Grad-CAM focusing on faces, colour and objects | The model has learned genuine design conventions |
| Grad-CAM focusing on title text or logos | The model is taking a shortcut; its predictions say less about visual design |

## Limitations

- Genre labels come from IMDb and are assigned per film, not per poster. Some posters are deliberately ambiguous.
- The single-label rule simplifies films that genuinely belong to several genres.
- Poster styles change over time. A model trained on one era may not transfer to another.

## Data source and license

Poster images and genre labels: IMDb, via the Kaggle dataset linked above. Images are used for non-commercial research and are not redistributed in this repository. Code: MIT License.
