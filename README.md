# Judging a Movie by Its Cover

**Can a CNN tell a film's genre from its poster alone, and what does that reveal about how movies are marketed?**

A poster has a few seconds to tell an audience what kind of film it is. I fine-tuned a ResNet-50 on 18,186 IMDb posters to classify eight genres, then used the model as a lens on poster design: which genres have a consistent visual identity, why the model gets things wrong, and whether poster conventions have changed over time.

[Project page](https://ishaankhanna1998.github.io/movie-poster-genre/) · [Notebook](notebooks/poster_genre_end_to_end.ipynb)

---

## Key findings

- **42.8% accuracy across 8 genres**, about 2.6 times the 16.5% baseline of always predicting the most common genre (random guessing: 12.5%).
- **Some genres are marketed far more consistently than others.** Animation (73% recall) and Horror (56%) have strong, recognizable poster styles; Drama (28%), Adventure (32%) and Romance (34%) do not.
- **Comedy is the model's default guess.** 32% of Romance posters and 23% of Drama posters were predicted as Comedy.
- **Many "mistakes" aren't really mistakes.** 29% of wrong predictions match another of the film's IMDb genre tags; counting those, accuracy rises to 59.3%. Its most confident errors are posters whose *design* signals another genre: illustrated posters read as Animation, skulls and screaming faces as Horror.
- **Poster conventions have changed over time.** Accuracy rises from 28–34% for 1930s–1970s films to 50% for the 2010s, and the genre mix of each decade does not explain it: older posters follow different conventions, which are under-represented in the training data.
- **Language matters little.** Accuracy was 43.1% on English-language posters and 42.0% on others.

<p align="center"><img src="figures/confusion_matrix.png" width="440" alt="Confusion matrix"></p>

## What the model looks at

Grad-CAM heatmaps show the model mostly attends to faces and central figures, and occasionally to title lettering (usually on posters it gets wrong).

<p align="center"><img src="figures/gradcam_examples.png" width="760" alt="Grad-CAM heatmaps on test posters"></p>

## Experiments

Controlled ResNet-18 runs, changing one factor at a time (same data, splits and seed; 4 epochs each). The train–validation gap measures overfitting.

| Run | Change | Test accuracy | Macro F1 | Train–val gap (pts) |
|---|---|---|---|---|
| A. Reference | Pretrained, all layers trained, augmentation, class weights | 38.6% | 0.395 | 16.8 |
| B. Frozen backbone | Only the output layer trained | 35.1% | 0.344 | −5.1 |
| C. From scratch | No pretrained weights | 22.6% | 0.177 | 0.1 |
| D. No augmentation | No cropping or flipping | 38.4% | 0.384 | 57.1 |
| E. No class weights | Unweighted loss | 37.8% | 0.387 | 19.5 |
| F. Lower learning rate | 3e-5 instead of 1e-4 | 38.3% | 0.395 | 4.4 |
| **Main model** | **ResNet-50, two-stage fine-tuning** | **42.8%** | **0.437** | 39.0 |

- **Transfer learning is essential:** +15.9 points over training from scratch.
- **Fine-tuning beats a frozen backbone** by 3.5 points.
- **Augmentation and a lower learning rate don't change accuracy, but they control overfitting.** Without augmentation the model memorized the training set (93.9% training accuracy); the lower learning rate cut the gap to 4 points.
- **Two follow-ups prompted by the results didn't help, and that was informative.** Merging Action/Adventure and adding a RomCom label lowered performance relative to its baseline (romance without comedy has little distinctive look), and training on English-language films only did not beat training on all languages.

<p align="center"><img src="figures/accuracy_by_decade.png" width="600" alt="Test accuracy by release decade"></p>

## Approach

<p align="center"><img src="figures/architecture.png" width="760" alt="Model architecture"></p>

- **Data:** [Movie Genre from its Poster](https://www.kaggle.com/datasets/neha1703/movie-genre-from-its-poster) (Kaggle, built from IMDb): about 40,000 films with genre tags and poster links. 28,655 posters were still downloadable; each genre was capped at 3,000, leaving 18,186 posters, split 70/15/15 by genre.
- **One label per poster:** 74% of films have several genre tags. Keeping only single-genre films left Animation with 372 posters, so each film is instead labeled with its *rarest* target genre (e.g. "Animation | Comedy" becomes Animation), since that's usually what the poster is selling.
- **Model:** ResNet-50 pretrained on ImageNet with a new dropout + linear head. Stage 1 trains only the head; stage 2 fine-tunes everything at a 10x lower learning rate. Class-weighted cross-entropy, AdamW, crop and flip augmentation (no colour changes, since colour is a genre cue), early stopping.
- **Language data:** each film's original language from [TMDB](https://www.themoviedb.org/) by IMDb ID (99% matched).

## Repository

```
movie-poster-genre/
├── notebooks/poster_genre_end_to_end.ipynb   # full pipeline: data, training, experiments, analysis
├── src/                                      # core pipeline as standalone scripts
│   ├── prepare_data.py    # download, clean, label, balance, split
│   ├── train.py           # two-stage fine-tuning with checkpointing
│   ├── evaluate.py        # test metrics, confusion matrix, Grad-CAM
│   └── config.py, dataset.py, model.py, gradcam.py
├── figures/                                  # figures used in this README
└── docs/                                     # project page (GitHub Pages)
```

## How to run

**Google Colab (recommended):** open the notebook, set the runtime to a T4 GPU and click Run all. Optional Colab secrets: `KAGGLE_API_TOKEN` (the dataset is public, so usually not needed) and `TMDB_TOKEN` (for the language analysis). The first run takes about 1.5 hours, mostly downloading posters and running experiments; everything is cached to Google Drive, so re-runs take about 15 minutes.

**Command line (core pipeline):**

```bash
pip install -r requirements.txt
python -m src.prepare_data     # data/
python -m src.train            # checkpoints/
python -m src.evaluate         # results/
```

## Limitations

- Genre tags describe the film, not the poster, and the single-label rule simplifies multi-genre films; part of the error is label noise.
- About a quarter of poster links no longer work, and training data is concentrated in recent decades.
- Posters are low resolution (about 182 × 268 px), and each experiment was run once with one seed, so differences of about a point are within noise.
- Used as a marketing check, a model like this rewards convention and could discourage original designs; it should inform a designer, not replace one.

**Next steps:** multi-label classification, longer training at the lower learning rate, masking title text to test reliance on it, and relating "genre clarity" to box office performance.

## Data and license

Poster images and genre labels come from IMDb via the Kaggle dataset above and are used for non-commercial research. The images are downloaded by the code and not stored in this repository; figures show small excerpts for analysis. This product uses the TMDB API but is not endorsed or certified by TMDB. Code: MIT License.
