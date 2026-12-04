# originals_474 — VGG16 and MobileNetV2 on 474 de-duplicated original photos

The Kaggle *Hair Diseases* dataset contains many augmented near-copies of the same photo, and these leak across its
train/val/test split (which is why models score ~99% there). This experiment rebuilds the problem from **474 original photos**
(one per group of near-duplicates; Kaggle + Fitzpatrick17k + Mendeley, 10 classes) with a group-level split
**train 378 / val 48 / test 48** (`split_801010`). It trains VGG16 and MobileNetV2 with the same protocol over 8 seeds,
and also evaluates them on an external holdout (DermNet / Roy & Protity, 163 certain + 73 uncertain labels).

## Main results (stretch preprocessing, 8 seeds each: 42, 1, 2, 3, 4, 5, 6, 7; mean ± SD, %)

| Model | Macro-F1 validation | Accuracy test | Macro-F1 test | Holdout certain accuracy | Holdout uncertain accuracy |
|---|---|---|---|---|---|
| VGG16 | 43.4 ± 5.0 | 63.0 ± 4.3 | 47.0 ± 7.6 | 20.5 ± 8.7 | 21.9 ± 7.2 |
| MobileNetV2 | 52.0 ± 3.5 | 72.4 ± 6.6 | 61.9 ± 7.5 | 31.0 ± 3.2 | 29.5 ± 3.1 |

Val and test have 48 images each (1 test image ≈ 2.1 percentage points), so single-run 95% CIs are ~25–30 points wide.
Macro-F1 = sklearn `f1_score(average="macro", labels=all 10 classes, zero_division=0)`; test CIs = bootstrap, 2000 resamples, seed 42.
Per-run tables: `experiments/originals_vgg16/final_results.md` (also run 1 and the pad vs stretch comparison) and
`experiments/originals_mobilenetv2/final_results.md`.

## Protocol (identical for both models)

- Input: raw RGB 0–255, **stretch**-resized to 224×224 (PIL LANCZOS); model-specific `preprocess_input` and the augmentation
  (RandomFlip horizontal, RandomRotation 0.05, RandomTranslation 0.1, RandomZoom 0.1) are layers inside the model.
- Phase 1: frozen ImageNet backbone, new head. Phase 2: fine-tune the top of the backbone, starting from the best phase-1 weights.
  Max 50 epochs per phase, EarlyStopping(val_loss, patience 8, restore_best_weights), ReduceLROnPlateau(val_loss, 0.5, patience 2),
  batch 8, legacy Adam. Final model = checkpoint with the lowest val_loss.
- Model-specific settings:
  - VGG16: GAP → Dense 512 ReLU → Dropout 0.5 → Dense 10; lr 1e-3 / 1e-5; `block5_conv1` onward unfrozen.
  - MobileNetV2 (alpha 1.0, from `notebooks/MobileNetV2_HD.ipynb` of the earlier Colab work): GAP → Dropout 0.3 → Dense 10;
    lr 1e-3 / 1e-5; layers ≥ 100 unfrozen with BatchNorm kept frozen. See `experiments/originals_mobilenetv2/CONFIG_AND_CHANGES.md`.

## Folder layout

This folder mirrors the original project layout, so the scripts find each other with relative paths (project root = this folder).

| Path | What |
|---|---|
| `data_merged/README.md`, `data_merged/_scripts/` | building the merged, de-duplicated `merged_v1` dataset (hashing, embeddings, SIFT verification, groups, split) |
| `data_merged/merged_v1/` | `manifest.csv`, `split_stats.json`, `verification.json` (the holdout image list `holdout_external.csv` is not included, see below) |
| `data_merged/originals_v1/` | `selection_originals.csv` (the 474 originals + `split_801010`), `split_801010_stats.json`, `_scripts/` (selection and split) |
| `experiments/originals_vgg16/` | `pipeline.py` (run 1), `pipeline2.py` (run 2: pad vs stretch, seeds 42/1/2), `pipeline3.py` (final stretch seeds 3–7 + results table) |
| `experiments/originals_mobilenetv2/` | `model_mnv2.py`, `pipeline_mnv2.py` (8 seeds + VGG16 vs MobileNetV2 table) |
| `results/<run>/` | per run: `config.json`, `history.csv`, `log_phase*.csv`, `model_selection.json`, `metrics.json`, `predictions_*.csv` (val, test, robustness copies; no holdout), `learning_curves.png`, confusion matrices |
| `results/vgg16_seed42_20261107_211549/config.json` | base VGG16 hyper-parameters, read by the VGG16 pipelines |
| `scripts/scin_test/vgg16_model.py` | rebuilds the earlier full-Kaggle VGG16 (used only by run 1's comparison step) |

Model weights, images and logs are not in the repo.

## Getting the data

The datasets are shared privately on the team Google Drive: `HairDiseases_originals_v1.zip` (the 474 originals,
`{train,val,test}/<class>/`, byte-identical source files) and `HairDiseases_merged_v1.zip` (the merged dataset). Ask the team for access.
The **external holdout (DermNet, Roy & Protity) is not redistributed** (no licence): neither the images nor their file list
(`holdout_external.csv`), nor per-image holdout predictions, are in this repo. Only summary numbers are kept (holdout accuracy,
balanced accuracy, macro-F1, accuracy per source in `metrics.json`, `summary.md` and the tables). The Kaggle augmented copies used for the "robustness" evaluation are not in the zip either.

```bash
unzip HairDiseases_originals_v1.zip -d /some/where
python prepare_stretch_from_zip.py /some/where/HairDiseases_originals_v1   # -> data_merged/originals_v1/processed_224_stretch/{train,val,test}
```

The dataset-building scripts (`data_merged/_scripts/`, `data_merged/originals_v1/_scripts/`) are included for provenance. They
need the raw source downloads, which are not in the repo; set `HAIR_SOURCES_DIR` to the folder that contains them
(`external_raw/`, `fitzpatrick17k_check/`, …; default `./sources`).

## Running

```bash
# MobileNetV2, 8 seeds (resume-safe: re-run the same command after an interruption; finished steps are skipped)
cd experiments/originals_mobilenetv2
HAIR_EVAL_AVAILABLE_ONLY=1 nohup caffeinate -dims python -B pipeline_mnv2.py "$PWD/runs_new" > runs_new.log 2>&1 &
MNV2_SMOKE=1 HAIR_EVAL_AVAILABLE_ONLY=1 python -B pipeline_mnv2.py /tmp/mnv2_smoke   # quick test: 1 epoch per phase, seed 42

# VGG16 final stretch seeds 3-7 + results table over all VGG16 runs
cd experiments/originals_vgg16
HAIR_EVAL_AVAILABLE_ONLY=1 python -B pipeline3.py "$PWD/run3_new"
```

- Each run writes `results/<model>_..._seed<k>_<timestamp>/`, and the driver folder gets `DONE` (and `ERROR.md` if a step failed twice).
- `HAIR_EVAL_AVAILABLE_ONLY=1` skips evaluation sets whose images you do not have (robustness copies). Without it, evaluation
  stops if any image is missing. Without `data_merged/merged_v1/holdout_external.csv` the holdout evaluation is skipped.
- The new runs are not included in the stored `runs.json` / tables; the result tables in this folder come from the stored predictions.
- `pipeline2.py` (run 2) starts with a `prep` step that needs the raw sources. With only the zip, use `prepare_stretch_from_zip.py`
  for stretch. The pad variant (`processed_224`) is built by `experiments/originals_vgg16/prepare_data.py` (shrink + black padding,
  as the Kaggle v3 images), which also reads the raw sources.

## Environment

macOS on Apple silicon (M2, 8 GB), Python 3.11, TensorFlow 2.15 with Keras 2:

```bash
pip install tensorflow==2.15.1 tensorflow-metal==1.2.0 numpy==1.26.4 pandas scikit-learn matplotlib pillow scipy
# dataset-building scripts only: imagehash, opencv-python
```

On Linux / Colab, use `tensorflow==2.15.1` without `tensorflow-metal`. These scripts use the Keras 2 API (`tf.keras`, legacy Adam,
`.weights.h5` checkpoints) and are not tested with Keras 3. One seed takes about 3–5 minutes on an M2.
