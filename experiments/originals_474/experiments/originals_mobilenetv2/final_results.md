# MobileNetV2 on originals_v1 (474 originals, split_801010: train 378 / val 48 / test 48) — final results

Generated 2026-12-04 23:34 by `experiments/originals_mobilenetv2/pipeline_mnv2.py` (state/logs: `experiments/originals_mobilenetv2/runs_final`).

Protocol identical to the VGG16 final runs (`experiments/originals_vgg16/final_results.md`): stretch 224×224, max 50 + 50 epochs, EarlyStopping(val_loss, patience 8, restore_best_weights), phase 2 from the best phase-1 weights, batch 8, model = checkpoint with the lowest val_loss. MobileNetV2 settings from `notebooks/MobileNetV2_HD.ipynb` (alpha 1.0, GAP → Dropout 0.3 → Dense 10, Adam 1e-3 / 1e-5, layers ≥ 100 unfrozen in phase 2 with BatchNorm frozen); see `CONFIG_AND_CHANGES.md`.

Macro-F1 = sklearn `f1_score(average="macro", labels=all 10 classes, zero_division=0)` (a class never predicted counts as F1 = 0). 95% CI = percentile bootstrap over the 48 test images, 2000 resamples, seed 42.

## Main table (%, one row per run)

| Model | Preprocessing | Seed | Epochs (p1/p2) | Macro-F1 validation | Accuracy test (95% CI) | Macro-F1 test (95% CI) |
|---|---|---|---|---|---|---|
| MobileNetV2 | stretch | 42 | 17/13 | 50.0 | 64.6 (50.0–77.1) | 50.6 (34.3–59.4) |
| MobileNetV2 | stretch | 1 | 23/9 | 52.5 | 81.2 (68.8–91.7) | 70.8 (50.5–80.0) |
| MobileNetV2 | stretch | 2 | 20/16 | 49.9 | 72.9 (60.4–83.3) | 62.6 (42.0–73.1) |
| MobileNetV2 | stretch | 3 | 17/10 | 53.5 | 66.7 (52.1–79.2) | 58.6 (37.8–69.5) |
| MobileNetV2 | stretch | 4 | 27/12 | 54.7 | 79.2 (66.7–89.6) | 68.7 (49.5–79.5) |
| MobileNetV2 | stretch | 5 | 19/17 | 53.3 | 77.1 (64.6–87.5) | 69.2 (48.6–77.9) |
| MobileNetV2 | stretch | 6 | 26/21 | 45.3 | 72.9 (60.4–83.3) | 61.2 (40.5–72.0) |
| MobileNetV2 | stretch | 7 | 27/9 | 56.7 | 64.6 (50.0–79.2) | 53.3 (36.3–62.7) |

## Summary (mean ± SD over seeds; SD with ddof = 1)

| Model | Preprocessing | Seed | Epochs (p1/p2) | Macro-F1 validation | Accuracy test (95% CI) | Macro-F1 test (95% CI) |
|---|---|---|---|---|---|---|
| MobileNetV2 | stretch, 8 seeds (42, 1, 2, 3, 4, 5, 6, 7) | n=8 | 22.0/13.4 | 52.0 ± 3.5 | 72.4 ± 6.6 | 61.9 ± 7.5 |

## VGG16 vs MobileNetV2 (stretch; mean ± SD over seeds, %)

| Model | Preprocessing | Seeds | Epochs (p1/p2) | Macro-F1 validation | Accuracy test | Macro-F1 test | Holdout certain accuracy | Holdout uncertain accuracy |
|---|---|---|---|---|---|---|---|---|
| VGG16 | stretch | 8 (42, 1, 2, 3, 4, 5, 6, 7) | 15.2/11.1 | 43.4 ± 5.0 | 63.0 ± 4.3 | 47.0 ± 7.6 | 20.5 ± 8.7 | 21.9 ± 7.2 |
| MobileNetV2 | stretch | 8 (42, 1, 2, 3, 4, 5, 6, 7) | 22.0/13.4 | 52.0 ± 3.5 | 72.4 ± 6.6 | 61.9 ± 7.5 | 31.0 ± 3.2 | 29.5 ± 3.1 |

Holdout = external DermNet / Roy & Protity images (163 certain, 73 uncertain), stretch preprocessing. Test set n = 48 (1 image ≈ 2.1 percentage points).

## Extra metrics

| Seed | Selected ckpt | Val acc | Val bal. acc | Test bal. acc | Holdout certain acc | Holdout uncertain acc | Classes never predicted (val / test) |
|---|---|---|---|---|---|---|---|
| 42 | phase1 | 68.8 | 50.7 | 51.5 | 28.8 | 31.5 | Contact Dermatitis / Contact Dermatitis; Telogen Effluvium |
| 1 | phase1 | 68.8 | 54.0 | 68.3 | 37.4 | 27.4 | Contact Dermatitis / Contact Dermatitis |
| 2 | phase1 | 66.7 | 50.8 | 59.9 | 30.7 | 23.3 | Contact Dermatitis / Contact Dermatitis |
| 3 | phase2 | 68.8 | 54.0 | 59.0 | 29.4 | 31.5 | Contact Dermatitis / Contact Dermatitis |
| 4 | phase1 | 70.8 | 55.4 | 67.7 | 34.4 | 32.9 | Contact Dermatitis / Contact Dermatitis |
| 5 | phase2 | 70.8 | 55.7 | 68.0 | 28.2 | 31.5 | Contact Dermatitis; Psoriasis / Contact Dermatitis |
| 6 | phase1 | 66.7 | 48.8 | 58.8 | 30.1 | 28.8 | Alopecia Areata; Contact Dermatitis / Contact Dermatitis |
| 7 | phase1 | 70.8 | 57.9 | 53.6 | 28.8 | 28.8 | Contact Dermatitis / Contact Dermatitis; Telogen Effluvium |

Per-class test F1 (%):

| Seed | Alopecia Areata | Contact Dermatitis | Folliculitis | Head Lice | Lichen Planus | Male Pattern Baldness | Psoriasis | Seborrheic Dermatitis | Telogen Effluvium | Tinea Capitis |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 25.0 | 0.0 | 85.7 | 82.4 | 66.7 | 85.7 | 22.2 | 50.0 | 0.0 | 88.0 |
| 1 | 80.0 | 0.0 | 100.0 | 87.5 | 66.7 | 100.0 | 54.5 | 80.0 | 50.0 | 88.9 |
| 2 | 66.7 | 0.0 | 66.7 | 87.5 | 66.7 | 100.0 | 44.4 | 55.6 | 50.0 | 88.9 |
| 3 | 40.0 | 0.0 | 75.0 | 77.8 | 66.7 | 66.7 | 54.5 | 50.0 | 80.0 | 75.0 |
| 4 | 80.0 | 0.0 | 85.7 | 93.3 | 50.0 | 80.0 | 50.0 | 62.5 | 85.7 | 100.0 |
| 5 | 80.0 | 0.0 | 80.0 | 87.5 | 66.7 | 100.0 | 36.4 | 75.0 | 80.0 | 87.0 |
| 6 | 40.0 | 0.0 | 100.0 | 87.5 | 66.7 | 80.0 | 50.0 | 63.2 | 40.0 | 84.6 |
| 7 | 57.1 | 0.0 | 57.1 | 80.0 | 66.7 | 100.0 | 33.3 | 55.6 | 0.0 | 83.3 |
