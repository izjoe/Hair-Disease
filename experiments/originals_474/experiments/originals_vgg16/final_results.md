# VGG16 on originals_v1 (474 originals, split_801010: train 378 / val 48 / test 48) — final results

Generated 2026-12-04 22:45 by `experiments/originals_vgg16/pipeline3.py` (state/logs: `experiments/originals_vgg16/run3_final`).

Runs: run 1 = `results/vgg16_originals801010_seed42_20261203_124537` (pad, old config, 5+2 epochs); run 2 = the six `results/vgg16_orig_long_<pad|stretch>_seed<42|1|2>_*` folders; run 3 (final) = `results/vgg16_orig_final_stretch_seed<3..7>_*`, trained with the run-2 STRETCH config exactly (stretch 224×224, max 50 + 50 epochs, EarlyStopping(val_loss, patience 8, restore_best_weights), phase 2 from the best phase-1 weights, batch 8, rest as the old VGG16 config; model = checkpoint with the lowest val_loss).

All runs are scored on the SAME 48 val and 48 test images, each with its own preprocessing, from the saved predictions of its best weights (old runs were not retrained). Macro-F1 = sklearn `f1_score(average="macro", labels=all 10 classes, zero_division=0)`: a class that is never predicted gets F1 = 0 and still counts in the mean. Every class has at least one image in val and in test. 95% CI = percentile bootstrap over the 48 test images, 2000 resamples, seed 42.

## Main table (%, one row per run)

| Model | Preprocessing | Seed | Epochs (p1/p2) | Macro-F1 validation | Accuracy test (95% CI) | Macro-F1 test (95% CI) |
|---|---|---|---|---|---|---|
| VGG16 run 1 | pad | 42 | 5/2 | 46.1 | 43.8 (29.2–58.3) | 40.6 (21.7–50.9) |
| VGG16 run 2 | pad | 42 | 19/9 | 43.1 | 47.9 (33.3–62.5) | 44.1 (25.9–53.2) |
| VGG16 run 2 | pad | 1 | 18/9 | 51.6 | 62.5 (47.9–75.0) | 49.5 (33.8–59.2) |
| VGG16 run 2 | pad | 2 | 31/13 | 42.7 | 54.2 (39.6–68.8) | 49.7 (30.1–60.4) |
| VGG16 run 2 | stretch | 42 | 11/11 | 48.6 | 64.6 (50.0–77.1) | 46.1 (31.8–54.6) |
| VGG16 run 2 | stretch | 1 | 11/9 | 45.5 | 60.4 (45.8–73.0) | 49.3 (32.8–59.0) |
| VGG16 run 2 | stretch | 2 | 15/10 | 39.8 | 62.5 (47.9–77.1) | 52.2 (36.0–61.2) |
| VGG16 run 3 (final) | stretch | 3 | 31/11 | 43.6 | 68.8 (54.2–81.2) | 59.2 (40.4–69.1) |
| VGG16 run 3 (final) | stretch | 4 | 10/12 | 40.0 | 62.5 (47.9–75.0) | 41.3 (29.4–48.3) |
| VGG16 run 3 (final) | stretch | 5 | 17/13 | 45.7 | 56.2 (41.7–70.8) | 38.6 (26.1–46.7) |
| VGG16 run 3 (final) | stretch | 6 | 12/13 | 49.6 | 68.8 (56.2–81.2) | 51.8 (35.7–62.3) |
| VGG16 run 3 (final) | stretch | 7 | 15/10 | 34.6 | 60.4 (45.8–72.9) | 37.3 (25.5–45.1) |

## Summary (mean ± SD over seeds; SD with ddof = 1)

| Model | Preprocessing | Seed | Epochs (p1/p2) | Macro-F1 validation | Accuracy test (95% CI) | Macro-F1 test (95% CI) |
|---|---|---|---|---|---|---|
| VGG16 | stretch, 8 seeds (42, 1, 2, 3, 4, 5, 6, 7) | n=8 | 15.2/11.1 | 43.4 ± 5.0 | 63.0 ± 4.3 | 47.0 ± 7.6 |
| VGG16 | pad, 3 seeds (42, 1, 2) | n=3 | 22.7/10.3 | 45.8 ± 5.1 | 54.9 ± 7.3 | 47.8 ± 3.2 |
| VGG16 | run 1 (pad, seed 42, 5+2 epochs) | n=1 | 5.0/2.0 | 46.1 | 43.8 | 40.6 |

The best configuration is stretch with the run-2 training (8 seeds): it has the highest mean test accuracy (63.0% vs 54.9% for pad and 43.8% for run 1), while its mean test macro-F1 (47.0%) is practically the same as pad (47.8%; the 0.8 pp difference is far below the seed SD) and above run 1 (40.6%). Results vary noticeably between seeds: stretch test accuracy ranges from 56.2% to 68.8% (SD 4.3 pp, macro-F1 SD 7.6 pp); pad test accuracy ranges from 47.9% to 62.5% (SD 7.3 pp, macro-F1 SD 3.2 pp), so differences of a few points between single runs are not meaningful. The test set has only 48 images, so one image ≈ 2.1 percentage points of accuracy and the 95% bootstrap intervals of single runs are about 27 pp wide and overlap for all configurations.

## Summary for the report

| Model | Configuration | Runs | Epochs (phase 1/phase 2, mean) | Validation macro-F1 (%) | Test accuracy (%) | Test macro-F1 (%) |
|---|---|---|---|---|---|---|
| VGG16 | stretch, 8 seeds (42, 1, 2, 3, 4, 5, 6, 7) | 8 | 15.2/11.1 | 43.4 ± 5.0 | 63.0 ± 4.3 | 47.0 ± 7.6 |
| VGG16 | pad, 3 seeds (42, 1, 2) | 3 | 22.7/10.3 | 45.8 ± 5.1 | 54.9 ± 7.3 | 47.8 ± 3.2 |
| VGG16 | run 1 (pad, seed 42, 5+2 epochs) | 1 | 5.0/2.0 | 46.1 | 43.8 | 40.6 |

Values are mean ± SD over seeds (%), rounded to 1 decimal; run 1 is a single run. Test set n = 48 (1 image ≈ 2.1 percentage points).

## Extra metrics (not in the main table)

| Run | Prep | Seed | Selected ckpt | Val acc | Val bal. acc | Test bal. acc | Holdout certain acc | Holdout uncertain acc | Classes never predicted (val / test) |
|---|---|---|---|---|---|---|---|---|---|
| VGG16 run 1 | pad | 42 | phase1 | 52.1 | 51.3 | 41.4 | 10.4 | 6.8 | Contact Dermatitis / Contact Dermatitis |
| VGG16 run 2 | pad | 42 | phase1 | 50.0 | 45.6 | 48.2 | 13.5 | 8.2 | Contact Dermatitis / Contact Dermatitis |
| VGG16 run 2 | pad | 1 | phase1 | 64.6 | 52.0 | 52.3 | 23.9 | 15.1 | Contact Dermatitis; Lichen Planus / Contact Dermatitis; Lichen Planus |
| VGG16 run 2 | pad | 2 | phase1 | 54.2 | 45.4 | 52.4 | 10.4 | 13.7 | Lichen Planus / — |
| VGG16 run 2 | stretch | 42 | phase2 | 62.5 | 52.9 | 51.1 | 14.1 | 16.4 | Alopecia Areata; Contact Dermatitis / Alopecia Areata; Psoriasis |
| VGG16 run 2 | stretch | 1 | phase1 | 60.4 | 48.8 | 50.8 | 27.6 | 20.5 | Contact Dermatitis; Lichen Planus / Contact Dermatitis; Lichen Planus |
| VGG16 run 2 | stretch | 2 | phase2 | 54.2 | 42.3 | 57.4 | 7.4 | 13.7 | Alopecia Areata; Contact Dermatitis; Psoriasis / Alopecia Areata; Contact Dermatitis |
| VGG16 run 3 (final) | stretch | 3 | phase1 | 54.2 | 41.1 | 69.5 | 14.7 | 27.4 | Psoriasis / Psoriasis |
| VGG16 run 3 (final) | stretch | 4 | phase2 | 62.5 | 44.6 | 43.8 | 27.0 | 15.1 | Alopecia Areata; Contact Dermatitis; Lichen Planus; Telogen Effluvium / Alopecia Areata; Contact Dermatitis; Lichen Planus; Telogen Effluvium |
| VGG16 run 3 (final) | stretch | 5 | phase1 | 58.3 | 44.2 | 39.1 | 14.7 | 19.2 | Psoriasis / Alopecia Areata; Lichen Planus; Telogen Effluvium |
| VGG16 run 3 (final) | stretch | 6 | phase2 | 64.6 | 50.7 | 60.3 | 27.0 | 31.5 | Psoriasis; Telogen Effluvium / Lichen Planus; Telogen Effluvium |
| VGG16 run 3 (final) | stretch | 7 | phase1 | 52.1 | 40.4 | 40.2 | 31.3 | 31.5 | Contact Dermatitis; Male Pattern Baldness; Telogen Effluvium / Contact Dermatitis; Folliculitis; Male Pattern Baldness |

Holdout = external DermNet / Roy & Protity images (163 certain, 73 uncertain), each run's own preprocessing. Mean holdout certain / uncertain accuracy: stretch 20.5 / 21.9; pad 16.0 / 12.3; run 1 10.4 / 6.8.

Per-class test F1 (%):

| Run | Prep | Seed | Alopecia Areata | Contact Dermatitis | Folliculitis | Head Lice | Lichen Planus | Male Pattern Baldness | Psoriasis | Seborrheic Dermatitis | Telogen Effluvium | Tinea Capitis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG16 run 1 | pad | 42 | 40.0 | 0.0 | 34.8 | 54.5 | 66.7 | 80.0 | 0.0 | 42.9 | 20.0 | 66.7 |
| VGG16 run 2 | pad | 42 | 80.0 | 0.0 | 36.4 | 40.0 | 50.0 | 85.7 | 0.0 | 53.3 | 28.6 | 66.7 |
| VGG16 run 2 | pad | 1 | 85.7 | 0.0 | 50.0 | 80.0 | 0.0 | 50.0 | 54.5 | 62.5 | 36.4 | 76.2 |
| VGG16 run 2 | pad | 2 | 40.0 | 0.0 | 72.7 | 71.4 | 66.7 | 57.1 | 50.0 | 52.6 | 36.4 | 50.0 |
| VGG16 run 2 | stretch | 42 | 0.0 | 0.0 | 20.0 | 100.0 | 66.7 | 66.7 | 0.0 | 66.7 | 50.0 | 90.9 |
| VGG16 run 2 | stretch | 1 | 66.7 | 0.0 | 50.0 | 54.5 | 0.0 | 80.0 | 46.2 | 60.0 | 57.1 | 78.3 |
| VGG16 run 2 | stretch | 2 | 0.0 | 0.0 | 28.6 | 76.9 | 80.0 | 85.7 | 33.3 | 51.9 | 85.7 | 80.0 |
| VGG16 run 3 (final) | stretch | 3 | 33.3 | 33.3 | 66.7 | 71.4 | 66.7 | 85.7 | 0.0 | 72.7 | 66.7 | 95.7 |
| VGG16 run 3 (final) | stretch | 4 | 0.0 | 0.0 | 40.0 | 76.9 | 0.0 | 100.0 | 50.0 | 75.0 | 0.0 | 70.6 |
| VGG16 run 3 (final) | stretch | 5 | 0.0 | 0.0 | 66.7 | 93.3 | 0.0 | 66.7 | 33.3 | 50.0 | 0.0 | 76.2 |
| VGG16 run 3 (final) | stretch | 6 | 57.1 | 50.0 | 57.1 | 85.7 | 0.0 | 75.0 | 33.3 | 77.8 | 0.0 | 81.5 |
| VGG16 run 3 (final) | stretch | 7 | 22.2 | 0.0 | 0.0 | 76.9 | 0.0 | 0.0 | 57.1 | 60.9 | 66.7 | 88.9 |

Full per-run metrics (incl. per-class precision/recall): `experiments/originals_vgg16/run3_final/all_runs_metrics.json` and `all_runs_metrics.csv`.
