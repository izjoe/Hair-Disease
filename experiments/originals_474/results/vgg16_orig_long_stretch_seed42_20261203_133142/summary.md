# Run vgg16_orig_long_stretch_seed42_20261203_133142

Full report: `experiments/originals_vgg16/run2_summary.md`.

# VGG16 on originals_v1 — run 2 (long training + padding-shortcut test)

Pipeline: `experiments/originals_vgg16/pipeline2.py`; logs/state: `experiments/originals_vgg16/run2`. Generated 2026-12-03 13:56.

**Changes vs run 1** (everything else identical: legacy Adam, lr 1e-3 / 1e-5, frozen backbone then block5 fine-tuning, same augmentation
layers, sparse CE, batch 8, ReduceLROnPlateau(factor 0.5, patience 2) kept): max epochs 50 + 50; EarlyStopping(val_loss, patience 8,
restore_best_weights) in both phases; phase 2 starts from the best phase-1 weights; final model = lower val loss of the two phase
checkpoints; grid pad/stretch × seed 42/1/2. With patience 8 the old ReduceLROnPlateau now actually lowers the LR.

## Main table (accuracy %; holdout = own preprocessing, 'other' = the other preprocessing)

| variant | seed | epochs p1/p2 | best val loss | val acc | test acc (95% CI) | robust copies | holdout certain | holdout uncertain | certain (other prep) | train acc no-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| pad | 42 | 19/9 | 2.006 | 68.8 | 47.9 (33.3–62.5) | 43.0 | 13.5 | 8.2 | 27.6 | 86.0 |
| pad | 1 | 18/9 | 1.926 | 64.6 | 62.5 (47.9–75.0) | 39.4 | 23.9 | 15.1 | 32.5 | 85.2 |
| pad | 2 | 31/13 | 1.563 | 75.0 | 54.2 (39.6–68.8) | 45.9 | 10.4 | 13.7 | 12.3 | 85.7 |
| stretch | 42 | 11/11 | 2.823 | 62.5 | 64.6 (50.0–77.1) | 43.2 | 14.1 | 16.4 | 8.6 | 74.6 |
| stretch | 1 | 11/9 | 2.253 | 62.5 | 60.4 (45.8–73.0) | 34.1 | 27.6 | 20.5 | 9.2 | 70.6 |
| stretch | 2 | 15/10 | 2.409 | 64.6 | 62.5 (47.9–77.1) | 42.2 | 7.4 | 13.7 | 5.5 | 86.0 |

**Mean ± SD over the 3 seeds**

| variant | epochs p1/p2 | val acc | test acc | robust copies | holdout certain | holdout uncertain | certain (other prep) |
|---|---|---|---|---|---|---|---|
| pad | 23/10 | 69.4 ± 5.2 | 54.9 ± 7.3 | 42.8 ± 3.3 | 16.0 ± 7.1 | 12.3 ± 3.6 | 24.1 ± 10.6 |
| stretch | 12/10 | 63.2 ± 1.2 | 62.5 ± 2.1 | 39.9 ± 5.0 | 16.4 ± 10.3 | 16.9 ± 3.4 | 7.8 ± 2.0 |
| run 1 (pad, 5+2 epochs, seed 42) | 5/2 | 66.7 | 43.8 (29.2–58.3) | 37.9 | 10.4 (pad) / 29.4 (stretch) | 6.8 / 28.8 | — |
| old VGG16 (leaked Kaggle data) | 4/4 | — | 88.82 (leaked v3 test) | — | 21.5 | 43.8 | — |

Holdout certain accuracy by source (own preprocessing): pad s42: DermNet 12.5, Roy & Protity 27.3; pad s1: DermNet 25.0, Roy & Protity 9.1; pad s2: DermNet 9.9, Roy & Protity 18.2; stretch s42: DermNet 14.5, Roy & Protity 9.1; stretch s1: DermNet 27.6, Roy & Protity 27.3; stretch s2: DermNet 7.2, Roy & Protity 9.1

