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

## Shortcut analysis (padding hypothesis)

Share of predictions = Folliculitis (%, pooled over 3 seeds; true Folliculitis share: test 8.3%, holdout certain 1.2%, uncertain 4.1%):

| model | input | test | holdout |
|---|---|---|---|
| pad | pad | 20.1 | 33.9 |
| pad | stretch | nan | 23.0 |
| stretch | pad | nan | 23.6 |
| stretch | stretch | 9.0 | 17.1 |

Folliculitis prediction rate (%) by pad_fraction bin (test + holdout, pooled over seeds; n in brackets):

| model | input | 0 | 0–10% | 10–25% | >25% |
|---|---|---|---|---|---|
| pad | pad | 13.3 (30) | 26.7 (15) | 34.4 (183) | 31.7 (624) |
| pad | stretch | 16.7 (6) | 13.3 (15) | 23.6 (165) | 23.2 (522) |
| stretch | pad | 0.0 (6) | 0.0 (15) | 26.7 (165) | 23.6 (522) |
| stretch | stretch | 10.0 (30) | 0.0 (15) | 17.5 (183) | 15.9 (624) |

pad_fraction in TRAIN (pad variant; mean %, share with > 25% padding, share with no padding):

| class | n | mean | >25% | none |
|---|---|---|---|---|
| Alopecia Areata | 22 | 3.1 | 9.1 | 90.9 |
| Contact Dermatitis | 4 | 34.4 | 100.0 | 0.0 |
| Folliculitis | 29 | 30.7 | 89.7 | 10.3 |
| Head Lice | 64 | 29.4 | 84.4 | 6.2 |
| Lichen Planus | 18 | 26.7 | 77.8 | 22.2 |
| Male Pattern Baldness | 24 | 28.6 | 83.3 | 16.7 |
| Psoriasis | 36 | 27.1 | 72.2 | 8.3 |
| Seborrheic Dermatitis | 59 | 27.5 | 67.8 | 5.1 |
| Telogen Effluvium | 28 | 30.7 | 89.3 | 10.7 |
| Tinea Capitis | 94 | 30.0 | 87.2 | 12.8 |

| source (train) | n | mean | >25% | none |
|---|---|---|---|---|
| fitzpatrick | 40 | 22.0 | 40.0 | 2.5 |
| kaggle | 292 | 27.9 | 81.2 | 18.8 |
| mendeley | 46 | 30.5 | 87.0 | 0.0 |

| set | n | mean pad % | >25% | none |
|---|---|---|---|---|
| holdout_certain | 163 | 32.0 | 90.2 | 0.0 |
| holdout_uncertain | 73 | 25.7 | 37.0 | 2.7 |
| robustness | 1245 | 28.1 | 81.6 | 18.4 |
| test | 48 | 26.9 | 70.8 | 16.7 |
| train | 378 | 27.6 | 77.5 | 14.8 |
| val | 48 | 28.4 | 81.2 | 10.4 |

Share of Folliculitis among TRAIN images per pad bin: 0: 5.4%, 0-10%: 0.0%, 10-25%: 0.0%, >25%: 8.9%

## Grad-CAM (pad, seed 42; block5_conv3)

Grid: `results/vgg16_orig_long_pad_seed42_20261203_133142/gradcam_folliculitis_holdout.png` (third-party images — never commit).

| holdout images | n | padding area % | Grad-CAM mass on padding % | outer-10% photo border area % | CAM mass on border % |
|---|---|---|---|---|---|
| predicted Folliculitis | 135 | 30.5 | 37.5 | 24.4 | 23.5 |
| predicted other | 101 | 29.4 | 10.2 | 24.8 | 23.1 |
| grid (12 shown) | 12 | 31.4 | 27.6 | 24.1 | 20.2 |
| padded images, pred Folliculitis | 134 | 30.7 | 37.8 | 24.3 | 23.4 |
| padded images, pred other | 100 | 29.7 | 10.3 | 24.7 | 22.8 |

<!--GRADCAM_CONCLUSION-->**Grad-CAM conclusion (visual review of the 12-image grid + the numbers above):** in 8 of the 12 images the
strongest activation lies on the scalp or the lesion (scales, crusts, hair partings). In 3 it lies on borders or corners: the black
padding/photo edge in the Mendeley and Roy & Protity examples, and a source logo in one. In 1 it overlaps the ©Dermnet.com watermark.
Over all 135 holdout images predicted Folliculitis, 37.5% of the Grad-CAM mass falls on padding (padding = 30.5% of the area), against
10.2% for images predicted as another class (padding 29.4% of the area). So padding contributes to Folliculitis predictions, but it is
not the main driver: the stretch models, which see no padding at all, also over-predict Folliculitis (17.1% of holdout predictions vs
a true share of about 2%). Training padding is almost the same in every class (mean 27–34%, except Alopecia Areata at 3%), so the
model cannot have learned 'padding = Folliculitis' from the training data. A more likely cause is the shift between the DermNet-style
holdout and the training photos.<!--/GRADCAM_CONCLUSION-->

## Overfitting check (selected checkpoint)

| variant | seed | train acc (no aug) | val acc | gap (pp) |
|---|---|---|---|---|
| pad | 42 | 86.0 | 68.8 | +17.2 |
| pad | 1 | 85.2 | 64.6 | +20.6 |
| pad | 2 | 85.7 | 75.0 | +10.7 |
| stretch | 42 | 74.6 | 62.5 | +12.1 |
| stretch | 1 | 70.6 | 62.5 | +8.1 |
| stretch | 2 | 86.0 | 64.6 | +21.4 |

## What this means

<!--WHAT_THIS_MEANS-->Training longer, with phase 2 starting from the best phase-1 weights, helped on the originals test set:
pad models reach 47.9% (33.3–62.5), 62.5% (47.9–75.0) and 54.2% (39.6–68.8), and stretch models 64.6% (50.0–77.1), 60.4% (45.8–73.0)
and 62.5% (47.9–77.1), against 43.8% (29.2–58.3) in run 1. With only 48 test images all these intervals overlap, so pad vs stretch is
not clearly different (means 54.9 ± 7.3 vs 62.5 ± 2.1). On the external holdout the models stay weak (about 16% on the certain images
for both variants, below run 1's 29.4% and the old model's 21.5%), so the gains do not transfer to new image sources. The models
over-predict Folliculitis; padding adds to this but does not explain it, because stretch models do it too. Train accuracy without
augmentation is 8–21 points above val accuracy, so the models still overfit the 378 training photos.<!--/WHAT_THIS_MEANS-->

Notes: test/val have 48 images (1 image ≈ 2.1 pp); robust copies = Kaggle augmented copies of the 37 Kaggle test photos
(group bootstrap CI); macro metrics on the holdout are over the true classes present. Run 1's holdout 'stretch' was a TF bilinear
resize of the original file; run 2's stretch copies are PIL LANCZOS resizes (very close). Per-run files: metrics.json,
predictions_eval_*.csv, cm_eval_*.png, learning_curves.png, history.csv, model_selection.json.
