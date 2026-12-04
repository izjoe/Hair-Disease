# VGG16 on originals_v1 (split_801010) — summary

Run: `results/vgg16_originals801010_seed42_20261203_124537` | same config as `results/vgg16_seed42_20261107_211549` (5+5 epochs, lr 1e-3/1e-5, batch 8, seed 42) | no bug fixes applied (see checkpoint_50.md).
Selected checkpoint: phase1 (lower val loss, as the old run).
Epochs: 7 | val acc best checkpoint 0.667 | train acc (no aug) 0.815.

| set | n | accuracy % (95% CI) | balanced acc % | macro-F1 % | conf correct / wrong |
|---|---|---|---|---|---|
| new: originals_test | 48 | 43.8 (29.2–58.3) | 41.4 | 40.6 | 0.89 / 0.66 |
| new: originals_val | 48 | 52.1 (37.5–66.7) | 51.3 | 46.1 | 0.81 / 0.67 |
| new: robustness_test_copies | 1245 (37 groups) | 37.9 (24.5–56.3) | 39.5 | 34.9 | 0.76 / 0.68 |
| new: holdout_certain_A_stretch | 163 | 29.4 (22.7–36.2) | 15.4 | 15.7 | 0.80 / 0.69 |
| new: holdout_certain_pad | 163 | 10.4 (6.1–15.3) | 20.5 | 6.5 | 0.65 / 0.68 |
| new: holdout_uncertain_A_stretch | 73 | 28.8 (19.1–39.7) | 33.7 | 33.0 | 0.78 / 0.71 |
| new: holdout_uncertain_pad | 73 | 6.8 (1.4–13.7) | 22.5 | 7.4 | 0.90 / 0.69 |
| old: holdout_certain_A_stretch | 163 | 21.5 (15.3–27.6) | 25.7 | 15.1 | 0.99 / 0.92 |
| old: holdout_certain_pad | 163 | 22.1 (15.9–28.8) | 27.4 | 20.3 | 0.97 / 0.91 |
| old: holdout_uncertain_A_stretch | 73 | 43.8 (32.9–56.2) | 44.5 | 38.6 | 0.96 / 0.95 |
| old: holdout_uncertain_pad | 73 | 35.6 (24.7–46.6) | 47.6 | 45.7 | 0.93 / 0.89 |

**Comparison (accuracy %)**

| model | Kaggle-style test | external certain | external uncertain |
|---|---|---|---|
| old VGG16 (published numbers) | 88.82 (v3 test, n=1753, leaked: copies of test photos in train) | 37.9 (n=272 incl. Fitzpatrick/Mendeley) | 43.8 (n=73) |
| old VGG16, same 163/73 holdout, Variant A | — | 21.5 (15.3–27.6) | 43.8 (32.9–56.2) |
| new VGG16 (originals), Variant A | 43.8 (29.2–58.3) (n=48, no leakage) | 29.4 (22.7–36.2) | 28.8 (19.1–39.7) |
| new VGG16, pad (training preprocessing) | — | 10.4 (6.1–15.3) | 6.8 (1.4–13.7) |
- new, certain A, by source: DermNet 30.3% (n=152), Roy & Protity 18.2% (n=11)
- old, certain A, by source: DermNet 21.7% (n=152), Roy & Protity 18.2% (n=11)
- Old model cross-check vs earlier external run: {'matched': 236, 'same_prediction': 1.0}

Notes: external sets differ (old 272 certain incl. Fitzpatrick/Mendeley; new holdout 163 certain = DermNet + Roy & Protity only,
since Fitzpatrick/Mendeley are now in train/val/test). Old model's Kaggle number is inflated by leakage. Test/val have 48 images:
wide CIs. Robustness set = Kaggle augmented copies of the 37 Kaggle test photos (group bootstrap). Macro metrics on external sets
are over the true classes present. Files: metrics.json, predictions_*.csv, cm_*.png, learning_curves.png.

**Observations** (added after the run): phase 1 ran all 5 epochs without early stopping, so phase 2 started from epoch-5 weights
(old behaviour, see checkpoint_50 #7); phase 2 stopped after 2 epochs and the phase-1 checkpoint (epoch 4) was selected.
The new model over-predicts Folliculitis (19/48 test predictions; 95/163 on the pad holdout) — the likely reason pad < stretch.
Robustness: copies of test photos whose original was classified correctly are 90% correct, the others 27%.
