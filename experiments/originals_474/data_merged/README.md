# Hair Diseases: merged dataset `merged_v1`

Kaggle *Hair Diseases* images (cleaned v3, 224×224) merged with certain-label Fitzpatrick17k and Mendeley images. The split is at **group level**:
near-copies of one photograph never fall in different splits or folds. Built 2026-12-02 with seed 42. No model was trained in this step.

## Contents (`data_merged/`)

| path | what |
|---|---|
| `merged_v1/manifest.csv` | one row per image: `path` (relative to the project root), `filename`, `class`, `source`, `split` (trainval/test), `fold` (0–4; test = -1), `group_id`, `group_size`, `md5`, `v3_split`, `original_path` |
| `merged_v1/tree/` | relative symlinks: `test/<class>/`, `trainval/fold_k/<class>/` |
| `merged_v1/holdout_external.csv` | external images that are **never** used for training or test (see below). *Not included in the team repo (unlicensed sources).* |
| `merged_v1/split_stats.json` | counts per split, fold and class, and groups per class/fold |
| `merged_v1/verification.json`, `verification.log` | step-5 verification (all checks) |
| `external_224/` | processed Fitzpatrick/Mendeley images (224×224) |
| `selection.csv` | all candidate images and their role (merged / holdout) |
| `label_conflicts.csv` | images excluded because their group contains more than one label |
| `removed_false_edges.csv` | duplicate links removed after visual review (false SIFT matches) |
| `_work/` | hashes, embeddings, candidate and verified pairs, groups (intermediate) |
| `_scripts/01–08` | the full pipeline, in order |
| `../data_kaggle/raw/` + `raw_md5.csv` | byte-exact backup of the original Kaggle download (12,000 files, md5 verified) |

## Sources and selection
- **Kaggle** *Hair Diseases* (sundarannamalai), cleaned v3: 11,389 images used. The old train/val/test split is ignored (kept in `v3_split`).
- **Fitzpatrick17k** (50) and **Mendeley** *32 Curated Categories of Skin Disease Images* (59): only images with a **certain** label mapping.
  These are preprocessed exactly like Kaggle v3: EXIF transpose, RGB, shrink-only LANCZOS thumbnail to 224, centred on black 224×224, JPEG q95.
- **Holdout, not in the merged set:** DermNet and Roy & Protity (certain labels, but no redistribution licence: 163) and all **uncertain** external images (73).
  They are listed in `holdout_external.csv` for separate external evaluation only. None is byte-identical to a merged image.

## Duplicate grouping
1. Candidate pairs over all merged images (all classes, all old splits): 15 nearest neighbours by crop×mirror pHash (distance ≤ 12)
   plus 10 nearest by MobileNetV2 cosine (≥ 0.90, catches rotated copies). This gives 138,720 pairs.
2. Each pair is verified: **duplicate = identical md5 OR (SIFT+RANSAC inliers ≥ 8 AND warped NCC ≥ 0.6)**. This gives 96,660 strict links.
3. 2 links were removed after visual review (`removed_false_edges.csv`). They were the only bridges joining 40 Alopecia Areata and 43 Male Pattern
   Baldness images: different photos with the same back-of-head pose on a white background.
4. `group_id` = connected components of the remaining links. Groups with more than one label are excluded: 2 groups, 304 images
   (Contact Dermatitis 221 + Seborrheic Dermatitis 59; Seborrheic Dermatitis 15 + Psoriasis 9).
5. Result: **11,498 images in 473 groups.** The Kaggle set is heavily augmented (rotations, crops, flips of few originals), so groups are large:
   median 5, max 226. The earlier `resplit_v3` grouping found ~5,840 groups and left many copies across splits.
6. Sensitivity (not used): at inliers ≥ 12 and NCC ≥ 0.7 there would be 508 groups instead of 473. No group is held together only by weak links.

## Split
- **test**: about 15% of every (class, source) stratum, chosen as whole groups (best of 5,000 seeded group orders).
- **trainval**: 5 folds. Per class, groups are assigned largest first to the fold with the fewest images of that class.
- Contact Dermatitis has only 6 groups (one in test, one per fold), so its fold sizes are uneven. This was agreed and accepted.

### Images per class
| class | trainval | test | total | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|---|---|---|
| Alopecia Areata | 1014 | 179 | 1193 | 180 | 218 | 218 | 217 | 181 |
| Contact Dermatitis | 835 | 136 | 971 | 226 | 213 | 136 | 134 | 126 |
| Folliculitis | 1020 | 180 | 1200 | 204 | 211 | 210 | 211 | 184 |
| Head Lice | 1065 | 188 | 1253 | 204 | 228 | 203 | 203 | 227 |
| Lichen Planus | 1015 | 179 | 1194 | 190 | 190 | 189 | 222 | 224 |
| Male Pattern Baldness | 942 | 166 | 1108 | 191 | 188 | 188 | 188 | 187 |
| Psoriasis | 964 | 170 | 1134 | 193 | 193 | 193 | 193 | 192 |
| Seborrheic Dermatitis | 937 | 165 | 1102 | 182 | 212 | 181 | 181 | 181 |
| Telogen Effluvium | 972 | 172 | 1144 | 198 | 181 | 184 | 205 | 204 |
| Tinea Capitis | 1019 | 180 | 1199 | 204 | 204 | 204 | 204 | 203 |
| **Total** | 9783 | 1715 | 11498 | 1972 | 2038 | 1906 | 1958 | 1909 |

### Groups per class (the independent units)
| class | test images | test groups | trainval groups | groups fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|---|---|---|
| Alopecia Areata | 179 | 4 | 24 | 4 | 5 | 5 | 5 | 5 |
| Contact Dermatitis | 136 | 1 | 5 | 1 | 1 | 1 | 1 | 1 |
| Folliculitis | 180 | 5 | 31 | 4 | 5 | 5 | 5 | 12 |
| Head Lice | 188 | 10 | 70 | 20 | 3 | 22 | 22 | 3 |
| Lichen Planus | 179 | 2 | 20 | 5 | 5 | 4 | 3 | 3 |
| Male Pattern Baldness | 166 | 4 | 26 | 6 | 5 | 5 | 5 | 5 |
| Psoriasis | 170 | 7 | 39 | 14 | 6 | 6 | 7 | 6 |
| Seborrheic Dermatitis | 165 | 6 | 67 | 17 | 4 | 15 | 15 | 16 |
| Telogen Effluvium | 172 | 3 | 31 | 6 | 7 | 6 | 6 | 6 |
| Tinea Capitis | 180 | 4 | 114 | 21 | 23 | 24 | 23 | 23 |
| **Total** | 1715 | 46 | 427 | 98 | 64 | 93 | 92 | 80 |

### External images per split
| class | source | trainval | test |
|---|---|---|---|
| Folliculitis | fitzpatrick | 8 | 1 |
| Head Lice | mendeley | 50 | 9 |
| Psoriasis | fitzpatrick | 15 | 3 |
| Seborrheic Dermatitis | fitzpatrick | 20 | 3 |

## How to evaluate: report group-level (cluster) bootstrap CIs
Images in one group are augmented copies of **one photograph**. The test set has 1,715 images but only **46 independent groups** (Contact Dermatitis: 1, Lichen Planus: 2, Telogen Effluvium: 3).
An image-level CI or binomial CI would be far too narrow. **Report test accuracy (and macro-F1) with a group-level bootstrap 95% CI**:
resample the test *groups* with replacement (for example 10,000 times), take all images of each drawn group, recompute the metric, and report the 2.5–97.5 percentiles.
Per-class CIs are not meaningful for classes with 1–3 test groups. Report those per-class numbers as point estimates and give the number of groups.
For CV, also report mean ± SD over the 5 folds.

```python
import numpy as np, pandas as pd
def cluster_bootstrap(df, metric, n=10000, seed=42):  # df: test rows with group_id, y_true, y_pred
    rng = np.random.default_rng(seed); groups = df.group_id.unique(); by = {g: d for g, d in df.groupby('group_id')}
    stats = [metric(pd.concat([by[g] for g in rng.choice(groups, len(groups))])) for _ in range(n)]
    return metric(df), np.percentile(stats, [2.5, 97.5])
acc = lambda d: (d.y_true == d.y_pred).mean()
```

## Rules for use
- Never move images between splits or folds by hand. A `group_id` must never be split across train/val/test.
- Holdout images (`holdout_external.csv`) are for external evaluation only.
- Licences: Kaggle *Hair Diseases*: CC BY-NC-SA 4.0; Fitzpatrick17k (Groh et al., 2021): CC BY-NC-SA 3.0; Mendeley (Cahyanto, doi:10.17632/pgd42j3h5c.2): CC BY 4.0.
  Non-commercial research use only; data folders are git-ignored and must not be committed.

## Verification (`_scripts/08_verify_split.py`, result: **ALL PASS**)
| check | result | detail |
|---|---|---|
| A1 unique paths | PASS | {"rows": 11498} |
| A2 split/fold values | PASS | {"trainval|4": 1909, "trainval|3": 1958, "trainval|0": 1972, "test|-1": 1715, "trainval|1": 2038, "trainval|2": 1906} |
| A3 each group in one split/fold | PASS | {"groups": 473, "bad": []} |
| A4 counts equal split_stats.json | PASS | {"manifest": {"trainval": 9783, "test": 1715}} |
| A5 single class per group | PASS | {} |
| B1 strict duplicates across test/trainval = 0 | PASS | {"strict_pairs_checked": 93624, "cross_split": 0} |
| B2 strict duplicates across folds = 0 | PASS | {"cross_fold": 0} |
| B3 identical md5 across splits = 0 | PASS | {"cross_split_md5": [], "md5_values_shared_within_manifest": 0} |
| B4 info: non-strict cross-split pairs with pHash d<=4 | info | count = 104 |
| B5 info: verified non-duplicate candidate pairs across splits | info | count = 10177 |
| C1 no label-conflict image in manifest | PASS | {"conflict_images": 304} |
| C2 no holdout image in manifest | PASS | {"holdout": 236, "by_role": {"external_holdout_unlicensed": 163, "external_holdout_uncertain": 73}} |
| C3 merged sources only kaggle/fitzpatrick/mendeley | PASS | {"kaggle": 11389, "fitzpatrick": 50, "mendeley": 59} |
| D1 files exist, md5 ok, 224x224 RGB | PASS | {"checked": 11498, "bad": []} |
| D2 symlink tree == manifest | PASS | {"tree": 11498, "manifest": 11498} |
| E1 holdout files exist | PASS | {"n": 236} |
| E2 info: holdout images byte-identical to a merged image | info | count = 0 |

Info B4: the 104 test↔trainval pairs with pHash distance ≤ 4 are all Male Pattern Baldness. They were checked visually and are different photos
with similar crown framing (SIFT 0–6 inliers, cosine 0.54–0.71), so they are not duplicates. Evidence sheet: `nckh_audit/cross_split_phash_near_pairs.png`.

## Reproduce
Run with `fitzpatrick17k_check/.venv/bin/python` (03b_embed.py needs a TensorFlow Python):
`01_copy_kaggle` → `02_select_preprocess` → `03_hash` → `03b_embed` → `04_candidates` → `05_verify` → `06_groups` → `07_split` → `08_verify_split`.
The long steps (01, 04, 05) resume where they stopped. The other steps write their outputs via tmp + rename and can be rerun; 07 is deterministic (seed 42).
