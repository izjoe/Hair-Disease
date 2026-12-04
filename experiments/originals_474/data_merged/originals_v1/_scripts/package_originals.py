"""STEP 4: package the 474 selected originals into data_merged/share/HairDiseases_originals_v1.zip
Layout: {train,val,test}/<class>/<filename> (split_801010), byte-identical source files (no resizing / re-encoding, never symlinks),
manifest.csv, README.md, LICENSES.md, summary_counts.csv. Source md5 is checked against the reference md5 (Kaggle: raw_md5.csv,
external: external_test_manifest.csv) before writing. Written to a .tmp file and renamed when complete."""
import csv, hashlib, io, os, zipfile
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
from collections import Counter
OV = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PROJ = os.path.abspath(f"{OV}/../..")
OUT = f"{PROJ}/data_merged/share/HairDiseases_originals_v1.zip"
CL = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness", "Psoriasis",
      "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
SPL = ["train", "val", "test"]
S = list(csv.DictReader(open(f"{OV}/selection_originals.csv"))); assert len(S) == 474
ref_k = {r["file"]: r["md5"] for r in csv.DictReader(open(f"{PROJ}/data_kaggle/raw_md5.csv"))}
ref_e = {os.path.basename(r["file"]): r["md5"] for r in csv.DictReader(open(os.path.join(SOURCES, "external_raw/_filtered/external_test_manifest.csv")))}
DT = (2026, 12, 3, 0, 0, 0)
rows = []
for r in S:
    src = os.path.join(SOURCES, r["source_path"]) if r["source"] != "kaggle" else f"{PROJ}/{r['source_path']}"
    src = os.path.realpath(src); assert os.path.isfile(src)
    md5 = hashlib.md5(open(src, "rb").read()).hexdigest()
    ref = ref_k[r["source_path"].split("data_kaggle/raw/", 1)[1]] if r["source"] == "kaggle" else ref_e[r["chosen_file"]]
    assert md5 == ref, (src, md5, ref)
    flag = "no_clean_original" if "no_clean_original" in r["flag"] else "single_copy_filled" if "single_copy_filled" in r["flag"] else "none"
    mirror = {"yes": "mirrored", "no": "upright"}.get(r["mirrored"], "unknown") if r["source"] == "kaggle" else "upright"
    rows.append(dict(path=f"{r['split_801010']}/{r['class']}/{r['chosen_file']}", **{"class": r["class"]}, source=r["source"], group_id=r["group_id"],
                     split_801010=r["split_801010"], split_merged_v1=r["split_merged_v1"], fold_merged_v1=r["fold_merged_v1"],
                     width=r["width"], height=r["height"], md5=md5, flag=flag, rotation_deg=r["rotation_deg"],
                     fill_pct=r["fill_pct"], mirror_state=mirror, _src=src))
assert len({x["path"] for x in rows}) == 474
cols = [c for c in rows[0] if not c.startswith("_")]
man = io.StringIO(); w = csv.DictWriter(man, fieldnames=cols, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(rows)
# summary_counts: class x source x split (+ totals)
sc_rows = []
for c in CL + ["ALL"]:
    for s in sorted({x["source"] for x in rows}) + ["ALL"]:
        b = [x for x in rows if (c == "ALL" or x["class"] == c) and (s == "ALL" or x["source"] == s)]
        if not b: continue
        cnt = Counter(x["split_801010"] for x in b)
        sc_rows.append(dict(**{"class": c}, source=s, train=cnt["train"], val=cnt["val"], test=cnt["test"], total=len(b),
                            train_pct=round(100 * cnt["train"] / len(b), 1), val_pct=round(100 * cnt["val"] / len(b), 1), test_pct=round(100 * cnt["test"] / len(b), 1)))
sc = io.StringIO(); w = csv.DictWriter(sc, fieldnames=list(sc_rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(sc_rows)
tab = [x for x in sc_rows if x["source"] == "ALL"]
dev = [x["class"] for x in tab if x["class"] != "ALL" and any(abs(x[f"{k}_pct"] - p) > 2 for k, p in (("train", 80), ("val", 10), ("test", 10)))]
T = "\n".join(f"| {x['class'] if x['class'] != 'ALL' else '**Total**'} | {x['train']} ({x['train_pct']}%) | {x['val']} ({x['val_pct']}%) | {x['test']} ({x['test_pct']}%) | {x['total']} |" for x in tab)
nk, nf, nm = (sum(x["source"] == s for x in rows) for s in ("kaggle", "fitzpatrick", "mendeley"))
fl = Counter(x["flag"] for x in rows); ms = Counter(x["mirror_state"] for x in rows)
readme = f"""# Hair Diseases: originals `originals_v1`

One **least-augmented image per distinct photograph**: **474 images** = {nk} Kaggle (365 groups; group g00066 holds 2 different photos)
+ {nf} Fitzpatrick17k + {nm} Mendeley. The Kaggle "Hair Diseases" download contains ~12,000 images but only ~366 distinct photographs;
the rest are augmented copies (rotation, zoom, shift, shear, flip, brightness, filled edges). This zip keeps one copy per photograph.

> **In most groups the untouched original was not saved in the Kaggle download; the chosen image is the least-augmented copy
> available. Mirror state is unknown for most images.** See the columns `flag`, `rotation_deg`, `fill_pct`, `mirror_state` in `manifest.csv`.

## Layout

```
train/<class>/<filename>     val/<class>/<filename>     test/<class>/<filename>
manifest.csv   summary_counts.csv   README.md   LICENSES.md
```
Files are **byte-identical** to the source files (no resizing, no re-encoding; md5 in `manifest.csv`). Images have **different sizes**
(Kaggle 720×472 or 512×512; external images vary).

## Class order (label = index)
```python
CLASSES = {CL}
```

## Split `split_801010` (default for this zip)

80/10/10 train/val/test, seed 42, stratified by class and (for external images) by source, so Fitzpatrick and Mendeley images
appear in every split. Unit = photograph group: the 2 photos of g00066 stay in the same split. Every class has ≥ 1 val and ≥ 1 test image.

| class | train | val | test | total |
|---|---|---|---|---|
{T}

Classes deviating by more than 2 percentage points from 80/10/10: **{", ".join(dev)}** (Contact Dermatitis has 6 photos → 4/1/1;
Telogen Effluvium 34 → 28/3/3). The other classes differ only by rounding to whole photos.

**split_801010 is the default split for this zip. To compare with models trained on HairDiseases_merged_v1.zip, use split_merged_v1
instead, so both experiments are tested on the same photographs.** (`split_merged_v1` = trainval/test, `fold_merged_v1` = 0–4 for
trainval; train = trainval with fold ≠ k, val = fold k.)

## Relation to HairDiseases_merged_v1.zip

Same photographs, same `group_id`, same merged_v1 split and fold (columns `split_merged_v1`, `fold_merged_v1`). merged_v1 contains
all 11,498 images (augmented copies included) resized to 224×224; this zip has one original-resolution image per photograph.

## How the image was chosen (Kaggle groups)

Every copy was aligned to a reference copy (SIFT + RANSAC affine); the original frame of the photo was estimated as the median
outline of all copies. Rules, in order:
1. **Not rotated:** rotation vs the group's median orientation. If any copy is within 5°, keep all copies within 5°; otherwise keep
   copies within 2° of the least rotated.
2. **Least fill:** share of the image outside the original frame (stretched / filled edges), within 1 percentage point of the minimum.
3. **Watermark:** where the ©Dermnet.com mark could be detected, prefer the copy where it reads normally (not mirrored).
4. **Largest field of view, least stretching.**
5. Tie-break: higher resolution, then file name.

Groups with one Kaggle copy: that copy. Groups with < 4 aligned copies: fill only (rotation cannot be measured). External images:
the original source file; for the one duplicate Mendeley pair the higher-resolution file.

`manifest.csv` columns: `path` (inside the zip), `class`, `source`, `group_id`, `split_801010`, `split_merged_v1`, `fold_merged_v1`,
`width`, `height`, `md5`, plus
- `flag`: `no_clean_original` (no copy of this photo has ≤ 3% fill and ≤ 5° rotation; {fl['no_clean_original']} images),
  `single_copy_filled` (only one copy and it has filled edges; {fl['single_copy_filled']}), `none` ({fl['none']}).
- `rotation_deg`: rotation vs the group's median orientation (empty when it cannot be measured).
- `fill_pct`: % of the image outside the estimated original frame (Kaggle only).
- `mirror_state`: `upright` / `mirrored` / `unknown` ({dict(ms)}; external images are the unmodified source files → upright).

## Usage

- Train on `train` with **on-the-fly augmentation**, select models on `val`, evaluate once on `test`.
- Resize to 224×224 (or your model's input size) when loading.
- Never move images of one `group_id` into different splits.
- The test set is small ({tab[-1]['test']} images): report test accuracy with bootstrap confidence intervals.

```python
import os, pandas as pd, tensorflow as tf
ROOT = "HairDiseases_originals_v1"
m = pd.read_csv(os.path.join(ROOT, "manifest.csv")); m["label"] = m["class"].map({{c: i for i, c in enumerate(CLASSES)}})
def load(p, y):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    return tf.image.resize(img, (224, 224)), tf.one_hot(y, len(CLASSES))
def make_ds(df, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices(([os.path.join(ROOT, p) for p in df.path], df.label.values))
    if shuffle: ds = ds.shuffle(len(df), seed=42)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
train_ds, val_ds, test_ds = (make_ds(m[m.split_801010 == s], s == "train") for s in ("train", "val", "test"))
```
"""
lic = f"""# Licences

| source | images in this zip | licence |
|---|---|---|
| Kaggle "Hair Diseases" (sundarannamalai) | {nk} | CC BY-NC-SA 4.0 |
| Fitzpatrick17k (Groh et al., 2021) | {nf} | CC BY-NC-SA 3.0 |
| Mendeley "32 Curated Categories of Skin Disease Images" (Cahyanto, 2026, doi:10.17632/pgd42j3h5c.2) | {nm} | CC BY 4.0 |

Images are the unmodified source files. The `source` column in `manifest.csv` identifies the origin of every image.

**Non-commercial research use within our 2-person team only. Do not publish or redistribute.**
"""
os.makedirs(os.path.dirname(OUT), exist_ok=True); tmp = OUT + ".tmp"
with zipfile.ZipFile(tmp, "w") as z:
    for n, data in (("README.md", readme), ("LICENSES.md", lic), ("manifest.csv", man.getvalue()), ("summary_counts.csv", sc.getvalue())):
        z.writestr(zipfile.ZipInfo(n, date_time=DT), data, compress_type=zipfile.ZIP_DEFLATED)
    for x in rows:
        assert not os.path.islink(x["_src"]); z.write(x["_src"], x["path"], compress_type=zipfile.ZIP_STORED)
os.replace(tmp, OUT)
print(OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", len(rows), "images | deviating:", dev, "| flags", dict(fl), "| mirror", dict(ms))
