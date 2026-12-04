"""Step 6: package merged_v1 into ONE zip for sharing within the team: data_merged/share/HairDiseases_merged_v1.zip
Contents: images/<class>/<filename> (real files, read through the resolved symlink / manifest path; never symlinks),
manifest.csv (path = path inside the zip), README.md (data_merged/README.md + "How to load"), LICENSES.md, summary_counts.csv.
Holdout images, _work/ files, caches and weights are not included. Read-only on existing outputs; the zip is written
to a .tmp file and renamed when complete (a rerun rebuilds it from scratch)."""
import csv, io, os, zipfile
from collections import defaultdict
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
DM = f"{PROJ}/data_merged"; MV = f"{DM}/merged_v1"; OUT = f"{DM}/share/HairDiseases_merged_v1.zip"
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus",
           "Male Pattern Baldness", "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
R = list(csv.DictReader(open(f"{MV}/manifest.csv"))); cols = list(R[0].keys())
assert sorted({r["class"] for r in R}) == sorted(CLASSES)
holdout = {r["path"] for r in csv.DictReader(open(f"{MV}/holdout_external.csv"))}
assert not holdout & {r["path"] for r in R}

# zip names; prefix with the source only if a name clashes inside a class folder
seen = defaultdict(int)
for r in R: seen[(r["class"], r["filename"])] += 1
def zname(r):
    f = r["filename"] if seen[(r["class"], r["filename"])] == 1 else f"{r['source']}_{r['filename']}"
    return f"images/{r['class']}/{f}"
names = [zname(r) for r in R]; assert len(set(names)) == len(names), "name clash after prefixing"

man = io.StringIO(); w = csv.DictWriter(man, fieldnames=cols, lineterminator="\n"); w.writeheader()
for r, n in zip(R, names): w.writerow({**r, "path": n})

# summary_counts.csv: images + groups per class x source x split, per class x source x fold, plus totals
rows = []
def add(level, key, sub):
    rows.append(dict(level=level, **key, images=len(sub), groups=len({r["group_id"] for r in sub})))
for c in CLASSES + ["ALL"]:
    for s in sorted({r["source"] for r in R}) + ["ALL"]:
        base = [r for r in R if (c == "ALL" or r["class"] == c) and (s == "ALL" or r["source"] == s)]
        if not base: continue
        for sp in ("trainval", "test", "ALL"):
            add("split", dict(**{"class": c}, source=s, split=sp, fold=""), [r for r in base if sp == "ALL" or r["split"] == sp])
        for f in "01234":
            add("fold", dict(**{"class": c}, source=s, split="trainval", fold=f), [r for r in base if r["fold"] == f])
sc = io.StringIO(); w = csv.DictWriter(sc, fieldnames=["level", "class", "source", "split", "fold", "images", "groups"], lineterminator="\n")
w.writeheader(); w.writerows(rows)

readme = open(f"{DM}/README.md").read()
readme = readme.replace("# Hair Diseases: merged dataset `merged_v1`", "# Hair Diseases: merged dataset `merged_v1`\n\n"
    "> **Note for this zip:** the README below was written for the project folder. Paths such as `data_merged/...`, `_scripts/`, "
    "`_work/` and `...` refer to the author's machine and are *not* included. In this zip the images are in `images/<class>/`, "
    "and `manifest.csv` holds paths relative to the zip root. Holdout images are not included. Licences: `LICENSES.md`. Counts: `summary_counts.csv`.", 1)
readme += """
## How to load (this zip)

Unzip, then work from the folder that contains `manifest.csv`. Each image is a 224×224 RGB JPEG. Feed raw pixel values **0–255**
and let the model's own preprocessing layer rescale them.

```python
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus",
           "Male Pattern Baldness", "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]  # label = index
```

**Single split:** train = `split=="trainval" & fold!=0`, val = `fold==0`, test = `split=="test"`.
**5-fold CV:** for k in 0..4, val = `fold==k`, train = `split=="trainval" & fold!=k`. The **test set stays untouched** in every fold.

```python
import os, pandas as pd, tensorflow as tf
ROOT = "HairDiseases_merged_v1"                      # folder where the zip was extracted
m = pd.read_csv(os.path.join(ROOT, "manifest.csv"))
m["label"] = m["class"].map({c: i for i, c in enumerate(CLASSES)})

def make_ds(df, shuffle=False, batch=32, seed=42):
    paths = [os.path.join(ROOT, p) for p in df.path]
    ds = tf.data.Dataset.from_tensor_slices((paths, df.label.values))
    if shuffle: ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    def load(p, y):
        img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.cast(tf.image.resize(img, (224, 224)), tf.float32)    # already 224x224; raw RGB 0-255
        return img, tf.one_hot(y, len(CLASSES))
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)

test = m[m.split == "test"]
# single split
train_ds = make_ds(m[(m.split == "trainval") & (m.fold != 0)], shuffle=True)
val_ds   = make_ds(m[m.fold == 0])
test_ds  = make_ds(test)
# 5-fold CV
for k in range(5):
    tr, va = m[(m.split == "trainval") & (m.fold != k)], m[m.fold == k]
    # model = build(); model.fit(make_ds(tr, shuffle=True), validation_data=make_ds(va), ...); evaluate on make_ds(test)
```

> **Warning.** A `group_id` must never be split across train/val/test: it groups the augmented copies (rotations, crops, flips) of
> one photograph. Use only the `split`/`fold` columns as given, and never re-split image by image.
> Report test results with **group-level (cluster) bootstrap confidence intervals**: resample test groups, not images
> (see "How to evaluate" above). The test set has only 46 independent groups.
"""

lic = """# Licences

| source | images in this zip | licence |
|---|---|---|
| Kaggle "Hair Diseases" (sundarannamalai) | {k} | CC BY-NC-SA 4.0 |
| Fitzpatrick17k (Groh et al., 2021) | {f} | CC BY-NC-SA 3.0 |
| Mendeley "32 Curated Categories of Skin Disease Images" (Cahyanto, 2026, doi:10.17632/pgd42j3h5c.2) | {m} | CC BY 4.0 |

Images were resized and padded to 224×224 (see README). The `source` and `original_path` columns in `manifest.csv` identify the origin of every image.

**Non-commercial research use within our 2-person team only. Do not publish or redistribute.**
""".format(k=sum(r["source"] == "kaggle" for r in R), f=sum(r["source"] == "fitzpatrick" for r in R), m=sum(r["source"] == "mendeley" for r in R))

os.makedirs(os.path.dirname(OUT), exist_ok=True); tmp = OUT + ".tmp"
with zipfile.ZipFile(tmp, "w") as z:
    for n, data in (("README.md", readme), ("LICENSES.md", lic), ("manifest.csv", man.getvalue()), ("summary_counts.csv", sc.getvalue())):
        z.writestr(zipfile.ZipInfo(n, date_time=(2026, 12, 2, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
    for r, n in zip(R, names):
        src = os.path.realpath(f"{PROJ}/{r['path']}")      # real file, never a symlink
        assert os.path.isfile(src) and not os.path.islink(src)
        z.write(src, n, compress_type=zipfile.ZIP_STORED)   # JPEGs are already compressed
os.replace(tmp, OUT)
print(OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", len(R), "images")
