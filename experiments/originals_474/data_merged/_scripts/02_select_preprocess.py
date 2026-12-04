"""Step 2: select images for the merged dataset and preprocess the selected external images.
Kaggle part   : all 11,693 images of data_processed/dataset_224_v3 (old split ignored; files are used in place).
External part : external_test_manifest.csv rows with in_test_set=yes AND certainty=certain AND source Fitzpatrick17k/Mendeley.
Holdouts      : external_holdout_unlicensed = certain DermNet + Roy & Protity; external_holdout_uncertain = all uncertain.
Preprocessing = the pipeline that produced dataset_224 (v1) and therefore v3 (Resplit_Embedding.ipynb only copied v1 files):
  preprocessing/08_resize_export.py, MODE="pad", SIZE=224:
  ImageOps.exif_transpose -> RGB -> thumbnail((224,224), LANCZOS) (shrink only) -> paste centred on black 224x224
  -> JPEG quality 95.
Outputs (tmp + rename; existing processed files are skipped): data_merged/external_224/<class>/<src>__<md5[:10]>.jpg,
data_merged/selection.csv"""
import csv, hashlib, os
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
from collections import Counter
from PIL import Image, ImageOps
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
ER = os.path.join(SOURCES, "external_raw")
V3 = "data_processed/dataset_224_v3"
OUT = f"{PROJ}/data_merged"; EXT = f"{OUT}/external_224"
SIZE, PAD = 224, (0, 0, 0)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()

def preprocess(src, dst):  # copied from 08_resize_export.py (MODE == "pad")
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((SIZE, SIZE), Image.LANCZOS)
        canvas = Image.new("RGB", (SIZE, SIZE), PAD)
        canvas.paste(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
        canvas.save(dst + ".tmp.jpg", quality=95)
    os.replace(dst + ".tmp.jpg", dst)

rows = []
for s in ("train", "val", "test"):
    for c in sorted(os.listdir(f"{PROJ}/{V3}/{s}")):
        if c.startswith("."): continue
        for f in sorted(os.listdir(f"{PROJ}/{V3}/{s}/{c}")):
            if f.lower().endswith(".jpg"):
                p = f"{V3}/{s}/{c}/{f}"
                rows.append(dict(path=p, filename=f, **{"class": c}, source="kaggle", role="merged", certainty="",
                                 v3_split=s, original_path="", md5=md5(f"{PROJ}/{p}")))
SRC = lambda s: "fitzpatrick" if s.startswith("Fitzpatrick") else "mendeley" if s.startswith("Mendeley") else \
      "dermnet" if s.startswith("DermNet") else "royprotity" if s.startswith("GitHub Roy") else s
man = [r for r in csv.DictReader(open(f"{ER}/_filtered/external_test_manifest.csv")) if r["in_test_set"] == "yes"]
for r in man:
    src = SRC(r["source"])
    if r["certainty"] == "certain" and src in ("fitzpatrick", "mendeley"):
        os.makedirs(f"{EXT}/{r['mapped_class']}", exist_ok=True)
        name = f"{src}__{r['md5'][:10]}.jpg"; rel = f"data_merged/external_224/{r['mapped_class']}/{name}"
        if not os.path.exists(f"{PROJ}/{rel}"): preprocess(f"{ER}/{r['file']}", f"{PROJ}/{rel}")
        role, path = "merged", rel
    else:
        role = "external_holdout_unlicensed" if r["certainty"] == "certain" else "external_holdout_uncertain"
        path = f"data_external/external_test/{r['file'].split('external_test/', 1)[1]}"
        assert os.path.exists(f"{PROJ}/{path}"), path
    rows.append(dict(path=path, filename=os.path.basename(path), **{"class": r["mapped_class"]}, source=src, role=role,
                     certainty=r["certainty"], v3_split="", original_path=r["source_path"], md5=md5(f"{PROJ}/{path}")))
cols = ["path", "filename", "class", "source", "role", "certainty", "v3_split", "original_path", "md5"]
with open(f"{OUT}/selection.csv.tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
os.replace(f"{OUT}/selection.csv.tmp", f"{OUT}/selection.csv")
print("roles:", dict(Counter(r["role"] for r in rows)))
print("merged by source:", dict(Counter(r["source"] for r in rows if r["role"] == "merged")))
for role in ("merged", "external_holdout_unlicensed", "external_holdout_uncertain"):
    print(role, dict(sorted(Counter((r["class"], r["source"]) for r in rows if r["role"] == role and r["source"] != "kaggle").items())))
sz = Counter(Image.open(f"{PROJ}/{r['path']}").size for r in rows if r["role"] == "merged" and r["source"] != "kaggle")
print("processed external sizes:", dict(sz))
