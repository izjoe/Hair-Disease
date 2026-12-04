"""Prepare 224x224 copies of the 474 originals (split_801010) and of the external holdout, with the SAME method that produced
dataset_224_v3 (preprocessing/08_resize_export.py, MODE="pad"; also data_merged/_scripts/02_select_preprocess.py):
  ImageOps.exif_transpose -> RGB -> thumbnail((224,224), LANCZOS) (shrink only, aspect kept) -> paste centred on black 224x224 -> JPEG q95.
(Checked: reproduces v3 files from the raw Kaggle images with mean abs pixel difference ~0.6, i.e. JPEG noise; stretch gives ~40.)
Outputs (new files only; sources are read-only; existing outputs are skipped, so reruns are cheap):
  data_merged/originals_v1/processed_224/{train,val,test}/<class>/<file>
  data_merged/originals_v1/processed_224/holdout_external/{certain,uncertain}/<class>/<file>
  data_merged/originals_v1/processed_224/manifest.csv
Usage: python prepare_data.py"""
import csv, hashlib, os
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
from collections import Counter
from PIL import Image, ImageOps
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
OV = f"{PROJ}/data_merged/originals_v1"; OUT = f"{OV}/processed_224"
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness",
           "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
SIZE = 224

def pad224(src, dst):
    if os.path.exists(dst): return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((SIZE, SIZE), Image.LANCZOS)
        canvas = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
        canvas.paste(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
        canvas.save(dst + ".tmp.jpg", quality=95)
    os.replace(dst + ".tmp.jpg", dst)

rows = []
for r in csv.DictReader(open(f"{OV}/selection_originals.csv")):
    src = os.path.join(SOURCES, r["source_path"]) if r["source"] != "kaggle" else f"{PROJ}/{r['source_path']}"
    rel = f"{r['split_801010']}/{r['class']}/{r['chosen_file']}"
    pad224(src, f"{OUT}/{rel}")
    rows.append(dict(path=f"data_merged/originals_v1/processed_224/{rel}", set=r["split_801010"], **{"class": r["class"]}, source=r["source"],
                     group_id=r["group_id"], certainty="", flag=r["flag"], original_path=src.replace(PROJ + "/", "")))
for r in csv.DictReader(open(f"{PROJ}/data_merged/merged_v1/holdout_external.csv")):
    rel = f"holdout_external/{r['certainty']}/{r['class']}/{r['filename']}"
    pad224(f"{PROJ}/{r['path']}", f"{OUT}/{rel}")
    rows.append(dict(path=f"data_merged/originals_v1/processed_224/{rel}", set=f"holdout_{r['certainty']}", **{"class": r["class"]},
                     source=r["source"], group_id="", certainty=r["certainty"], flag="", original_path=r["path"]))
for x in rows: x["md5"] = hashlib.md5(open(f"{PROJ}/{x['path']}", "rb").read()).hexdigest()
with open(f"{OUT}/manifest.csv.tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
os.replace(f"{OUT}/manifest.csv.tmp", f"{OUT}/manifest.csv")
# verify
bad = [x["path"] for x in rows if Image.open(f"{PROJ}/{x['path']}").size != (SIZE, SIZE)]
on_disk = Counter()
for s in ("train", "val", "test"):
    for c in os.listdir(f"{OUT}/{s}"):
        if not c.startswith("."): on_disk[s] += len([f for f in os.listdir(f"{OUT}/{s}/{c}") if f.endswith(".jpg") and ".tmp" not in f])
print("set counts (manifest):", dict(Counter(x["set"] for x in rows)), "| on disk:", dict(on_disk), "| not 224x224:", len(bad))
for s in ("train", "val", "test"):
    assert sorted(os.listdir(f"{OUT}/{s}")) == CLASSES or set(os.listdir(f"{OUT}/{s}")) - {".DS_Store"} == set(CLASSES), s
    print(s, {c[:12]: len(os.listdir(f"{OUT}/{s}/{c}")) for c in CLASSES})
