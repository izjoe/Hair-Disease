"""Step 3a: crop x mirror pHash (81 crops x 2) of every merged image, padding removed - the algorithm of
fitzpatrick17k_check/duplicate_audit/scripts/hash_all.py (copied below). Kaggle hashes are reused from
hashes_all.npz (same algorithm, same v3 files) after re-computing a random sample to confirm they are identical.
Output: data_merged/_work/hashes.npz (order = selection.csv rows with role=merged)."""
import csv, itertools, os, random
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
import numpy as np
from PIL import Image
from scipy.fftpack import dct
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = f"{PROJ}/data_merged/_work"; os.makedirs(WORK, exist_ok=True)
OLD = os.path.join(SOURCES, "fitzpatrick17k_check/duplicate_audit/hashes_all.npz")
G = (0, .1, .2); CROPS = list(itertools.product(G, G, G, G))
def strip_pad(a):
    g = a.mean(2); rows = np.where(g.max(1) > 12)[0]; cols = np.where(g.max(0) > 12)[0]
    if len(rows) < 8 or len(cols) < 8: return a
    return a[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
def grey32(im): return np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float64)
def bits(stack):
    d = dct(dct(stack, axis=1), axis=2)[:, :8, :8].reshape(len(stack), 64)
    b = d > np.median(d, axis=1, keepdims=True)
    return np.packbits(b, axis=1).view('>u8').ravel().astype(np.uint64)
def hash_one(path):
    im = Image.fromarray(strip_pad(np.asarray(Image.open(path).convert('RGB')))); W, Hh = im.size; st = []
    for (t, b, l, r) in CROPS:
        g = grey32(im.crop((int(l*W), int(t*Hh), W-int(r*W), Hh-int(b*Hh)))); st += [g, g[:, ::-1]]
    return bits(np.stack(st)).reshape(len(CROPS), 2)
sel = [r for r in csv.DictReader(open(f"{PROJ}/data_merged/selection.csv")) if r["role"] == "merged"]
z = np.load(OLD); old = {f: i for i, f in enumerate(z["files"])}; OH = z["H"]
key = lambda p: p.split("dataset_224_v3/", 1)[1]
kag = [r for r in sel if r["source"] == "kaggle"]
for r in random.Random(42).sample(kag, 30):
    assert np.array_equal(hash_one(f"{PROJ}/{r['path']}"), OH[old[key(r['path'])]]), r["path"]
print("reuse check: 30/30 recomputed Kaggle hashes identical")
H = np.zeros((len(sel), len(CROPS), 2), np.uint64)
for i, r in enumerate(sel):
    H[i] = OH[old[key(r["path"])]] if r["source"] == "kaggle" else hash_one(f"{PROJ}/{r['path']}")
np.savez(f"{WORK}/hashes.npz.tmp.npz", paths=np.array([r["path"] for r in sel]), H=H)
os.replace(f"{WORK}/hashes.npz.tmp.npz", f"{WORK}/hashes.npz"); print("hashes", H.shape)
