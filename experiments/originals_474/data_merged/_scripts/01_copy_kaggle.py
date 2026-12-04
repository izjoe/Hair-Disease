"""Step 1: byte-exact backup of the raw Kaggle dataset ({train,val,test}) into
<project>/data_kaggle/raw/, then verify counts and md5 of every file against the source.
Resume-safe: files already copied with the same size are not copied again; md5 rows are appended per file
to raw_md5.progress.csv and the final raw_md5.csv is written via tmp + rename. Sources are only read."""
import csv, hashlib, os, shutil, sys, time
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
from collections import Counter
SRC = os.environ.get("HAIR_KAGGLE_DOWNLOAD", os.path.join(SOURCES, "kaggle_hair_diseases"))
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
DST = f"{PROJ}/data_kaggle/raw"; PROG = f"{PROJ}/data_kaggle/raw_md5.progress.csv"; OUT = f"{PROJ}/data_kaggle/raw_md5.csv"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
files = sorted(os.path.relpath(os.path.join(d, f), SRC) for s in ("train", "val", "test")
               for d, _, fs in os.walk(f"{SRC}/{s}") for f in fs if not f.startswith("."))
done = {}
if os.path.exists(PROG):
    raw = open(PROG).read(); lines = raw.splitlines() if raw.endswith("\n") else raw.splitlines()[:-1]
    for r in csv.reader(lines[1:]):
        if len(r) == 4: done[r[0]] = r
new = not os.path.exists(PROG) or not done
fh = open(PROG, "w" if new else "a", newline=""); w = csv.writer(fh)
if new: w.writerow(["file", "md5_source", "md5_copy", "bytes"])
t0 = time.time()
for i, f in enumerate(files, 1):
    if f in done: continue
    s, d = f"{SRC}/{f}", f"{DST}/{f}"; os.makedirs(os.path.dirname(d), exist_ok=True)
    if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s)):
        shutil.copy2(s, d + ".tmp"); os.replace(d + ".tmp", d)
    w.writerow([f, md5(s), md5(d), os.path.getsize(s)])
    if i % 500 == 0: fh.flush(); os.fsync(fh.fileno()); print(f"{i}/{len(files)} ({100*i/len(files):.0f}%) {time.time()-t0:.0f}s", flush=True)
fh.flush(); os.fsync(fh.fileno()); fh.close()
rows = {r[0]: r for r in csv.reader(open(PROG).read().splitlines()[1:]) if len(r) == 4}
assert set(rows) == set(files), "progress file incomplete"
bad = [f for f, r in rows.items() if r[1] != r[2]]
copied = sorted(os.path.relpath(os.path.join(d, f), DST) for d, _, fs in os.walk(DST) for f in fs if not f.startswith(".") and not f.endswith(".tmp"))
cs = Counter(tuple(f.split("/")[:2]) for f in files); cd = Counter(tuple(f.split("/")[:2]) for f in copied)
print("source files", len(files), "| copied files", len(copied), "| per split/class equal:", cs == cd, "| md5 mismatches:", len(bad))
print("per split:", dict(Counter(f.split("/")[0] for f in copied)))
with open(OUT + ".tmp", "w", newline="") as o:
    ww = csv.writer(o); ww.writerow(["file", "split", "class", "md5", "bytes", "md5_match_source"])
    for f in files: r = rows[f]; ww.writerow([f, f.split("/")[0], f.split("/")[1], r[2], r[3], r[1] == r[2]])
os.replace(OUT + ".tmp", OUT)
sys.exit(1 if bad or cs != cd else 0)
