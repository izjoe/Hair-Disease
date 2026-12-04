"""Step 3d: strict verification of every candidate pair: duplicate = identical md5 OR (SIFT+RANSAC inliers >= 8 AND
warped NCC >= 0.6), using verify2 from experiments/external_evaluation/scripts/external_test/sift_verify.py.
Pairs already verified in fitzpatrick17k_check/duplicate_audit/recheck_sift/verify_progress.csv (same function, same
files) are reused. Resume-safe: results are appended per chunk (flush + fsync) to _work/verify_progress.csv; pairs
already there are skipped and a truncated last line is dropped. Output: _work/pairs_verified.csv."""
import csv, hashlib, os, sys, time
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
from multiprocessing import Pool
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = f"{PROJ}/data_merged/_work"; PROG = f"{WORK}/verify_progress.csv"
SIFT_DIR = f"{PROJ}/experiments/external_evaluation/scripts/external_test"
OLD = os.path.join(SOURCES, "fitzpatrick17k_check/duplicate_audit/recheck_sift/verify_progress.csv")
V3 = "data_processed/dataset_224_v3/"
CHUNK = 400

def work(chunk):
    if SIFT_DIR not in sys.path: sys.path.insert(0, SIFT_DIR)
    from sift_verify import verify2
    out = []
    for a, b in chunk:
        try: n, ncc, fl = verify2(f"{PROJ}/{a}", f"{PROJ}/{b}")
        except Exception: n, ncc, fl = -1, -1.0, False
        out.append((a, b, int(n), round(float(ncc), 4), bool(fl), "sift"))
    return out

def read_prog():
    if not os.path.exists(PROG): return {}
    raw = open(PROG, "rb").read()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        with open(PROG + ".tmp", "wb") as fh: fh.write(raw); fh.flush(); os.fsync(fh.fileno())
        os.replace(PROG + ".tmp", PROG)
    return {(r[0], r[1]): r for r in csv.reader(raw.decode().splitlines()[1:]) if len(r) == 6}

if __name__ == "__main__":
    cand = [(r["a"], r["b"]) for r in csv.DictReader(open(f"{WORK}/candidates.csv"))]
    md5 = {r["path"]: r["md5"] for r in csv.DictReader(open(f"{PROJ}/data_merged/selection.csv"))}
    done = read_prog(); new = not os.path.exists(PROG)
    fh = open(PROG, "a", newline=""); w = csv.writer(fh)
    if new: w.writerow(["a", "b", "n", "ncc", "flip", "how"])
    old = {}
    for r in csv.DictReader(open(OLD)):
        old[(V3 + r["test"], V3 + r["other"])] = old[(V3 + r["other"], V3 + r["test"])] = r
    pre = []
    for a, b in cand:
        if (a, b) in done: continue
        if md5[a] == md5[b]: pre.append((a, b, 999, 1.0, False, "md5"))
        elif (a, b) in old: r = old[(a, b)]; pre.append((a, b, int(r["n"]), float(r["ncc"]), r["flip"] == "True", "reused_recheck_sift"))
    w.writerows(pre); fh.flush(); os.fsync(fh.fileno())
    for p in pre: done[(p[0], p[1])] = p
    todo = sorted(p for p in cand if p not in done)
    print(f"candidates {len(cand)} | reused/md5 now {len(pre)} | already done {len(cand) - len(todo) - len(pre)} | to verify {len(todo)}", flush=True)
    chunks = [todo[s:s + CHUNK] for s in range(0, len(todo), CHUNK)]; t0 = time.time(); k = 0
    with Pool(8) as p:
        for ci, res in enumerate(p.imap_unordered(work, chunks), 1):
            w.writerows(res); fh.flush(); os.fsync(fh.fileno()); k += len(res); el = time.time() - t0
            if ci % 10 == 0 or ci == len(chunks):
                done_all = len(cand) - len(todo) + k
                print(f"{done_all}/{len(cand)} ({100*done_all/len(cand):.0f}%) | {k/el:.0f} pairs/s | ETA {(len(todo)-k)/(k/el)/60:.1f} min", flush=True)
    fh.close()
    res = read_prog()
    assert all(p in res for p in cand), "missing pairs"
    with open(f"{WORK}/pairs_verified.csv.tmp", "w", newline="") as o:
        ww = csv.writer(o); ww.writerow(["a", "b", "n", "ncc", "flip", "how", "strict"])
        for a, b in cand:
            r = res[(a, b)]; strict = r[5] == "md5" or (int(r[2]) >= 8 and float(r[3]) >= 0.6)
            ww.writerow(list(r) + [strict])
    os.replace(f"{WORK}/pairs_verified.csv.tmp", f"{WORK}/pairs_verified.csv"); print("DONE")
