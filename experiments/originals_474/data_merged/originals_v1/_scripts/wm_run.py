"""Watermark orientation per unit: scores on the group-median image in the reference frame (normal units) or on the reference
plus 4 members individually (g00066_c2, whose affines are not in pairs.csv). Resume-safe: _work/wm.jsonl."""
import csv, json, os, sys
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
from multiprocessing import Pool
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import wm, geo
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_work"); OUT = f"{W}/wm.jsonl"
PAIRS = list(csv.DictReader(open(os.path.join(SOURCES, "nckh_audit/augmentation_analysis/pairs.csv"))))
GEO = {json.loads(l)["unit"]: json.loads(l) for l in open(f"{W}/geo.jsonl")}
def run(unit):
    u = GEO[unit]
    if unit == "g00066_c2":
        res = {}
        for m in [u["ref"]] + [m for m in u["members"] if m != u["ref"]][:4]:
            s = wm.scores(cv2.imread(wm.P + m)); mv = u["members"][m]["mirror_vs_ref"]
            # express in the reference orientation: a member mirrored vs ref sees the mark mirrored the other way
            res[m] = dict(upright=s["mirrored"] if mv else s["upright"], mirrored=s["upright"] if mv else s["mirrored"])
        best = max(res.values(), key=lambda d: max(d.values())); return dict(unit=unit, **best, how="members")
    rows = [r for r in PAIRS if r["group"] == u["group"] and r["final"] == "A_transform"]
    med = wm.group_median(u["ref"], rows, geo.affine_from_row) if rows else cv2.imread(wm.P + u["ref"])
    return dict(unit=unit, **wm.scores(med), how="median")
if __name__ == "__main__":
    done = {json.loads(l)["unit"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [k for k in GEO if k not in done]; print("todo", len(todo), flush=True)
    with Pool(8) as p, open(OUT, "a") as fh:
        for i, r in enumerate(p.imap_unordered(run, todo), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush(); os.fsync(fh.fileno())
            if i % 20 == 0: print(i, flush=True)
    print("DONE", flush=True)
