"""Step 5: independent verification of data_merged/merged_v1 (read-only on the data; writes only verification.json/.md).
Checks
 A. manifest: unique paths, unique md5 per row set, split in {trainval,test}, trainval fold in 0..4, test fold -1,
    every group in exactly one split/fold, counts equal split_stats.json.
 B. leakage: every strict duplicate pair (pairs_verified.csv, strict=True, minus removed_false_edges.csv) between kept images
    must lie in the same split AND the same fold  -> cross-split = 0, cross-fold = 0 required.
    Also reported (information): identical md5 across splits, non-strict candidate pairs across splits with pHash d<=4.
 C. exclusions: no label-conflict image, no holdout image, no removed-false-edge leaks of different classes into one group.
 D. files: every manifest path exists, md5 equals manifest, opens as 224x224 RGB; symlink tree mirrors the manifest exactly.
 E. holdout: holdout_external.csv paths exist; md5 overlap between holdout and merged images (information).
Step is read-only and fast (~1 min), so it is rerun from scratch; outputs are written via tmp + rename."""
import csv, hashlib, json, os
from collections import Counter, defaultdict
from PIL import Image
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
DM = f"{PROJ}/data_merged"; MV = f"{DM}/merged_v1"; W = f"{DM}/_work"
R = list(csv.DictReader(open(f"{MV}/manifest.csv"))); S = json.load(open(f"{MV}/split_stats.json"))
M = {r["path"]: r for r in R}; res = {}; fails = []
def check(name, ok, detail):
    res[name] = dict(ok=bool(ok), detail=detail)
    if not ok: fails.append(name)
    print(("PASS " if ok else "FAIL ") + name + " | " + json.dumps(detail, default=str)[:400], flush=True)

# A
check("A1 unique paths", len(M) == len(R), dict(rows=len(R)))
check("A2 split/fold values", all((r["split"] == "trainval" and r["fold"] in "01234" and len(r["fold"]) == 1) or
                                  (r["split"] == "test" and r["fold"] == "-1") for r in R), {f"{k[0]}|{k[1]}": v for k, v in Counter((r["split"], r["fold"]) for r in R).items()})
gs = defaultdict(set)
for r in R: gs[r["group_id"]].add((r["split"], r["fold"]))
check("A3 each group in one split/fold", all(len(v) == 1 for v in gs.values()), dict(groups=len(gs), bad=[g for g, v in gs.items() if len(v) > 1]))
check("A4 counts equal split_stats.json", Counter(r["split"] for r in R) == Counter(S["images_per_split"]) and len(R) == S["n_images"],
      dict(manifest=Counter(r["split"] for r in R)))
check("A5 single class per group", all(len({M[p]["class"] for p in ps}) == 1 for ps in
      [[r["path"] for r in R if r["group_id"] == g] for g in gs]), {})

# B
rm = {frozenset((r["a"], r["b"])) for r in csv.DictReader(open(f"{DM}/removed_false_edges.csv"))}
P = list(csv.DictReader(open(f"{W}/pairs_verified.csv")))
strict = [p for p in P if p["strict"] == "True" and frozenset((p["a"], p["b"])) not in rm and p["a"] in M and p["b"] in M]
xs = [p for p in strict if M[p["a"]]["split"] != M[p["b"]]["split"]]
xf = [p for p in strict if M[p["a"]]["split"] == "trainval" and M[p["b"]]["split"] == "trainval" and M[p["a"]]["fold"] != M[p["b"]]["fold"]]
check("B1 strict duplicates across test/trainval = 0", not xs, dict(strict_pairs_checked=len(strict), cross_split=len(xs), examples=xs[:3]))
check("B2 strict duplicates across folds = 0", not xf, dict(cross_fold=len(xf), examples=xf[:3]))
md5s = defaultdict(set)
for r in R: md5s[r["md5"]].add(r["split"])
check("B3 identical md5 across splits = 0", not [m for m, s in md5s.items() if len(s) > 1], dict(cross_split_md5=[m for m, s in md5s.items() if len(s) > 1][:5],
           md5_values_shared_within_manifest=sum(v > 1 for v in Counter(r["md5"] for r in R).values())))
cand = list(csv.DictReader(open(f"{W}/candidates.csv")))
near = [c for c in cand if c["a"] in M and c["b"] in M and M[c["a"]]["split"] != M[c["b"]]["split"] and int(c["phash_d"]) <= 4]
res["B4 info: non-strict cross-split pairs with pHash d<=4"] = dict(count=len(near), examples=[(c["a"], c["b"], c["phash_d"], c["cos"]) for c in near[:5]])
print("INFO B4 cross-split pHash d<=4 (not strict duplicates):", len(near))
nonstrict_x = [p for p in P if p["strict"] != "True" and p["a"] in M and p["b"] in M and M[p["a"]]["split"] != M[p["b"]]["split"]]
res["B5 info: verified non-duplicate candidate pairs across splits"] = dict(count=len(nonstrict_x),
    max_inliers=max((int(p["n"]) for p in nonstrict_x), default=0))

# C
conf = {r["path"] for r in csv.DictReader(open(f"{DM}/label_conflicts.csv"))}
hold = list(csv.DictReader(open(f"{MV}/holdout_external.csv")))
check("C1 no label-conflict image in manifest", not (conf & set(M)), dict(conflict_images=len(conf)))
check("C2 no holdout image in manifest", not ({h["path"] for h in hold} & set(M)), dict(holdout=len(hold), by_role=Counter(h["role"] for h in hold)))
check("C3 merged sources only kaggle/fitzpatrick/mendeley", set(r["source"] for r in R) <= {"kaggle", "fitzpatrick", "mendeley"}, Counter(r["source"] for r in R))

# D
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
bad = []
for r in R:
    p = f"{PROJ}/{r['path']}"
    try:
        if md5(p) != r["md5"]: raise ValueError("md5")
        with Image.open(p) as im:
            im.load()
            if im.size != (224, 224) or im.mode != "RGB": raise ValueError(f"{im.size} {im.mode}")
    except Exception as e: bad.append((r["path"], str(e)))
check("D1 files exist, md5 ok, 224x224 RGB", not bad, dict(checked=len(R), bad=bad[:10]))
tree = {}
for d, _, fs in os.walk(f"{MV}/tree"):
    for f in fs: tree[os.path.relpath(os.path.join(d, f), f"{MV}/tree")] = os.path.realpath(os.path.join(d, f))
exp = {(f"test/{r['class']}/{r['filename']}" if r["split"] == "test" else f"trainval/fold_{r['fold']}/{r['class']}/{r['filename']}"):
       os.path.realpath(f"{PROJ}/{r['path']}") for r in R}
check("D2 symlink tree == manifest", tree == exp, dict(tree=len(tree), manifest=len(exp)))

# E
check("E1 holdout files exist", all(os.path.exists(f"{PROJ}/{h['path']}") for h in hold), dict(n=len(hold)))
ov = [h["path"] for h in hold if h["md5"] in md5s]
res["E2 info: holdout images byte-identical to a merged image"] = dict(count=len(ov), examples=ov[:5])
print("INFO E2 holdout md5 overlap with merged:", len(ov))

out = dict(passed=not fails, failed=fails, checks=res)
json.dump(out, open(f"{MV}/verification.json.tmp", "w"), indent=1, default=str); os.replace(f"{MV}/verification.json.tmp", f"{MV}/verification.json")
print("ALL PASS" if not fails else f"FAILED: {fails}")
