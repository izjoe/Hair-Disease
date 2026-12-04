"""Step 4: group-level split of the merged set into test (~15% per class) and trainval with 5 CV folds (seed 42).
Input : data_merged/_work/groups.csv (images with group_id; label-conflict images are excluded),
        data_merged/selection.csv (holdout rows).
Unit  : a group (all copies of one photograph). A group is never split across test/trainval or across folds.
Test  : for each stratum (class, source), choose whole groups so the test share is as close as possible to 15% of the
        stratum's images: best of 5,000 seeded random group orders (prefix closest to the target; ties -> fewer groups).
Folds : for each class, groups sorted by size (desc, seeded random tie-break) and each put in the fold that currently has
        the fewest images of that class (Kaggle groups first, then external groups). Uneven folds are unavoidable when a
        class has only a few large groups (Contact Dermatitis).
Outputs (tmp + rename; the step takes seconds, so a rerun redoes it fully and gives identical output):
  data_merged/merged_v1/manifest.csv        one row per kept image: split = trainval|test, fold = 0..4 (test: -1)
  data_merged/merged_v1/holdout_external.csv  DermNet / Roy & Protity / uncertain external images (never trained on)
  data_merged/merged_v1/tree/{test,trainval/fold_k}/<class>/<file>   relative symlinks to the real files
  data_merged/merged_v1/split_stats.json"""
import csv, json, os, random, shutil
from collections import Counter, defaultdict
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
DM = f"{PROJ}/data_merged"; OUT = f"{DM}/merged_v1"; SEED, TEST_FRAC, K, TRIES = 42, 0.15, 5, 5000
os.makedirs(OUT, exist_ok=True)
G = [r for r in csv.DictReader(open(f"{DM}/_work/groups.csv")) if r["excluded_label_conflict"] == "False"]
sel = {r["path"]: r for r in csv.DictReader(open(f"{DM}/selection.csv"))}
mem = defaultdict(list)
for r in G: mem[r["group_id"]].append(r)
for g, m in mem.items():
    assert len({r["class"] for r in m}) == 1 and len({r["source"] for r in m}) == 1, g  # single class + source
strata = defaultdict(list)
for g, m in mem.items(): strata[(m[0]["class"], m[0]["source"])].append(g)

# ---- test selection per (class, source)
test = set()
for st in sorted(strata):
    gs = sorted(strata[st]); n = sum(len(mem[g]) for g in gs); target = TEST_FRAC * n
    rng = random.Random(f"{SEED}-{st[0]}-{st[1]}"); best = None
    for _ in range(TRIES):
        rng.shuffle(gs); s = 0
        for k, g in enumerate(gs, 1):
            s += len(mem[g]); key = (abs(s - target), k)
            if best is None or key < best[0]: best = (key, list(gs[:k]))
            if s > target: break
    test |= set(best[1])

# ---- folds per class (balanced by image count)
fold = {}
for c in sorted({k[0] for k in strata}):
    load = [0] * K; rng = random.Random(f"{SEED}-folds-{c}")
    for src in sorted({k[1] for k in strata if k[0] == c}, key=lambda s: s != "kaggle"):
        gs = sorted(g for g in strata[(c, src)] if g not in test); rng.shuffle(gs)
        for g in sorted(gs, key=lambda g: -len(mem[g])):  # stable sort keeps the seeded order for equal sizes
            f = min(range(K), key=lambda i: (load[i], i)); fold[g] = f; load[f] += len(mem[g])

cols = ["path", "filename", "class", "source", "split", "fold", "group_id", "group_size", "md5", "v3_split", "original_path"]
rows = []
for r in sorted(G, key=lambda r: (r["class"], r["path"])):
    g = r["group_id"]
    rows.append(dict(path=r["path"], filename=r["filename"], **{"class": r["class"]}, source=r["source"],
                     split="test" if g in test else "trainval", fold=-1 if g in test else fold[g], group_id=g,
                     group_size=r["group_size"], md5=r["md5"], v3_split=r["v3_split"], original_path=sel[r["path"]]["original_path"]))
def wcsv(path, rws, cl):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cl, extrasaction="ignore"); w.writeheader(); w.writerows(rws)
    os.replace(path + ".tmp", path)
wcsv(f"{OUT}/manifest.csv", rows, cols)
hold = [r for r in sel.values() if r["role"] != "merged"]
wcsv(f"{OUT}/holdout_external.csv", hold, ["path", "filename", "class", "source", "role", "certainty", "original_path", "md5"])

# ---- symlink tree (built in a tmp dir, then swapped in)
tmp = f"{OUT}/tree.tmp"; shutil.rmtree(tmp, ignore_errors=True)
for r in rows:
    d = f"{tmp}/test/{r['class']}" if r["split"] == "test" else f"{tmp}/trainval/fold_{r['fold']}/{r['class']}"
    os.makedirs(d, exist_ok=True); dst = f"{d}/{r['filename']}"
    assert not os.path.lexists(dst), f"name clash {dst}"
    os.symlink(os.path.relpath(f"{PROJ}/{r['path']}", d), dst)
if os.path.exists(f"{OUT}/tree"): shutil.rmtree(f"{OUT}/tree")  # only symlinks, created by this script
os.replace(tmp, f"{OUT}/tree")

# ---- stats
cs = lambda f: {f"{c}": n for c, n in sorted(Counter(f(r) for r in rows).items())}
stats = dict(seed=SEED, test_frac_target=TEST_FRAC, n_images=len(rows), n_groups=len(mem), n_holdout=len(hold),
             images_per_split=cs(lambda r: r["split"]), groups_per_split=dict(Counter("test" if g in test else "trainval" for g in mem)),
             images_per_fold=cs(lambda r: r["fold"]), groups_per_fold=dict(sorted(Counter(fold.values()).items())),
             class_split={c: {s: sum(1 for r in rows if r["class"] == c and r["split"] == s) for s in ("trainval", "test")} for c in sorted({r["class"] for r in rows})},
             class_fold={c: [sum(1 for r in rows if r["class"] == c and r["fold"] == f) for f in range(K)] for c in sorted({r["class"] for r in rows})},
             class_groups={c: dict(test_images=sum(1 for r in rows if r["class"] == c and r["split"] == "test"),
                                   test_groups=len({r["group_id"] for r in rows if r["class"] == c and r["split"] == "test"}),
                                   trainval_groups=len({r["group_id"] for r in rows if r["class"] == c and r["split"] == "trainval"}),
                                   groups_per_fold=[len({r["group_id"] for r in rows if r["class"] == c and r["fold"] == f}) for f in range(K)])
                           for c in sorted({r["class"] for r in rows})},
             note_evaluation="Images within a group are near-copies of one photograph, so test images are not independent. "
                             "Report test accuracy with group-level (cluster) bootstrap 95% CIs: resample test groups with replacement.",
             source_split={s: {t: sum(1 for r in rows if r["source"] == s and r["split"] == t) for t in ("trainval", "test")} for s in sorted({r["source"] for r in rows})})
json.dump(stats, open(f"{OUT}/split_stats.json.tmp", "w"), indent=1); os.replace(f"{OUT}/split_stats.json.tmp", f"{OUT}/split_stats.json")
print(json.dumps(stats, indent=1))
