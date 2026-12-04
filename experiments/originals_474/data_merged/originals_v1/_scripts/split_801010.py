"""New 80/10/10 train/val/test split of the 474 selected originals (seed 42). Keeps the merged_v1 split as split_merged_v1/fold_merged_v1.
Unit = merged_v1 group (= photograph, except g00066 whose 2 photographs stay together).
Per class: val = test = max(1, round(10% of the class photos)); train = rest.
Per (class, source): external sources with >= 3 photos in the class get val = test = max(1, round(10%)) of their own photos,
so external images appear in every split; Kaggle photos fill the rest of the class quota.
Within a stratum, units are shuffled (seed 42) and assigned greedily: val until its quota is met, then test, then train
(a 2-photo unit is only placed where it fits the quota).
Input/Output: ../selection_originals.csv (rewritten via tmp + rename; columns split/fold renamed, split_801010 added),
../split_801010_stats.json. Deterministic: rerunning gives the same result."""
import csv, json, math, os, random
from collections import Counter, defaultdict
OV = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); F = f"{OV}/selection_originals.csv"
CL = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness", "Psoriasis",
      "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
rnd = lambda x: int(math.floor(x + 0.5))
R = list(csv.DictReader(open(F)))
for r in R:  # rename merged_v1 columns (idempotent)
    if "split" in r: r["split_merged_v1"] = r.pop("split")
    if "fold" in r: r["fold_merged_v1"] = r.pop("fold")
units = defaultdict(list)
for r in R: units[r["group_id"]].append(r)
assert len(R) == 474 and len(units) == 473
quota = {}
for c in CL:
    n = sum(1 for r in R if r["class"] == c); v = max(1, rnd(0.1 * n)); t = max(1, rnd(0.1 * n))
    srcs = Counter(r["source"] for r in R if r["class"] == c); q = {}
    for s, ns in srcs.items():
        if s != "kaggle": q[s] = (max(1, rnd(0.1 * ns)), max(1, rnd(0.1 * ns))) if ns >= 3 else (0, 0)
    ext_v = sum(x[0] for x in q.values()); ext_t = sum(x[1] for x in q.values())
    if "kaggle" in srcs: q["kaggle"] = (max(0, v - ext_v), max(0, t - ext_t))
    quota[c] = q
assign = {}
for c in CL:
    for s, (qv, qt) in sorted(quota[c].items()):
        us = sorted({r["group_id"] for r in R if r["class"] == c and r["source"] == s}); random.Random(f"42-{c}-{s}").shuffle(us)
        nv = nt = 0
        for g in us:
            k = len(units[g])
            if nv + k <= qv: assign[g] = "val"; nv += k
            elif nt + k <= qt: assign[g] = "test"; nt += k
            else: assign[g] = "train"
for r in R: r["split_801010"] = assign[r["group_id"]]
cols = list(R[0].keys())
for c in ("split_merged_v1", "fold_merged_v1", "split_801010"): cols.remove(c)
cols += ["split_801010", "split_merged_v1", "fold_merged_v1"]
with open(F + ".tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(R)
os.replace(F + ".tmp", F)
# stats
tab = {}; dev = []
for c in CL + ["Total"]:
    s = [r for r in R if c == "Total" or r["class"] == c]; n = len(s); cnt = Counter(r["split_801010"] for r in s)
    tab[c] = dict(n=n, **{k: cnt[k] for k in ("train", "val", "test")}, **{f"{k}_pct": round(100 * cnt[k] / n, 1) for k in ("train", "val", "test")},
                  by_source={src: dict(Counter(r["split_801010"] for r in s if r["source"] == src)) for src in sorted({r["source"] for r in s})})
    if c != "Total" and any(abs(tab[c][f"{k}_pct"] - p) > 2.0 for k, p in (("train", 80), ("val", 10), ("test", 10))): dev.append(c)
units_split = Counter(len({r["split_801010"] for r in units[g]}) for g in units)
json.dump(dict(seed=42, table=tab, deviating_classes=dev, units_in_one_split=units_split[1] == len(units)), open(f"{OV}/split_801010_stats.json", "w"), indent=1)
print(f"{'class':24s} {'n':>4s} {'train':>11s} {'val':>9s} {'test':>9s}  by source")
for c, t in tab.items():
    print(f"{c:24s} {t['n']:4d} {t['train']:4d} ({t['train_pct']:4.1f}) {t['val']:3d} ({t['val_pct']:4.1f}) {t['test']:3d} ({t['test_pct']:4.1f})  {t['by_source'] if c!='Total' else ''}")
print("deviating (> 2 percentage points from 80/10/10):", dev, "| every photograph unit in one split:", units_split[1] == len(units))
