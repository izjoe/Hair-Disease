"""Step 3e: group_id = connected components (union-find) of strictly verified duplicate pairs among the merged images.
Groups containing more than one class (same photograph, different labels) are label conflicts: all their members are
listed in data_merged/label_conflicts.csv and excluded from the merged set (same rule as Resplit_Embedding.ipynb).
Outputs: data_merged/_work/groups.csv (every merged image with group_id, group_size, excluded flag),
data_merged/label_conflicts.csv, data_merged/_work/group_stats.json"""
import csv, json, os
from collections import Counter, defaultdict
import numpy as np
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = f"{PROJ}/data_merged/_work"
sel = [r for r in csv.DictReader(open(f"{PROJ}/data_merged/selection.csv")) if r["role"] == "merged"]
S = {r["path"]: r for r in sel}
par = {p: p for p in S}
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
links = [r for r in csv.DictReader(open(f"{WORK}/pairs_verified.csv")) if r["strict"] == "True"]
# Edges confirmed as false SIFT matches by visual review (data_merged/removed_false_edges.csv) are not used as links.
RM = f"{PROJ}/data_merged/removed_false_edges.csv"
rm = {frozenset((r["a"], r["b"])) for r in csv.DictReader(open(RM))} if os.path.exists(RM) else set()
n_before = len(links); links = [r for r in links if frozenset((r["a"], r["b"])) not in rm]
assert n_before - len(links) == len(rm), "some removed_false_edges.csv rows are not strict links"
print(f"removed false edges: {len(rm)}")
for r in links: par[find(r["a"])] = find(r["b"])
comp = defaultdict(list)
for p in S: comp[find(p)].append(p)
order = sorted(comp.values(), key=lambda m: (S[sorted(m)[0]]["class"], sorted(m)[0]))
gid = {}
for k, m in enumerate(order):
    for p in m: gid[p] = f"g{k:05d}"
members = defaultdict(list)
for p, g in gid.items(): members[g].append(p)
conf = {g for g, m in members.items() if len({S[p]["class"] for p in m}) > 1}
cross = defaultdict(list)
for r in links:
    if S[r["a"]]["class"] != S[r["b"]]["class"]: cross[gid[r["a"]]].append(r)
rows = []
for p in S:
    g = gid[p]; rows.append(dict(path=p, filename=S[p]["filename"], **{"class": S[p]["class"]}, source=S[p]["source"],
                                 md5=S[p]["md5"], v3_split=S[p]["v3_split"], group_id=g, group_size=len(members[g]),
                                 excluded_label_conflict=g in conf))
def wcsv(path, rows_, cols):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows_)
    os.replace(path + ".tmp", path)
cols = ["path", "filename", "class", "source", "md5", "v3_split", "group_id", "group_size", "excluded_label_conflict"]
wcsv(f"{WORK}/groups.csv", rows, cols)
crows = []
for g in sorted(conf):
    cls = Counter(S[p]["class"] for p in members[g])
    ex = "; ".join(f"{r['a'].split('/')[-1]}({S[r['a']]['class']})~{r['b'].split('/')[-1]}({S[r['b']]['class']}) n={r['n']} ncc={r['ncc']}" for r in cross[g][:3])
    for p in sorted(members[g]):
        crows.append(dict(group_id=g, group_size=len(members[g]), group_classes=" | ".join(f"{c} {n}" for c, n in cls.most_common()),
                          path=p, **{"class": S[p]["class"]}, source=S[p]["source"], cross_class_links=ex))
wcsv(f"{PROJ}/data_merged/label_conflicts.csv", crows, ["group_id", "group_size", "group_classes", "path", "class", "source", "cross_class_links"])
kept = [r for r in rows if not r["excluded_label_conflict"]]
gs = Counter(r["group_id"] for r in kept); sizes = np.array(list(gs.values()))
per_cls = {c: len({r["group_id"] for r in kept if r["class"] == c}) for c in sorted({r["class"] for r in kept})}
ext_k = [r for r in kept if r["source"] != "kaggle" and any(S[q]["source"] == "kaggle" for q in members[r["group_id"]])]
st = dict(n_links_strict=len(links), n_removed_false_edges=len(rm),n_images=len(rows), n_excluded_label_conflict=len(rows) - len(kept),
          n_conflict_groups=len(conf), conflict_group_sizes=sorted(len(members[g]) for g in conf), n_kept=len(kept),
          n_groups=len(gs), singletons=int((sizes == 1).sum()), size_min=int(sizes.min()), size_median=float(np.median(sizes)),
          size_mean=round(float(sizes.mean()), 2), size_max=int(sizes.max()),
          size_hist={str(k): int(v) for k, v in sorted(Counter(np.minimum(sizes, 50)).items())},
          groups_per_class=per_cls, images_per_class_source={f"{c}|{s}": n for (c, s), n in sorted(Counter((r["class"], r["source"]) for r in kept).items())},
          external_in_kaggle_group=[r["path"] for r in ext_k],
          link_how=dict(Counter(r["how"] for r in links)))
json.dump(st, open(f"{WORK}/group_stats.json", "w"), indent=1)
print(json.dumps({k: v for k, v in st.items() if k not in ("size_hist",)}, indent=1))
