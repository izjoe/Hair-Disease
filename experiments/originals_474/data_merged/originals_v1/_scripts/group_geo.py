"""Per Kaggle group: estimate the ORIGINAL photo frame F in reference coordinates by cross-member consistency, then measure for
every aligned member: geometric fill (share of its pixels outside F), coverage (share of F it shows), rotation relative to the
group median orientation, stretch relative to the group median aspect, plus pixel-based fill (auglib v1) for reference.
Inputs: augmentation_analysis/pairs.csv (affine member->ref per pair), raw Kaggle files (read-only).
Groups/clusters with < 4 aligned images use the pixel-based fill only (method=pixel).
Resume-safe: one JSON line per finished unit in ../_work/geo.jsonl."""
import csv, json, math, os, sys, time
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import geo
AA = os.path.join(SOURCES, "nckh_audit/augmentation_analysis"); sys.path.insert(0, AA + "/_scripts"); import auglib as L
P = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); RAW = P + "/data_kaggle/raw/"
WORK = os.path.join(HERE, "..", "_work"); os.makedirs(WORK, exist_ok=True); OUT = f"{WORK}/geo.jsonl"
WK = 240  # working width of the reference

def unit_rows():
    """Units = groups, with g00066 split into its two clusters. Rows = (mem, row-with-affine-to-unit-ref) for aligned members."""
    R = list(csv.DictReader(open(f"{AA}/pairs.csv"))); byg = defaultdict(list)
    for r in R: byg[r["group"]].append(r)
    units = {}
    for g, rows in byg.items():
        units[g] = dict(group=g, cls=rows[0]["cls"], ref=rows[0]["ref"],
                        aligned=[r for r in rows if r["final"] == "A_transform"],
                        unaligned=[r["mem"] for r in rows if r["final"] != "A_transform" and not (g == "g00066" and r["final"].startswith("B"))])
        if g == "g00066":
            units["g00066_c2"] = dict(group=g, cls=rows[0]["cls"], ref=None, aligned=[], unaligned=[],
                                      members=[r["mem"] for r in rows if r["final"].startswith("B")])
    return units

def g00066_c2_rows(members):
    """Align the second g00066 cluster to its own reference (lowest pixel fill), with auglib.analyse."""
    imgs = {m: L.load(RAW + m) for m in members}; fills = {m: L.fill_fraction(b) for m, b in imgs.items()}
    ref = min(members, key=lambda m: (fills[m][0], m)); rows = []
    for m in members:
        if m == ref: continue
        o, _ = L.analyse(imgs[ref], imgs[m], fills[ref][2], fills[m][2])
        if o["ncc"] == o["ncc"] and o["ncc"] >= 0.85 and o["inl_aff"] >= 15:
            rows.append(dict(mem=m, ref=ref, **{k: str(v) for k, v in o.items()}))
    return ref, rows

def do_unit(item):
    key, u = item
    if key == "g00066_c2": u["ref"], u["aligned"] = g00066_c2_rows(u["members"])
    ref = u["ref"]; rg = cv2.imread(RAW + ref, cv2.IMREAD_GRAYSCALE); hR, wR = rg.shape; k = WK / wR
    mems = [ref] + [r["mem"] for r in u["aligned"]]
    Ms = {ref: np.array([[1.0, 0, 0], [0, 1, 0]])}
    sizes = {}
    for r in u["aligned"]:
        b = cv2.imread(RAW + r["mem"], cv2.IMREAD_GRAYSCALE); sizes[r["mem"]] = b.shape
        Ms[r["mem"]] = geo.affine_from_row(r, b.shape[1], b.shape[0], wR, hR)
    sizes[ref] = rg.shape
    rot = {ref: 0.0}; asp = {ref: 0.0}
    for r in u["aligned"]:
        rot[r["mem"]] = -float(r["rot_deg"]); asp[r["mem"]] = math.log(abs(float(r["scale_x"]) / float(r["scale_y"])) *
                                                            ((sizes[r["mem"]][1] / sizes[r["mem"]][0]) / (wR / hR)))
    med_rot = float(np.median(list(rot.values()))); med_asp = float(np.median(list(asp.values())))
    res = dict(unit=key, group=u["group"], cls=u["cls"], ref=ref, n_aligned=len(mems), unaligned=u.get("unaligned", []), med_rot=med_rot, members={})
    pix = {m: L.fill_fraction(L.load(RAW + m))[0] for m in mems}
    method = "geometric" if len(mems) >= 4 else "pixel"
    # canvas: reference coords x in [-wR, 2wR], y in [-hR, 2hR] at scale k
    W, H = int(3 * wR * k), int(3 * hR * k); K = np.array([[k, 0, wR * k], [0, k, hR * k], [0, 0, 1.0]])
    polys = {}
    for m in mems:
        h, w = sizes[m]; S = (K @ np.vstack([Ms[m], [0, 0, 1]]))[:2]
        cs = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); polys[m] = cv2.transform(cs[None], S)[0]
    F = None
    if method == "geometric":
        # consensus frame = corner-wise median of all copies' canvas outlines in reference coordinates. Corners are matched by
        # scene position (TL, TR, BR, BL around each outline's centroid), so mirrored copies and both canvas sizes are handled.
        def canon(p):
            c = p.mean(0); ang = np.degrees(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))  # image coords: y down
            slots = {"TL": -135, "TR": -45, "BR": 45, "BL": 135}; out = []
            for name, t in slots.items():
                d = np.abs(((ang - t) + 180) % 360 - 180); out.append(p[int(np.argmin(d))])
            return np.array(out)
        C = np.median(np.stack([canon(polys[m]) for m in mems]), 0)
        F = np.zeros((H, W), np.uint8); cv2.fillPoly(F, [C.astype(np.int32)], 1)
        e1, e2 = C[1] - C[0], C[3] - C[0]
        res["frame_angle"] = float(math.degrees(math.atan2(e1[1], e1[0]))); res["frame_area_ref_units"] = float(F.sum() / (k * k) / (wR * hR))
        res["frame_skew_deg"] = float(abs(90 - math.degrees(math.acos(np.dot(e1, e2) / np.linalg.norm(e1) / np.linalg.norm(e2)))))
        if os.environ.get("GEO_DEBUG"):
            v = np.zeros((H, W, 3), np.uint8); rg_ = cv2.warpAffine(rg, K[:2], (W, H)); v[..., 0] = v[..., 1] = v[..., 2] = rg_
            for m in mems[:8]: cv2.polylines(v, [polys[m].astype(np.int32)], True, (0, 200, 0), 1)
            cv2.polylines(v, [C.astype(np.int32)], True, (0, 0, 255), 2); cv2.imwrite(f"{WORK}/debug_{key}.png", v)
    for m in mems:
        d = dict(rot_rel=float(((rot[m] - med_rot) + 180) % 360 - 180), stretch=float(abs(asp[m] - med_asp)), pix_fill=float(pix[m]),
                 h=sizes[m][0], w=sizes[m][1], mirror_vs_ref=(m != ref and next(r for r in u["aligned"] if r["mem"] == m)["mirror"] == "True"))
        mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [polys[m].astype(np.int32)], 1)
        if F is not None:
            inter = (mk & F).sum(); d["geo_fill"] = float(1 - inter / max(mk.sum(), 1)); d["coverage"] = float(inter / max(F.sum(), 1))
        else:
            d["geo_fill"] = None; d["coverage"] = float(mk.sum() / (k * k) / (wR * hR)) * (1 - pix[m])  # FOV in ref units
        res["members"][m] = d
    res["method"] = method
    return res

if __name__ == "__main__":
    units = unit_rows(); done = set()
    if os.path.exists(OUT):
        raw = open(OUT, "rb").read()
        if raw and not raw.endswith(b"\n"): raw = raw[:raw.rfind(b"\n") + 1]; open(OUT + ".tmp", "wb").write(raw); os.replace(OUT + ".tmp", OUT)
        done = {json.loads(l)["unit"] for l in raw.decode().splitlines() if l.strip()}
    todo = sorted([(k, u) for k, u in units.items() if k not in done], key=lambda x: -len(x[1]["aligned"]))
    print(f"units {len(units)} | done {len(done)} | todo {len(todo)}", flush=True); t0 = time.time()
    with Pool(6) as p, open(OUT, "a") as fh:
        for i, res in enumerate(p.imap_unordered(do_unit, todo), 1):
            fh.write(json.dumps(res) + "\n"); fh.flush(); os.fsync(fh.fileno())
            if i % 20 == 0 or i == len(todo): print(f"{i}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
