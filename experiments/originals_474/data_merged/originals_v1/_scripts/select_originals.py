"""Choose ONE least-augmented original per photograph (Kaggle: 366 = 365 groups, g00066 -> 2 clusters) + one per external group (108).
Rules (applied in order, each keeps the candidates within a tolerance of the best value):
  (v2 order, user change 2026-12-03: rotation first, then fill)
  R2 not rotated:     |rotation vs the group's median orientation|: if any copy is within 5 deg keep all copies within 5 deg
                      (so the fill rule chooses among them); otherwise keep |rotation| <= min + 2 deg   [skipped for units with < 4 aligned copies]
  R1 least fill:      geometric fill (share of the copy outside the group's consensus frame) <= min + 0.01
                      [units with < 4 aligned copies: pixel fill (auglib) <= min + 0.01]
  R3 watermark:       if the (c)Dermnet.com mark is detected for the unit (score >= 0.24, margin >= 0.10), keep copies where it reads
                      left-to-right (not mirrored). If none of the remaining copies does, keep all (noted).
  R4 field of view:   coverage of the consensus frame >= max - 0.02 [pixel units: FOV in reference units], then |stretch| <= min + 0.03
  R5 tie-break:       more pixels, then file name.
decided_by = the rule after which one candidate remained.
Flags: no_clean_original = no copy has fill <= 3% AND |rotation| <= 5 deg (measurement tolerance of the consensus frame;
  strict variant 1% / 2 deg reported in column strict_clean_exists); few_copies = < 4 aligned copies (R2 not applicable);
single_copy = group with one Kaggle image; unaligned copies (15 'A_via_member') are not candidates.
Outputs: ../selection_originals.csv, ../review/*.png. Read-only on all data."""
import csv, json, math, os, sys
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
from collections import Counter, defaultdict
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.dirname(HERE); W = f"{OV}/_work"; REV = f"{OV}/review"
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); RAW = f"{PROJ}/data_kaggle/raw/"; ER = os.path.join(SOURCES, "external_raw")
sys.path.insert(0, os.path.join(SOURCES, "nckh_audit/augmentation_analysis/_scripts")); import auglib as L
CL = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness", "Psoriasis",
      "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
MAN = list(csv.DictReader(open(f"{PROJ}/data_merged/merged_v1/manifest.csv")))
gmeta = {r["group_id"]: r for r in MAN}
rawpath = {(r["class"], r["file"].split("/")[-1]): r["file"] for r in csv.DictReader(open(f"{PROJ}/data_kaggle/raw_md5.csv"))}
GEO = {json.loads(l)["unit"]: json.loads(l) for l in open(f"{W}/geo.jsonl")}
WM = {json.loads(l)["unit"]: json.loads(l) for l in open(f"{W}/wm.jsonl")}
TOL = dict(fill=0.01, rot=2.0, rot_window=5.0, cov=0.02, stretch=0.03, wm_score=0.24, wm_margin=0.10, clean_fill=0.03, clean_rot=5.0, strict_fill=0.01, strict_rot=2.0)

def choose(unit):
    u = GEO[unit]; M = u["members"]; geo_ok = u["method"] == "geometric"
    w = WM.get(unit, {}); up, mi = w.get("upright", 0), w.get("mirrored", 0)
    wm_state = ("upright" if up >= TOL["wm_score"] and up - mi >= TOL["wm_margin"] else
                "mirrored" if mi >= TOL["wm_score"] and mi - up >= TOL["wm_margin"] else "none")
    fill = {m: (d["geo_fill"] if geo_ok else d["pix_fill"]) for m, d in M.items()}
    abs_mirror = {m: (None if wm_state == "none" else ((wm_state == "mirrored") != bool(d["mirror_vs_ref"]))) for m, d in M.items()}
    C = list(M); decided = None; notes = []
    def step(name, keep):
        nonlocal C, decided
        k = [m for m in C if keep(m)]
        if k: C = k
        if len(C) == 1 and decided is None: decided = name
    if geo_ok:
        r0 = min(abs(M[m]["rot_rel"]) for m in C); lim = TOL["rot_window"] if r0 <= TOL["rot_window"] else r0 + TOL["rot"]
        step("R2_rotation", lambda m: abs(M[m]["rot_rel"]) <= lim)
    f0 = min(fill[m] for m in C); step("R1_fill", lambda m: fill[m] <= f0 + TOL["fill"])
    if wm_state != "none":
        if any(abs_mirror[m] is False for m in C): step("R3_watermark", lambda m: abs_mirror[m] is False)
        else: notes.append("all remaining copies show the mark mirrored")
    c0 = max(M[m]["coverage"] for m in C); step("R4_fov", lambda m: M[m]["coverage"] >= c0 - TOL["cov"])
    s0 = min(M[m]["stretch"] for m in C); step("R4_stretch", lambda m: M[m]["stretch"] <= s0 + TOL["stretch"])
    C = sorted(C, key=lambda m: (-M[m]["h"] * M[m]["w"], os.path.basename(m)))
    pick = C[0]; decided = decided or "R5_tiebreak"
    clean = [m for m in M if fill[m] <= TOL["clean_fill"] and (not geo_ok or abs(M[m]["rot_rel"]) <= TOL["clean_rot"])]
    strict = any(fill[m] <= TOL["strict_fill"] and (not geo_ok or abs(M[m]["rot_rel"]) <= TOL["strict_rot"]) for m in M)
    flags = []
    if geo_ok and not clean: flags.append("no_clean_original")
    if not geo_ok: flags.append("few_copies")
    if u.get("unaligned"): notes.append(f"{len(u['unaligned'])} unaligned copy not considered")
    d = M[pick]
    return dict(unit=unit, group_id=u["group"], cls=u["cls"], pick=pick, decided_by=decided, fill=fill[pick], pix_fill=d["pix_fill"],
                rot=(d["rot_rel"] if geo_ok else None), coverage=d["coverage"], stretch=d["stretch"],
                mirrored=("unknown" if abs_mirror[pick] is None else ("yes" if abs_mirror[pick] else "no")), wm=wm_state,
                n_copies=len(M) + len(u.get("unaligned", [])), method=u["method"], strict=strict, flags=flags, notes=notes, w=d["w"], h=d["h"],
                ranked=sorted(M, key=lambda m: (abs(M[m]["rot_rel"]) > TOL["rot_window"] if geo_ok else 0, fill[m], -M[m]["coverage"])))

rows = []
for unit in GEO:
    c = choose(unit); g = gmeta[c["group_id"]]
    rows.append(dict(group_id=c["group_id"], unit=unit, **{"class": c["cls"]}, source="kaggle", chosen_file=os.path.basename(c["pick"]),
                     source_path=f"data_kaggle/raw/{c['pick']}", decided_by=c["decided_by"], fill_pct=round(100 * c["fill"], 2),
                     pixel_fill_pct=round(100 * c["pix_fill"], 2), rotation_deg=("" if c["rot"] is None else round(c["rot"], 1)),
                     coverage=round(c["coverage"], 3), mirrored=c["mirrored"], watermark=c["wm"], n_copies=c["n_copies"], method=c["method"], strict_clean_exists=c["strict"] if c["method"] == "geometric" else "",
                     flag=";".join(c["flags"]), notes="; ".join(c["notes"]), split=g["split"], fold=g["fold"], width=c["w"], height=c["h"],
                     _ranked=c["ranked"]))
# single-copy Kaggle groups
kag_groups = Counter(r["group_id"] for r in MAN if r["source"] == "kaggle")
for gid, n in kag_groups.items():
    if n != 1: continue
    r = next(x for x in MAN if x["group_id"] == gid and x["source"] == "kaggle"); rel = rawpath[(r["class"], r["filename"])]
    b = L.load(RAW + rel); f = L.fill_fraction(b)[0]
    rows.append(dict(group_id=gid, unit=gid, **{"class": r["class"]}, source="kaggle", chosen_file=r["filename"], source_path=f"data_kaggle/raw/{rel}",
                     decided_by="single_copy", fill_pct=round(100 * f, 2), pixel_fill_pct=round(100 * f, 2), rotation_deg="", coverage="",
                     mirrored="unknown", watermark="", n_copies=1, method="single", strict_clean_exists="", flag="single_copy" + (";single_copy_filled" if f > 0.02 else ""),
                     notes="", split=r["split"], fold=r["fold"], width=b.shape[1], height=b.shape[0], _ranked=[rel]))
# external: one per group, original file (byte-identical _filtered copy of the source), higher resolution for the Mendeley pair
EXT = {r["md5"][:10]: r for r in csv.DictReader(open(f"{ER}/_filtered/external_test_manifest.csv")) if r["in_test_set"] == "yes"}
ext = defaultdict(list)
for r in MAN:
    if r["source"] != "kaggle": ext[r["group_id"]].append(r)
for gid, ms in ext.items():
    cand = [(EXT[m["filename"].split("__")[1][:10]], m) for m in ms]
    e, m = max(cand, key=lambda x: (int(x[0]["width"]) * int(x[0]["height"]), x[0]["file"]))
    rows.append(dict(group_id=gid, unit=gid, **{"class": m["class"]}, source=m["source"], chosen_file=os.path.basename(e["file"]),
                     source_path=f"external_raw/{e['file']}", decided_by=("higher_resolution" if len(ms) > 1 else "single_copy"),
                     fill_pct="", pixel_fill_pct="", rotation_deg="", coverage="", mirrored="", watermark="", n_copies=len(ms), method="external", strict_clean_exists="",
                     flag="", notes=f"original source: {e['source_path']}", split=m["split"], fold=m["fold"], width=int(e["width"]), height=int(e["height"]),
                     _ranked=[]))
rows.sort(key=lambda r: (CL.index(r["class"]), r["source"], r["group_id"], r["unit"]))
cols = [c for c in rows[0] if not c.startswith("_")]
with open(f"{OV}/selection_originals.csv.tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
os.replace(f"{OV}/selection_originals.csv.tmp", f"{OV}/selection_originals.csv")

# ---- review sheets
os.makedirs(REV, exist_ok=True)
try: F = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13); Fb = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
except Exception: F = Fb = ImageFont.load_default()
def thumb(path, lines, colour=(0, 0, 0), S=220):
    im = Image.open(path).convert("RGB"); im.thumbnail((S, S)); t = Image.new("RGB", (S, S + 18 * len(lines) + 4), "white")
    t.paste(im, ((S - im.width) // 2, (S - im.height) // 2)); d = ImageDraw.Draw(t)
    for i, ln in enumerate(lines): d.text((3, S + 2 + 18 * i), ln, fill=colour, font=F)
    return t
def sheet(tiles, title, out, ncol=8):
    tw, th = max(t.size[0] for t in tiles), max(t.size[1] for t in tiles); nrow = math.ceil(len(tiles) / ncol)
    img = Image.new("RGB", (ncol * (tw + 8) + 8, nrow * (th + 8) + 46), "white"); ImageDraw.Draw(img).text((8, 10), title, fill="black", font=Fb)
    for i, t in enumerate(tiles): img.paste(t, (8 + (i % ncol) * (tw + 8), 46 + (i // ncol) * (th + 8)))
    img.save(out, dpi=(150, 150))
absp = lambda r: (PROJ + "/" + r["source_path"]) if r["source"] == "kaggle" else os.path.join(SOURCES, r["source_path"])
sheets = []
for c in CL:
    tl = []
    for r in [x for x in rows if x["class"] == c]:
        rot = f"{r['rotation_deg']:+.1f}°" if r["rotation_deg"] != "" else "rot n/a"
        col = (200, 0, 0) if "no_clean" in r["flag"] else (180, 100, 0) if r["flag"] else (0, 0, 0)
        lines = [r["chosen_file"][:30], f"{r['unit']} {r['source']} {r['width']}x{r['height']}",
                 (f"fill {r['fill_pct']}%  {rot}  mir {r['mirrored']}" if r["source"] == "kaggle" else "external original"),
                 (r["flag"] or r["decided_by"])[:32]]
        tl.append(thumb(absp(r), lines, col))
    fn = f"{REV}/selected_{c.replace(' ', '_')}.png"; sheet(tl, f"{c}: {len(tl)} selected originals (red = no_clean_original, orange = other flag)", fn); sheets.append(fn)
fl = [r for r in rows if "no_clean_original" in r["flag"] or "few_copies" in r["flag"] or "single_copy_filled" in r["flag"]]
tiles = []
for r in fl:
    others = [m for m in r["_ranked"] if os.path.basename(m) != r["chosen_file"]][:5]
    tiles.append(thumb(absp(r), [f"PICK {r['unit']}", r["chosen_file"][:30], f"fill {r['fill_pct']}% rot {r['rotation_deg']}", r["flag"][:32]], (200, 0, 0)))
    for m in others: tiles.append(thumb(RAW + m, ["other copy", os.path.basename(m)[:30], "", ""]))
    tiles += [Image.new("RGB", tiles[-1].size, "white")] * (6 - 1 - len(others))
if tiles: sheet(tiles, f"Flagged units ({len(fl)}): pick (red) + up to 5 other copies", f"{REV}/flagged_groups.png", ncol=6)
print("rows", len(rows), Counter((r["source"]) for r in rows))
print("per class x source:", sorted(Counter((r["class"], r["source"]) for r in rows).items()))
print("decided_by:", Counter(r["decided_by"] for r in rows if r["source"] == "kaggle"))
print("flags:", Counter(f for r in rows for f in r["flag"].split(";") if f), "| strict 1%/2deg clean copy exists:", Counter(r["strict_clean_exists"] for r in rows if r["method"] == "geometric"))
print("watermark:", Counter(r["watermark"] for r in rows if r["source"] == "kaggle" and r["method"] != "single"), "| mirrored:", Counter(r["mirrored"] for r in rows if r["source"] == "kaggle"))
print("sheets:", sheets)
