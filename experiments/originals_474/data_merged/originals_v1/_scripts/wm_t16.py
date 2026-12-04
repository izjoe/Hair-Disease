import json, os, sys, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import wm
G={json.loads(l)["unit"]:json.loads(l) for l in open("_work/geo.jsonl")}
for unit in sys.argv[1:]:
    u=G[unit]; ms=sorted(u["members"].items(), key=lambda x: abs(x[1]["rot_rel"]))[:6]
    for m,d in ms:
        s=wm.scores(cv2.imread(wm.P+m)); print(unit, os.path.basename(m), "mir_vs_ref", d["mirror_vs_ref"], {k:round(v,3) for k,v in s.items()})
