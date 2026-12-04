import csv, os, sys, cv2
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import wm, geo
R=list(csv.DictReader(open(os.path.join(SOURCES, "nckh_audit/augmentation_analysis/pairs.csv"))))
for g in sys.argv[1:]:
    rows=[r for r in R if r["group"]==g and r["final"]=="A_transform"]; ref=rows[0]["ref"]
    med=wm.group_median(ref,rows,geo.affine_from_row); cv2.imwrite(f"_work/_wm_med_{g}.png",med)
    print(g, ref.split("/")[-1], {k:round(v,3) for k,v in wm.scores(med).items()}, "ref alone:", {k:round(v,3) for k,v in wm.scores(cv2.imread(wm.P+ref)).items()})
