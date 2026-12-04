import csv, os, sys, numpy as np, cv2, random
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import geo
RAW=os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "data_kaggle/raw/")
R=[r for r in csv.DictReader(open(os.path.join(SOURCES, "nckh_audit/augmentation_analysis/pairs.csv"))) if r["final"]=="A_transform"]
for r in random.Random(3).sample(R,8):
    ref=cv2.imread(RAW+r["ref"],0); mem=cv2.imread(RAW+r["mem"],0); hR,wR=ref.shape; hM,wM=mem.shape
    M=geo.affine_from_row(r,wM,hM,wR,hR); w=cv2.warpAffine(mem,M,(wR,hR)); v=cv2.warpAffine(np.ones_like(mem),M,(wR,hR),flags=cv2.INTER_NEAREST)>0
    v=cv2.erode(v.astype(np.uint8),np.ones((15,15)))>0
    a=cv2.GaussianBlur(w,(5,5),0)[v].astype(float); b=cv2.GaussianBlur(ref,(5,5),0)[v].astype(float)
    print(r["mem"].split("/")[-1], "stored ncc", round(float(r["ncc"]),3), "rebuilt ncc (incl. fill)", round(np.corrcoef(a,b)[0,1],3))
