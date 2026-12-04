import os, sys, cv2, numpy as np
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "sources"))  # raw source downloads (not in the repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fill2
sys.path.insert(0, os.path.join(SOURCES, "nckh_audit/augmentation_analysis/_scripts")); import auglib as L
R=os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "data_kaggle/raw/")
fs=["train/Psoriasis/psoriasis_0543.jpg","train/Psoriasis/psoriasis_0399.jpg","train/Folliculitis/folliculitis_0182.jpg","test/Folliculitis/folliculitis_0827.jpg",
    "train/Alopecia Areata/alopecia_areata_0061.jpg","train/Telogen Effluvium/telogen_effluvium_0886.jpg","train/Head Lice/head_lice_0344.jpg","train/Male Pattern Baldness/male_pattern_baldness_0242.jpg"]
fs=[f for f in fs if os.path.exists(R+f)]; tiles=[]
for f in fs:
    b=cv2.imread(R+f); m=fill2.fill_mask(b); o=L.fill_fraction(b)[0]
    v=b.copy(); v[m]=(0.4*v[m]+0.6*np.array([255,0,255])).astype(np.uint8)
    v=cv2.resize(v,(360,int(360*v.shape[0]/v.shape[1]))); v=np.pad(v,((0,max(0,360-v.shape[0])),(0,0),(0,0)),constant_values=255)
    cv2.putText(v,f"{f.split('/')[-1]} v1 {o:.3f} v2 {m.mean():.3f}",(4,350),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),1); tiles.append(v); print(f,round(o,3),round(m.mean(),3))
rows=[np.hstack(tiles[i:i+4]+[np.full_like(tiles[0],255)]*(4-len(tiles[i:i+4]))) for i in range(0,len(tiles),4)]
cv2.imwrite("../review/_proto_fill.png",np.vstack(rows))
