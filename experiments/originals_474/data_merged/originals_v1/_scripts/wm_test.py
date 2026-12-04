import os, sys, glob, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import wm
P=wm.P; fs=[]
for n in ["alopecia_areata_0061","folliculitis_0182","folliculitis_0827","folliculitis_0872","head_lice_0344","psoriasis_0543","male_pattern_baldness_0242","alopecia_areata_0257","alopecia_areata_0856","tinea_capitis_0129"]:
    fs+=glob.glob(P+f"*/*/{n}.jpg")
for f in fs:
    s=wm.scores(cv2.imread(f)); print(os.path.basename(f), {k:round(v,3) for k,v in s.items()})
