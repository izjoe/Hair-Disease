import json, os, sys, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import wm
def synth(font="/System/Library/Fonts/Supplemental/Arial.ttf", size=40):
    f=ImageFont.truetype(font,size); im=Image.new("L",(420,70),0); ImageDraw.Draw(im).text((8,8),"©Dermnet.com",fill=255,font=f)
    a=np.array(im); ys,xs=np.where(a>0); a=a[max(0,ys.min()-6):ys.max()+6, max(0,xs.min()-6):xs.max()+6]
    return wm.hp(a.astype(np.float32))
T=[synth(), synth("/System/Library/Fonts/Supplemental/Arial Bold.ttf")]
def sc(img):
    g=wm.hp(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)); out={}
    for name in ("upright","mirrored"):
        best=-1
        for T0 in T:
            Tv=np.ascontiguousarray(T0 if name=="upright" else T0[:, ::-1])
            for fx in (0.5,0.65,0.8,1.0,1.2,1.45,1.75):
                for fy in (0.5,0.65,0.8,1.0,1.2,1.45,1.75):
                    Ts=cv2.resize(Tv,None,fx=fx,fy=fy)
                    for a in (-8,0,8):
                        Tr=Ts if a==0 else cv2.warpAffine(Ts,cv2.getRotationMatrix2D((Ts.shape[1]/2,Ts.shape[0]/2),a,1),(Ts.shape[1],Ts.shape[0]))
                        if Tr.shape[0]<g.shape[0] and Tr.shape[1]<g.shape[1]: best=max(best,float(cv2.matchTemplate(g,Tr,cv2.TM_CCOEFF_NORMED).max()))
        out[name]=round(best,3)
    return out
G={json.loads(l)["unit"]:json.loads(l) for l in open("_work/geo.jsonl")}
for unit in sys.argv[1:]:
    u=G[unit]; ms=sorted(u["members"].items(), key=lambda x: abs(x[1]["rot_rel"]))[:4]
    for m,d in ms: print(unit, os.path.basename(m), "mir_vs_ref", d["mirror_vs_ref"], sc(cv2.imread(wm.P+m)))
