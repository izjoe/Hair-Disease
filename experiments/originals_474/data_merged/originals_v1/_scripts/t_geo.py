import os, sys, json
os.environ["GEO_DEBUG"]="1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import group_geo as G
U=G.unit_rows()
for k in ["g00233","g00134"]:
    r=G.do_unit((k,U[k])); ms=sorted(r["members"].items(), key=lambda x:(x[1]["geo_fill"] or 0))
    print(k,r["method"],r["n_aligned"],"frame_angle",r.get("frame_angle"),"area",r.get("frame_area_ref_units"),"skew",r.get("frame_skew_deg"))
    for m,d in ms[:4]+ms[-2:]: print("  ",m.split("/")[-1],{x:(round(v,3) if isinstance(v,float) else v) for x,v in d.items()})
