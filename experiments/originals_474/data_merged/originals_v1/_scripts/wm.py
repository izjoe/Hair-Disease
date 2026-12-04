"""DermNet watermark orientation by template matching. Template: '(c)Dermnet.com' cropped from an upright copy
(val/Alopecia Areata/alopecia_areata_0061.jpg, x 135-470, y 250-300). Matching on high-pass grey (image - Gaussian blur),
scales 0.5-1.6, rotations -12..12 deg. Returns best score for 4 variants: upright, mirrored (h-flip), upside-down (180), v-flip."""
import os, numpy as np, cv2
P = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")), "data_kaggle/raw/")
_T = None
def hp(g): g = g.astype(np.float32); return g - cv2.GaussianBlur(g, (0, 0), 3)
def templates():
    """T1: upright mark on skin (alopecia_areata_0061); T2: mark over hair from folliculitis_0182, which reads mirrored there,
    flipped back to upright."""
    global _T
    if _T is None:
        g1 = cv2.cvtColor(cv2.imread(P + "val/Alopecia Areata/alopecia_areata_0061.jpg"), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.imread(P + "train/Folliculitis/folliculitis_0182.jpg"), cv2.COLOR_BGR2GRAY)
        _T = [hp(g1[250:300, 135:470]), hp(g2[235:295, 105:465])[:, ::-1]]
    return _T
def scores(bgr, variants=("upright", "mirrored")):
    """Best normalised correlation per variant over anisotropic scales (x 0.55-1.6, y 0.55-1.6) and rotations -10..10 deg."""
    g = hp(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)); out = {}
    for name in variants:
      best = -1
      for T0 in templates():
        var = {"upright": T0, "mirrored": T0[:, ::-1], "upside_down": T0[::-1, ::-1], "vflip": T0[::-1, :]}
        T = np.ascontiguousarray(var[name])
        for fx in (0.55, 0.7, 0.85, 1.0, 1.2, 1.4, 1.6):
            for fy in (0.55, 0.7, 0.85, 1.0, 1.2, 1.4, 1.6):
                Ts = cv2.resize(T, None, fx=fx, fy=fy)
                for ang in (-10, -5, 0, 5, 10):
                    Tr = Ts if ang == 0 else cv2.warpAffine(Ts, cv2.getRotationMatrix2D((Ts.shape[1] / 2, Ts.shape[0] / 2), ang, 1), (Ts.shape[1], Ts.shape[0]))
                    if Tr.shape[0] >= g.shape[0] or Tr.shape[1] >= g.shape[1]: continue
                    best = max(best, float(cv2.matchTemplate(g, Tr, cv2.TM_CCOEFF_NORMED).max()))
        out[name] = best
    return out

def group_median(ref_path, rows, affine_fn, n=15):
    """Median of the reference and up to n aligned members warped into the reference frame (full resolution)."""
    ref = cv2.imread(P + ref_path); hR, wR = ref.shape[:2]; st = [ref.astype(np.float32)]; cv = [np.ones((hR, wR), bool)]
    for r in sorted(rows, key=lambda r: abs(float(r["rot_deg"])))[:n]:
        b = cv2.imread(P + r["mem"]); M = affine_fn(r, b.shape[1], b.shape[0], wR, hR)
        st.append(cv2.warpAffine(b, M, (wR, hR)).astype(np.float32))
        cv.append(cv2.warpAffine(np.ones(b.shape[:2], np.uint8), M, (wR, hR), flags=cv2.INTER_NEAREST) > 0)
    S = np.stack(st); C = np.stack(cv)[..., None]
    med = np.nanmedian(np.where(C, S, np.nan), 0)
    return np.nan_to_num(med, nan=0).clip(0, 255).astype(np.uint8)
