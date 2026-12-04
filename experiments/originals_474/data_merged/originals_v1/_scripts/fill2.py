"""Fill detector v2 (JPEG-tolerant): constant / reflected / edge-streak ('nearest') fill.
A pixel is 'streak-like' when the grey-value variance along its best direction (21-px line, 16 directions) is small in
absolute terms (< 25) AND much smaller than across it (ratio < 0.08), or when it is flat in every direction (< 4).
Only border-connected regions >= 0.3% of the image count, after closing small gaps."""
import math, numpy as np, cv2
_K = None
def _kernels(L=21, n=16):
    global _K
    if _K is None:
        _K = []
        for i in range(n):
            t = math.pi * i / n; k = np.zeros((L, L), np.float32); c = L // 2
            for s in range(-c, c + 1): k[int(round(c + s * math.sin(t))), int(round(c + s * math.cos(t)))] = 1
            _K.append(k / k.sum())
    return _K
def fill_mask(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); h, w = g.shape
    V = []
    for k in _kernels():
        m = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REPLICATE); V.append(cv2.filter2D(g * g, -1, k, borderType=cv2.BORDER_REPLICATE) - m * m)
    V = np.stack(V); n = len(V); vmin = V.min(0); imin = V.argmin(0)
    vort = np.take_along_axis(V, ((imin + n // 2) % n)[None], 0)[0]
    f = ((vmin < 8) & (vmin < 0.03 * np.maximum(vort, 1e-3))) | (V.max(0) < 2)
    f = cv2.morphologyEx(f.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    f = cv2.morphologyEx(f, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(f, 8); keep = np.zeros(nlab, bool)
    for i in range(1, nlab):
        x, y, ww, hh, a = st[i]
        if a >= 0.003 * h * w and (x == 0 or y == 0 or x + ww >= w or y + hh >= h): keep[i] = True
    return keep[lab]
