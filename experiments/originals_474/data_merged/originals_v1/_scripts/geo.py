import math, numpy as np, cv2
def affine_from_row(r, wM, hM, wR, hR):
    """Rebuild the member->reference 2x3 affine (member mirrored first if r['mirror']) from the decomposition in pairs.csv."""
    th = math.radians(float(r["rot_deg"])); sx, sy, sh = float(r["scale_x"]), float(r["scale_y"]), float(r["shear"])
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A2 = Rm @ np.array([[sx, sh * sy], [0, sy]])
    c = np.array([(float(r["shift_x"]) + 0.5) * wR, (float(r["shift_y"]) + 0.5) * hR])
    t = c - A2 @ np.array([wM / 2, hM / 2])
    M = np.c_[A2, t]
    if r["mirror"] == "True":  # x -> wM - x applied before M
        M = M @ np.array([[-1, 0, wM], [0, 1, 0], [0, 0, 1]], dtype=float)
    return M
