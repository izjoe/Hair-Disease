"""Step 3c: candidate duplicate pairs over ALL merged images (all classes, all old splits).
pHash distance d(i,j) = min( min over 81 crops x mirror of i vs full content of j , the same with i and j swapped )
  (= duplicate_audit/scripts/distances.py, extended from test-vs-train/val to all-vs-all).
Candidates for image i: its K_H=15 nearest images by d with d <= 12, plus its K_E=10 nearest by MobileNetV2 cosine
(max of image/mirror combinations, as in Resplit_Embedding.ipynb) with cos >= 0.90 (catches rotated copies).
Resume-safe: one .npz per row chunk in _work/cand_chunks/; output _work/candidates.csv (i<j, unique)."""
import os, sys, time
import numpy as np
from multiprocessing import Pool
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = f"{PROJ}/data_merged/_work"; CH = f"{WORK}/cand_chunks"; os.makedirs(CH, exist_ok=True)
K_H, D_MAX, K_E, COS_MIN, STEP = 15, 12, 10, 0.90, 256

def load():
    H = np.load(f"{WORK}/hashes.npz")["H"]; e = np.load(f"{WORK}/embeddings.npz")
    return H, e["F"].astype(np.float32), e["Ff"].astype(np.float32)

def chunk(i0):
    out = f"{CH}/{i0:06d}.npz"
    if os.path.exists(out): return i0
    H, F, Ff = load(); N = len(H); Hall = H.reshape(N, -1); H0 = H[:, 0, 0]
    i1 = min(i0 + STEP, N); rows = []
    for i in range(i0, i1):
        a = np.bitwise_count(Hall[i][:, None] ^ H0[None, :]).min(0)
        b = np.bitwise_count(Hall ^ H0[i]).min(1)
        d = np.minimum(a, b).astype(np.int16); d[i] = 99
        nn = np.argsort(d, kind="stable")[:K_H]; nn = nn[d[nn] <= D_MAX]
        s = np.maximum(np.maximum(F[i] @ F.T, F[i] @ Ff.T), Ff[i] @ F.T); s[i] = -1
        ne = np.argsort(-s, kind="stable")[:K_E]; ne = ne[s[ne] >= COS_MIN]
        for j in set(nn.tolist()) | set(ne.tolist()):
            rows.append((min(i, j), max(i, j), int(d[j]), float(s[j])))
    np.savez(out + ".tmp.npz", r=np.array(rows, dtype=np.float64).reshape(-1, 4)); os.replace(out + ".tmp.npz", out)
    return i0

if __name__ == "__main__":
    N = len(np.load(f"{WORK}/hashes.npz")["paths"]); starts = list(range(0, N, STEP)); t0 = time.time()
    todo = [s for s in starts if not os.path.exists(f"{CH}/{s:06d}.npz")]
    print(f"{N} images, {len(starts)} chunks, {len(todo)} to do", flush=True)
    with Pool(8) as p:
        for k, _ in enumerate(p.imap_unordered(chunk, todo), 1):
            done = len(starts) - len(todo) + k; el = time.time() - t0
            print(f"chunk {done}/{len(starts)} ({100*done/len(starts):.0f}%) {el:.0f}s, ETA {el/k*(len(todo)-k)/60:.1f} min", flush=True)
    R = np.concatenate([np.load(f"{CH}/{s:06d}.npz")["r"] for s in starts])
    paths = np.load(f"{WORK}/hashes.npz")["paths"]
    import csv
    R = R[np.lexsort((R[:, 1], R[:, 0]))]; keep = np.ones(len(R), bool); keep[1:] = (np.diff(R[:, 0]) != 0) | (np.diff(R[:, 1]) != 0); R = R[keep]
    with open(f"{WORK}/candidates.csv.tmp", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["i", "j", "phash_d", "cos", "a", "b"])
        for i, j, d, c in R: w.writerow([int(i), int(j), int(d), round(float(c), 4), paths[int(i)], paths[int(j)]])
    os.replace(f"{WORK}/candidates.csv.tmp", f"{WORK}/candidates.csv")
    print("candidate pairs:", len(R), "| via pHash<=12:", int((R[:, 2] <= D_MAX).sum()), "| via cos>=0.90 only:", int((R[:, 2] > D_MAX).sum()))
