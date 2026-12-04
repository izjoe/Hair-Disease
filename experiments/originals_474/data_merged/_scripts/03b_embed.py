"""Step 3b (run with a TensorFlow Python): MobileNetV2 ImageNet embeddings (GAP, L2-normalised) of every merged image
and of its mirror - the method of notebooks/Resplit_Embedding.ipynb Cell 5. Kaggle embeddings are reused from
results/resplit_v3/embeddings.npz (v1 order rebuilt as in Cell 4) after re-computing a sample to confirm they agree.
Output: data_merged/_work/embeddings.npz (order = hashes.npz)."""
import os, random
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
import numpy as np, tensorflow as tf
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = f"{PROJ}/data_merged/_work"; V1 = os.path.join(SOURCES, "data_processed/dataset_224")
paths = list(np.load(f"{WORK}/hashes.npz")["paths"])
v1 = []
for s in ["train", "val", "test"]:
    for c in sorted(d for d in os.listdir(f"{V1}/{s}") if not d.startswith(".")):
        v1 += [(c, f) for f in sorted(os.listdir(f"{V1}/{s}/{c}")) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
idx = {k: i for i, k in enumerate(v1)}; assert len(idx) == len(v1) == 11896
e = np.load(f"{PROJ}/results/resplit_v3/embeddings.npz"); F0, Ff0 = e["F"].astype(np.float32), e["Ff"].astype(np.float32)
inp = tf.keras.Input(shape=(224, 224, 3)); x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
x = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", pooling="avg")(x); emb = tf.keras.Model(inp, x)
def embed(ps, flip):
    imgs = []
    for p in ps:
        img = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(f"{PROJ}/{p}"), channels=3), (224, 224))
        imgs.append(tf.image.flip_left_right(img) if flip else img)
    f = emb.predict(tf.stack(imgs), verbose=0, batch_size=64).astype(np.float32)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
kag = [p for p in paths if "dataset_224_v3/" in p]
samp = random.Random(42).sample(kag, 32); k = [idx[(p.split("/")[-2], p.split("/")[-1])] for p in samp]
cos = (embed(samp, False) * F0[k]).sum(1); print(f"reuse check: cosine(recomputed, stored) min {cos.min():.4f} mean {cos.mean():.4f}")
assert cos.min() > 0.99
F = np.zeros((len(paths), 1280), np.float32); Ff = np.zeros_like(F)
ext = [i for i, p in enumerate(paths) if "dataset_224_v3/" not in p]
for i, p in enumerate(paths):
    if i not in ext: j = idx[(p.split("/")[-2], p.split("/")[-1])]; F[i], Ff[i] = F0[j], Ff0[j]
F[ext] = embed([paths[i] for i in ext], False); Ff[ext] = embed([paths[i] for i in ext], True)
np.savez(f"{WORK}/embeddings.tmp.npz", F=F.astype(np.float16), Ff=Ff.astype(np.float16)); os.replace(f"{WORK}/embeddings.tmp.npz", f"{WORK}/embeddings.npz")
print("embeddings", F.shape, "external computed:", len(ext))
