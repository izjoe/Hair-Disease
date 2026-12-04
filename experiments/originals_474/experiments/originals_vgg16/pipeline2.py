"""Run 2: VGG16 on the 474 originals (split_801010) — long training + padding-shortcut test. Unattended, resume-safe.

Changes vs run 1 (everything else identical; model/optimizer/metrics code imported from pipeline.py):
  - max epochs 50 + 50; EarlyStopping(val_loss, patience=8, restore_best_weights=True) in both phases
    (ReduceLROnPlateau(val_loss, factor 0.5, patience 2, min_lr 1e-7) kept from the old run — with patience 8 it now becomes active)
  - phase 2 starts from the BEST phase-1 weights (ckpt_phase1); final model = lower val_loss of the two phase checkpoints
  - grid: preprocessing {pad (as dataset_224_v3), stretch (PIL LANCZOS resize to 224x224)} x seed {42, 1, 2}
Usage: python pipeline2.py HOME            (driver; HOME holds state/logs: experiments/originals_vgg16/run2)
       python pipeline2.py HOME step NAME  (one step)
Steps: prep -> train_<v>_<s> -> eval_<v>_<s> (x6) -> shortcut -> gradcam -> report. Finished steps are skipped on restart.
Env SMOKE=1: tiny run for testing (run folders go under HOME instead of results/)."""
import json, os, subprocess, sys, time, traceback
SOURCES = os.environ.get("HAIR_SOURCES_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "sources"))  # raw source downloads (not in the repo)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import pipeline as P1
from pipeline import CLASSES, PROJ, OV, log, wjson, wtext
SMOKE = os.environ.get("SMOKE") == "1"
VARIANTS = ["pad", "stretch"]; SEEDS = [42, 1, 2]
DIRS = {"pad": f"{OV}/processed_224", "stretch": f"{OV}/processed_224_stretch"}
RUNS = [(v, s) for v in VARIANTS for s in SEEDS]
STEPS = ["prep"] + [f"{k}_{v}_{s}" for v, s in RUNS for k in ("train", "eval")] + ["shortcut", "gradcam", "report"]
def deps(st):
    if st.startswith("train_"): return ["prep"]
    if st.startswith("eval_"): return ["train_" + st[5:]]
    if st == "gradcam": return ["eval_pad_42"]
    if st == "shortcut": return ["prep"]
    return []
RUN1 = dict(test=43.8, test_ci="29.2–58.3", hc_stretch=29.4, hc_pad=10.4)
OLD = dict(hc=21.5, hu=43.8, kaggle=88.82)

def run_dirs(home):
    f = f"{home}/runs.json"
    if os.path.exists(f): return {k: (v if os.path.isabs(v) else f"{PROJ}/{v}") for k, v in json.load(open(f)).items()}
    ts = time.strftime("%Y%m%d_%H%M%S"); root = home if SMOKE else f"{PROJ}/results"
    d = {f"{v}_{s}": f"{root}/vgg16_orig_long_{v}_seed{s}_{ts}" for v, s in RUNS}; wjson(f, d); return d

# ------------------------------------------------------------------ prep: stretch copies + pad_fraction table
def step_prep(home):
    import csv
    from PIL import Image, ImageOps
    S = list(csv.DictReader(open(f"{OV}/selection_originals.csv"))); H = list(csv.DictReader(open(f"{PROJ}/data_merged/merged_v1/holdout_external.csv")))
    M = list(csv.DictReader(open(f"{PROJ}/data_merged/merged_v1/manifest.csv")))
    raw = {(r["class"], r["file"].split("/")[-1]): r["file"] for r in csv.DictReader(open(f"{PROJ}/data_kaggle/raw_md5.csv"))}
    test_groups = {r["group_id"] for r in S if r["split_801010"] == "test"}
    items = []  # (set, class, source, filename, src_path, group_id)
    for r in S:
        src = os.path.join(SOURCES, r["source_path"]) if r["source"] != "kaggle" else f"{PROJ}/{r['source_path']}"
        items.append((r["split_801010"], r["class"], r["source"], r["chosen_file"], src, r["group_id"]))
    for r in H: items.append((f"holdout_{r['certainty']}", r["class"], r["source"], r["filename"], f"{PROJ}/{r['path']}", ""))
    miss = 0
    for r in M:
        if r["group_id"] in test_groups and r["source"] == "kaggle":
            k = (r["class"], r["filename"])
            if k in raw: items.append(("robustness", r["class"], "kaggle", r["filename"], f"{PROJ}/data_kaggle/raw/{raw[k]}", r["group_id"]))
            else: miss += 1
    out = f"{DIRS['stretch']}"; rows = []
    for st, c, src_name, fn, src, g in items:
        sub = st if st in ("train", "val", "test", "robustness") else f"holdout_external/{st.split('_')[1]}"
        dst = f"{out}/{sub}/{c}/{fn}"
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB"); w, h = im.size
            t = im.copy(); t.thumbnail((224, 224), Image.LANCZOS); tw, th = t.size   # pad variant geometry (as 08_resize_export.py)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                im.resize((224, 224), Image.LANCZOS).save(dst + ".tmp.jpg", quality=95); os.replace(dst + ".tmp.jpg", dst)
        rows.append(dict(set=st, **{"class": c}, source=src_name, filename=fn, group_id=g, orig_w=w, orig_h=h, thumb_w=tw, thumb_h=th,
                         pad_fraction=round(1 - tw * th / 224 ** 2, 5)))
    with open(f"{home}/pad_fraction.csv.tmp", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    os.replace(f"{home}/pad_fraction.csv.tmp", f"{home}/pad_fraction.csv")
    from collections import Counter
    log("prep: stretch copies + pad_fraction for", dict(Counter(r["set"] for r in rows)), "| robustness rows without raw file:", miss)
    assert miss == 0

# ------------------------------------------------------------------ train (run-1 step_train with the run-2 changes)
def step_train(home, v, seed):
    import numpy as np, pandas as pd, random
    import tensorflow as tf
    run = run_dirs(home)[f"{v}_{seed}"]; os.makedirs(run, exist_ok=True)
    cfg = P1.make_config(run)
    cfg.update(SEED=seed, EPOCHS_P1=50, EPOCHS_P2=50, ES_PATIENCE_P1=8, ES_PATIENCE_P2=8, DATA_DIR=DIRS[v], PREPROCESSING=v,
               PHASE2_START="best phase-1 weights (ckpt_phase1)", SMOKE=SMOKE,
               CHANGES_VS_RUN1="max epochs 50+50; EarlyStopping patience 8 (both phases); phase 2 starts from best phase-1 weights; "
                               "grid pad/stretch x seed 42/1/2; everything else identical")
    if SMOKE: cfg.update(EPOCHS_P1=2, EPOCHS_P2=2)
    wjson(f"{run}/config.json", cfg); SEED = seed
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    def load_split(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(f"{DIRS[v]}/{split}", image_size=(224, 224), batch_size=cfg["BATCH"],
                                                           label_mode="int", shuffle=shuffle, seed=SEED)
    train_raw, val_raw = load_split("train", True), load_split("val", False)
    assert train_raw.class_names == val_raw.class_names == CLASSES
    train_ds, val_ds = train_raw.prefetch(tf.data.AUTOTUNE), val_raw.prefetch(tf.data.AUTOTUNE)
    if SMOKE: train_ds, val_ds = train_ds.take(3), val_ds.take(2)
    ST = f"{run}/train_state.json"; LAST = f"{run}/last_epoch.weights.h5"
    state = json.load(open(ST)) if os.path.exists(ST) else dict(phase1_done=False, phase2_done=False, p={}, time_s={"1": 0.0, "2": 0.0})

    class ResES(tf.keras.callbacks.EarlyStopping):
        def __init__(self, resume=None, **kw): super().__init__(**kw); self._resume = resume
        def on_train_begin(self, logs=None):
            super().on_train_begin(logs)
            if self._resume: self.wait, self.best, self.best_epoch, self.best_weights = self._resume
    class ResRL(tf.keras.callbacks.ReduceLROnPlateau):
        def __init__(self, resume=None, **kw): super().__init__(**kw); self._resume = resume
        def on_train_begin(self, logs=None):
            super().on_train_begin(logs)
            if self._resume: self.wait, self.best, self.cooldown_counter = self._resume
    class Saver(tf.keras.callbacks.Callback):
        def __init__(self, ph, es, rl, ck): super().__init__(); self.ph, self.es, self.rl, self.ck = ph, es, rl, ck; self.t0 = time.time()
        def on_epoch_end(self, epoch, logs=None):
            tmp = LAST.replace(".weights.h5", ".tmp.weights.h5"); self.model.save_weights(tmp); os.replace(tmp, LAST)
            state["time_s"][str(self.ph)] += time.time() - self.t0; self.t0 = time.time()
            state["p"][str(self.ph)] = dict(epochs_done=epoch + 1, stopped=bool(self.model.stop_training),
                                           es=[int(self.es.wait), float(self.es.best), int(self.es.best_epoch or 0)],
                                           rl=[int(self.rl.wait), float(self.rl.best), int(self.rl.cooldown_counter)], ck_best=float(self.ck.best),
                                           lr=float(tf.keras.backend.get_value(self.model.optimizer.lr)))
            wjson(ST, state)
            log(f"[{v} s{seed}] phase {self.ph} epoch {epoch + 1}", {k: round(float(x), 4) if k != "lr" else float(x) for k, x in (logs or {}).items()})

    def run_phase(ph, model, epochs, patience):
        ck_path = f"{run}/ckpt_phase{ph}.weights.h5"; s = state["p"].get(str(ph)); done = s["epochs_done"] if s else 0
        if s and (s["stopped"] or done >= epochs): log(f"phase {ph} already finished ({done} epochs)"); return
        es_res = rl_res = None
        if s:
            lp = f"{run}/log_phase{ph}.csv"
            if os.path.exists(lp): lines = open(lp).read().splitlines(); wtext(lp, "\n".join(lines[:1 + done]) + "\n")
            model.load_weights(ck_path); best_w = model.get_weights(); model.load_weights(LAST)
            es_res = (s["es"][0], s["es"][1], s["es"][2], best_w); rl_res = tuple(s["rl"])
            tf.keras.backend.set_value(model.optimizer.lr, s["lr"]); log(f"phase {ph}: resuming after epoch {done}, lr {s['lr']}")
        es = ResES(resume=es_res, monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1)
        rl = ResRL(resume=rl_res, monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1)
        ck = tf.keras.callbacks.ModelCheckpoint(ck_path, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=0)
        if s: ck.best = s["ck_best"]
        cb = [es, rl, ck, tf.keras.callbacks.CSVLogger(f"{run}/log_phase{ph}.csv", append=bool(s)), Saver(ph, es, rl, ck)]
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, initial_epoch=done, callbacks=cb, verbose=0)

    tf.keras.utils.set_random_seed(SEED)
    model, base = P1.build_model(tf, cfg)
    if not state["phase1_done"]:
        P1.compile_model(tf, model, cfg["LR_P1"], cfg)
        log(f"[{v} s{seed}] PHASE 1 lr {cfg['LR_P1']}"); run_phase(1, model, cfg["EPOCHS_P1"], cfg["ES_PATIENCE_P1"])
        state["phase1_done"] = True; wjson(ST, state)
    if not state["phase2_done"]:
        model.load_weights(f"{run}/ckpt_phase1.weights.h5")      # run-2 change: phase 2 starts from the BEST phase-1 weights
        if not state["p"].get("2"): P1.set_phase2(base, cfg)
        else: P1.set_phase2(base, cfg)
        P1.compile_model(tf, model, cfg["LR_P2"], cfg)
        log(f"[{v} s{seed}] PHASE 2 from best phase-1 weights, fine-tune from {cfg['FINE_TUNE_FROM_LAYER']}, lr {cfg['LR_P2']}")
        run_phase(2, model, cfg["EPOCHS_P2"], cfg["ES_PATIENCE_P2"])
        state["phase2_done"] = True; wjson(ST, state)
    d1 = pd.read_csv(f"{run}/log_phase1.csv").assign(phase=1); d2 = pd.read_csv(f"{run}/log_phase2.csv").assign(phase=2)
    hist = pd.concat([d1, d2], ignore_index=True); hist.to_csv(f"{run}/history.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for a, k, t in zip(ax[:2], ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(hist[k].values, label="train (aug + dropout on)"); a.plot(hist["val_" + k].values, label="val (48 images)")
        a.axvline(len(d1) - 0.5, color="gray", ls="--", label="start fine-tuning"); a.set_title(f"{t} — {v}, seed {seed}"); a.set_xlabel("epoch"); a.legend()
    ax[2].semilogy(hist["lr"].values); ax[2].axvline(len(d1) - 0.5, color="gray", ls="--"); ax[2].set_title("learning rate"); ax[2].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(f"{run}/learning_curves.png", dpi=130); plt.close()
    res = {}
    for name in ("phase1", "phase2"):
        p = f"{run}/ckpt_{name}.weights.h5"
        m, _ = P1.build_model(tf, cfg); m.load_weights(p); P1.compile_model(tf, m, cfg["LR_P1"], cfg)
        l, a = m.evaluate(val_ds, verbose=0); res[name] = dict(val_loss=float(l), val_acc=float(a))
    best = min(res, key=lambda k: res[k]["val_loss"])
    m, _ = P1.build_model(tf, cfg); m.load_weights(f"{run}/ckpt_{best}.weights.h5"); P1.compile_model(tf, m, cfg["LR_P1"], cfg)
    m.save_weights(f"{run}/best_model.weights.h5")
    tr = load_split("train", False).prefetch(tf.data.AUTOTUNE)
    if SMOKE: tr = tr.take(2)
    tl, ta = m.evaluate(tr, verbose=0)
    info = dict(selected=best, **res, train_eval_no_aug=dict(loss=float(tl), acc=float(ta)), epochs_phase1=len(d1), epochs_phase2=len(d2),
                best_epoch_overall=int(hist["val_loss"].idxmin()) + 1, train_time_min=dict(phase1=state["time_s"]["1"] / 60, phase2=state["time_s"]["2"] / 60))
    wjson(f"{run}/model_selection.json", info); log(f"[{v} s{seed}] done:", info)

# ------------------------------------------------------------------ eval
def step_eval(home, v, seed):
    import numpy as np, pandas as pd, tensorflow as tf
    run = run_dirs(home)[f"{v}_{seed}"]; cfg = json.load(open(f"{run}/config.json"))
    model, _ = P1.build_model(tf, cfg); model.load_weights(f"{run}/best_model.weights.h5")
    S = pd.read_csv(f"{OV}/selection_originals.csv", dtype=str); D = DIRS[v]; sets = {}
    for sp in ("test", "val"):
        s = S[S.split_801010 == sp].reset_index(drop=True)
        d = pd.DataFrame(dict(file=s["chosen_file"], true=s["class"], source=s["source"], group_id=s["group_id"]))
        d["abs_path"] = D + f"/{sp}/" + s["class"] + "/" + s["chosen_file"]; sets[f"originals_{sp}"] = (d, None)
    tg = set(S[S.split_801010 == "test"].group_id); other = set(S[S.split_801010 != "test"].group_id)
    M = pd.read_csv(f"{PROJ}/data_merged/merged_v1/manifest.csv", dtype=str)
    c = M[M.group_id.isin(tg) & (M.source == "kaggle")].reset_index(drop=True); assert not set(c.group_id) & other
    d = pd.DataFrame(dict(file=c["filename"], true=c["class"], source=c["source"], group_id=c["group_id"]))
    d["abs_path"] = (PROJ + "/" + c["path"]) if v == "pad" else (D + "/robustness/" + c["class"] + "/" + c["filename"])
    sets["robustness_test_copies"] = (d, "group_id")
    HF = f"{PROJ}/data_merged/merged_v1/holdout_external.csv"   # not in the public repo (image list of unlicensed sources)
    H = pd.read_csv(HF, dtype=str) if os.path.exists(HF) else pd.DataFrame(columns=["filename", "class", "source", "certainty"])
    if not os.path.exists(HF): log("eval: holdout_external.csv not found -> holdout sets skipped")
    H["source"] = H["source"].map({"dermnet": "DermNet", "royprotity": "Roy & Protity", "fitzpatrick": "Fitzpatrick", "mendeley": "Mendeley"})
    for cert in ("certain", "uncertain"):
        h = H[H.certainty == cert].reset_index(drop=True)
        if not len(h): continue
        for pv in (v, [x for x in VARIANTS if x != v][0]):
            d = pd.DataFrame(dict(file=h["filename"], true=h["class"], source=h["source"]))
            d["abs_path"] = DIRS[pv] + f"/holdout_external/{cert}/" + h["class"] + "/" + h["filename"]
            sets[f"holdout_{cert}_{pv}" + ("" if pv == v else "_otherprep")] = (d, None)
    if os.environ.get("HAIR_EVAL_AVAILABLE_ONLY") == "1":   # opt-in: skip sets whose images are not available (e.g. holdout, not redistributed)
        for k in [k for k, (d, _) in sets.items() if not all(os.path.exists(p) for p in d["abs_path"])]: log("eval: skipping", k, "(input files missing)"); del sets[k]
    for _, (d, _) in sets.items(): assert all(os.path.exists(p) for p in d["abs_path"]), "missing input files"
    res = P1.eval_sets(run, "eval", model, sets)
    wjson(f"{run}/metrics.json", res)

# ------------------------------------------------------------------ shortcut analysis
FOL = "Folliculitis"
def bins(pf):
    return "0" if pf < 0.001 else "0-10%" if pf <= 0.10 else "10-25%" if pf <= 0.25 else ">25%"

def step_shortcut(home):
    import pandas as pd, numpy as np
    R = run_dirs(home); PF = pd.read_csv(f"{home}/pad_fraction.csv", dtype={"group_id": str})
    PF["bin"] = PF.pad_fraction.map(bins); out = {}; rows = []
    for (v, s) in RUNS:
        run = R[f"{v}_{s}"]
        for name, setkey in (("originals_test", "test"), (f"holdout_certain_{v}", "holdout_certain"), (f"holdout_uncertain_{v}", "holdout_uncertain"),
                             (f"holdout_certain_{[x for x in VARIANTS if x != v][0]}_otherprep", "holdout_certain"),
                             (f"holdout_uncertain_{[x for x in VARIANTS if x != v][0]}_otherprep", "holdout_uncertain")):
            f = f"{run}/predictions_eval_{name}.csv"
            if not os.path.exists(f): continue
            d = pd.read_csv(f); pf = PF[PF.set == setkey][["class", "filename", "pad_fraction", "bin"]]
            d = d.merge(pf, left_on=["true", "file"], right_on=["class", "filename"], how="left"); assert d.pad_fraction.notna().all(), name
            inp = "pad" if (name.endswith("_pad") or (name == "originals_test" and v == "pad") or name.endswith("pad_otherprep")) else "stretch"
            for _, r in d.iterrows():
                rows.append(dict(model=v, seed=s, set=setkey, input=inp, true=r["true"], pred=r["pred"], pad_fraction=r["pad_fraction"], bin=r["bin"]))
    A = pd.DataFrame(rows); A["is_fol"] = A.pred == FOL; A["set2"] = A.set.map(lambda x: "test" if x == "test" else "holdout")
    A.to_csv(f"{home}/shortcut_predictions_long.csv", index=False)
    t1 = A.groupby(["model", "input", "set2"]).is_fol.mean().unstack("set2").mul(100).round(1)
    t1s = A.groupby(["model", "input", "set2", "seed"]).is_fol.mean().unstack(["set2"]).mul(100).round(1)
    t2 = A.groupby(["model", "input", "bin"]).is_fol.agg(["mean", "size"]).assign(mean=lambda x: (100 * x["mean"]).round(1)).unstack("bin")
    T = PF[PF.set == "train"]
    t3 = T.groupby("class").pad_fraction.agg(n="size", mean=lambda x: round(100 * x.mean(), 1), share_gt25=lambda x: round(100 * (x > 0.25).mean(), 1),
                                              share_0=lambda x: round(100 * (x < 0.001).mean(), 1))
    t4 = T.groupby("source").pad_fraction.agg(n="size", mean=lambda x: round(100 * x.mean(), 1), share_gt25=lambda x: round(100 * (x > 0.25).mean(), 1),
                                               share_0=lambda x: round(100 * (x < 0.001).mean(), 1))
    t5 = PF.groupby("set").pad_fraction.agg(n="size", mean=lambda x: round(100 * x.mean(), 1), share_gt25=lambda x: round(100 * (x > 0.25).mean(), 1),
                                            share_0=lambda x: round(100 * (x < 0.001).mean(), 1))
    tb = T.assign(bin=T.pad_fraction.map(bins)).groupby("bin")["class"].apply(lambda x: round(100 * (x == FOL).mean(), 1)).rename("train_share_folliculitis_%")
    for n, t in (("fol_share_by_variant", t1), ("fol_share_by_variant_seed", t1s), ("fol_rate_by_padbin", t2), ("train_pad_by_class", t3),
                 ("train_pad_by_source", t4), ("pad_by_set", t5), ("train_fol_share_by_padbin", tb)):
        t.to_csv(f"{home}/shortcut_{n}.csv"); out[n] = t.to_string()
    wtext(f"{home}/shortcut_tables.txt", "\n\n".join(f"== {k}\n{v}" for k, v in out.items()) + "\n"); log("shortcut tables written")

# ------------------------------------------------------------------ Grad-CAM (pad, seed 42)
def step_gradcam(home):
    import numpy as np, pandas as pd, tensorflow as tf
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    run = run_dirs(home)["pad_42"]; cfg = json.load(open(f"{run}/config.json"))
    model, base = P1.build_model(tf, cfg); model.load_weights(f"{run}/best_model.weights.h5")
    conv = tf.keras.Model(base.inputs, base.get_layer("block5_conv3").output); pool = base.get_layer("block5_pool")
    i_base = [l.name for l in model.layers].index(base.name); head = model.layers[i_base + 1:]
    def cam(x):  # x: (224,224,3) float 0-255
        xp = tf.keras.applications.vgg16.preprocess_input(tf.constant(x[None].copy()))
        with tf.GradientTape() as t:
            c = conv(xp); t.watch(c); y = pool(c)
            for l in head: y = l(y, training=False) if "dropout" in l.name else l(y)
            k = int(tf.argmax(y[0])); sc = y[:, k]
        g = t.gradient(sc, c)[0]; w = tf.reduce_mean(g, axis=(0, 1)); m = tf.nn.relu(tf.reduce_sum(c[0] * w, -1)).numpy()
        m = tf.image.resize(m[..., None], (224, 224), method="bilinear").numpy()[..., 0]
        return m / (m.max() + 1e-12), k, float(y[0, k])
    PF = pd.read_csv(f"{home}/pad_fraction.csv")
    rows = []; P = []
    for cert in ("certain", "uncertain"):
        d = pd.read_csv(f"{run}/predictions_eval_holdout_{cert}_pad.csv"); d["cert"] = cert; P.append(d)
    P = pd.concat(P, ignore_index=True)
    for _, r in P.iterrows():
        g = PF[(PF.set == f"holdout_{r['cert']}") & (PF["class"] == r["true"]) & (PF.filename == r["file"])].iloc[0]
        x = tf.cast(tf.io.decode_jpeg(tf.io.read_file(f"{DIRS['pad']}/holdout_external/{r['cert']}/{r['true']}/{r['file']}"), channels=3), tf.float32).numpy()
        m, k, p = cam(x)
        mask = np.ones((224, 224), bool); tw, th = int(g.thumb_w), int(g.thumb_h); x0, y0 = (224 - tw) // 2, (224 - th) // 2
        mask[y0:y0 + th, x0:x0 + tw] = False                                     # True = padding
        band = np.zeros((224, 224), bool); bw, bh = max(1, int(0.1 * tw)), max(1, int(0.1 * th))
        band[y0:y0 + th, x0:x0 + tw] = True; band[y0 + bh:y0 + th - bh, x0 + bw:x0 + tw - bw] = False   # outer 10% of the photo
        s = m.sum() + 1e-12
        rows.append(dict(cert=r["cert"], file=r["file"], true=r["true"], pred=r["pred"], conf=r["confidence"], pad_area=mask.mean(),
                         cam_on_pad=(m * mask).sum() / s, border_area=band.mean(), cam_on_border=(m * band).sum() / s, _x=x, _m=m))
    C = pd.DataFrame(rows); C.drop(columns=["_x", "_m"]).to_csv(f"{run}/gradcam_holdout_stats.csv", index=False)
    F = C[C.pred == FOL].sort_values("conf", ascending=False).head(12)
    n = len(F); fig, ax = plt.subplots(max(1, (n + 1) // 2), 4, figsize=(16, 4 * max(1, (n + 1) // 2)))
    ax = np.atleast_2d(ax)
    for i, (_, r) in enumerate(F.iterrows()):
        a1, a2 = ax[i // 2, (i % 2) * 2], ax[i // 2, (i % 2) * 2 + 1]
        a1.imshow(r["_x"].astype("uint8")); a1.set_title(f"true {r['true']}\n{r['file'][:28]}", fontsize=8); a1.axis("off")
        a2.imshow(r["_x"].astype("uint8")); a2.imshow(r["_m"], cmap="jet", alpha=0.45); a2.axis("off")
        a2.set_title(f"pred Folliculitis {r['conf']:.2f}\nCAM on padding {100*r['cam_on_pad']:.0f}% (pad area {100*r['pad_area']:.0f}%)", fontsize=8)
    for a in ax.ravel()[2 * n:]: a.axis("off")
    plt.suptitle("Grad-CAM (block5_conv3), VGG16 pad seed 42, holdout images predicted Folliculitis (most confident 12)", fontsize=11)
    plt.tight_layout(); plt.savefig(f"{run}/gradcam_folliculitis_holdout.png", dpi=110); plt.close()
    def agg(x): return dict(n=int(len(x)), pad_area=float(x.pad_area.mean()), cam_on_pad=float(x.cam_on_pad.mean()),
                            border_area=float(x.border_area.mean()), cam_on_border=float(x.cam_on_border.mean()))
    st = dict(folliculitis_pred=agg(C[C.pred == FOL]), other_pred=agg(C[C.pred != FOL]), grid=agg(F),
              padded_only_fol=agg(C[(C.pred == FOL) & (C.pad_area > 0.001)]), padded_only_other=agg(C[(C.pred != FOL) & (C.pad_area > 0.001)]))
    wjson(f"{home}/gradcam_stats.json", st); log("gradcam:", st)

# ------------------------------------------------------------------ report
def step_report(home):
    import pandas as pd, numpy as np
    R = run_dirs(home); rows = []
    f1 = lambda m: f"{100*m['accuracy']:.1f} ({100*m['accuracy_ci95'][0]:.1f}–{100*m['accuracy_ci95'][1]:.1f})"
    for v, s in RUNS:
        run = R[f"{v}_{s}"]; ms = json.load(open(f"{run}/model_selection.json")) if os.path.exists(f"{run}/model_selection.json") else None
        mt = json.load(open(f"{run}/metrics.json")) if os.path.exists(f"{run}/metrics.json") else None
        o = [x for x in VARIANTS if x != v][0]
        r = dict(variant=v, seed=s, run=os.path.basename(run))
        if ms: r.update(ep1=ms["epochs_phase1"], ep2=ms["epochs_phase2"], sel=ms["selected"], val_loss=ms[ms["selected"]]["val_loss"],
                        val_acc=ms[ms["selected"]]["val_acc"], train_acc_noaug=ms["train_eval_no_aug"]["acc"],
                        time_min=sum(ms["train_time_min"].values()))
        if mt:
            g = lambda k: mt.get(k, {}).get("accuracy", np.nan)
            r.update(test=g("originals_test"), test_ci=mt["originals_test"]["accuracy_ci95"], test_bal=mt["originals_test"]["balanced_accuracy"],
                     test_f1=mt["originals_test"]["macro_f1"], robust=g("robustness_test_copies"), hc=g(f"holdout_certain_{v}"), hu=g(f"holdout_uncertain_{v}"),
                     hc_other=g(f"holdout_certain_{o}_otherprep"), hu_other=g(f"holdout_uncertain_{o}_otherprep"),
                     hc_ci=mt[f"holdout_certain_{v}"]["accuracy_ci95"],
                     hc_src={k: x["accuracy"] for k, x in mt[f"holdout_certain_{v}"].get("accuracy_by_source", {}).items()})
        rows.append(r)
    T = pd.DataFrame(rows); T.drop(columns=[c for c in T.columns if c.endswith("_ci") or c == "hc_src"]).to_csv(f"{home}/run2_table.csv", index=False)
    pct = lambda x: "n/a" if pd.isna(x) else f"{100*x:.1f}"
    L = ["# VGG16 on originals_v1 — run 2 (long training + padding-shortcut test)", "",
         f"Pipeline: `experiments/originals_vgg16/pipeline2.py`; logs/state: `{home}`. Generated {time.strftime('%Y-%m-%d %H:%M')}.", "",
         "**Changes vs run 1** (everything else identical: legacy Adam, lr 1e-3 / 1e-5, frozen backbone then block5 fine-tuning, same augmentation",
         "layers, sparse CE, batch 8, ReduceLROnPlateau(factor 0.5, patience 2) kept): max epochs 50 + 50; EarlyStopping(val_loss, patience 8,",
         "restore_best_weights) in both phases; phase 2 starts from the best phase-1 weights; final model = lower val loss of the two phase",
         "checkpoints; grid pad/stretch × seed 42/1/2. With patience 8 the old ReduceLROnPlateau now actually lowers the LR.", "",
         "## Main table (accuracy %; holdout = own preprocessing, 'other' = the other preprocessing)", "",
         "| variant | seed | epochs p1/p2 | best val loss | val acc | test acc (95% CI) | robust copies | holdout certain | holdout uncertain | certain (other prep) | train acc no-aug |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        ci = r.get("test_ci"); tci = f"{pct(r.get('test'))} ({100*ci[0]:.1f}–{100*ci[1]:.1f})" if isinstance(ci, list) else "n/a"
        L.append(f"| {r['variant']} | {r['seed']} | {r.get('ep1', 'n/a'):.0f}/{r.get('ep2', 0):.0f} | {r.get('val_loss', np.nan):.3f} | {pct(r.get('val_acc'))} | {tci} | "
                 f"{pct(r.get('robust'))} | {pct(r.get('hc'))} | {pct(r.get('hu'))} | {pct(r.get('hc_other'))} | {pct(r.get('train_acc_noaug'))} |"
                 if "ep1" in r and not pd.isna(r.get("ep1")) else f"| {r['variant']} | {r['seed']} | FAILED | | | | | | | | |")
    L += ["", "**Mean ± SD over the 3 seeds**", "", "| variant | epochs p1/p2 | val acc | test acc | robust copies | holdout certain | holdout uncertain | certain (other prep) |", "|---|---|---|---|---|---|---|---|"]
    ms = lambda x: f"{100*np.nanmean(x):.1f} ± {100*np.nanstd(x, ddof=1):.1f}" if np.isfinite(x).sum() > 1 else "n/a"
    for v in VARIANTS:
        t = T[T.variant == v]
        if "test" not in t or t["test"].isna().all(): L.append(f"| {v} | n/a |  |  |  |  |  |  |"); continue
        L.append(f"| {v} | {t.ep1.mean():.0f}/{t.ep2.mean():.0f} | {ms(t.val_acc.values.astype(float))} | {ms(t.test.values.astype(float))} | "
                 f"{ms(t.robust.values.astype(float))} | {ms(t.hc.values.astype(float))} | {ms(t.hu.values.astype(float))} | {ms(t.hc_other.values.astype(float))} |")
    L += [f"| run 1 (pad, 5+2 epochs, seed 42) | 5/2 | 66.7 | {RUN1['test']} ({RUN1['test_ci']}) | 37.9 | 10.4 (pad) / 29.4 (stretch) | 6.8 / 28.8 | — |",
          f"| old VGG16 (leaked Kaggle data) | 4/4 | — | {OLD['kaggle']} (leaked v3 test) | — | {OLD['hc']} | {OLD['hu']} | — |", ""]
    src = [f"{r['variant']} s{r['seed']}: " + ", ".join(f"{k} {100*x:.1f}" for k, x in r["hc_src"].items()) for _, r in T.iterrows() if isinstance(r.get("hc_src"), dict)]
    L += ["Holdout certain accuracy by source (own preprocessing): " + "; ".join(src), ""]
    # shortcut
    if os.path.exists(f"{home}/shortcut_fol_share_by_variant.csv"):
        a = pd.read_csv(f"{home}/shortcut_fol_share_by_variant.csv"); b = pd.read_csv(f"{home}/shortcut_fol_rate_by_padbin.csv", header=[0, 1], index_col=[0, 1])
        c = pd.read_csv(f"{home}/shortcut_train_pad_by_class.csv"); d = pd.read_csv(f"{home}/shortcut_train_pad_by_source.csv")
        e = pd.read_csv(f"{home}/shortcut_pad_by_set.csv"); tb = pd.read_csv(f"{home}/shortcut_train_fol_share_by_padbin.csv")
        L += ["## Shortcut analysis (padding hypothesis)", "", "Share of predictions = Folliculitis (%, pooled over 3 seeds; true Folliculitis share: test 8.3%, holdout certain 1.2%, uncertain 4.1%):", "",
              "| model | input | test | holdout |", "|---|---|---|---|"]
        for _, r in a.iterrows(): L.append(f"| {r['model']} | {r['input']} | {r.get('test', float('nan'))} | {r.get('holdout', float('nan'))} |")
        L += ["", "Folliculitis prediction rate (%) by pad_fraction bin (test + holdout, pooled over seeds; n in brackets):", "",
              "| model | input | 0 | 0–10% | 10–25% | >25% |", "|---|---|---|---|---|---|"]
        for (mo, inp), r in b.iterrows():
            cell = lambda k: f"{r[('mean', k)]:.1f} ({int(r[('size', k)])})" if ("mean", k) in r and not pd.isna(r[("mean", k)]) else "—"
            L.append(f"| {mo} | {inp} | {cell('0')} | {cell('0-10%')} | {cell('10-25%')} | {cell('>25%')} |")
        L += ["", "pad_fraction in TRAIN (pad variant; mean %, share with > 25% padding, share with no padding):", "", "| class | n | mean | >25% | none |", "|---|---|---|---|---|"]
        for _, r in c.iterrows(): L.append(f"| {r['class']} | {r['n']} | {r['mean']} | {r['share_gt25']} | {r['share_0']} |")
        L += ["", "| source (train) | n | mean | >25% | none |", "|---|---|---|---|---|"]
        for _, r in d.iterrows(): L.append(f"| {r['source']} | {r['n']} | {r['mean']} | {r['share_gt25']} | {r['share_0']} |")
        L += ["", "| set | n | mean pad % | >25% | none |", "|---|---|---|---|---|"]
        for _, r in e.iterrows(): L.append(f"| {r['set']} | {r['n']} | {r['mean']} | {r['share_gt25']} | {r['share_0']} |")
        L += ["", "Share of Folliculitis among TRAIN images per pad bin: " + ", ".join(f"{r['bin']}: {r.iloc[1]}%" for _, r in tb.iterrows()), ""]
    if os.path.exists(f"{home}/gradcam_stats.json"):
        g = json.load(open(f"{home}/gradcam_stats.json"))
        L += ["## Grad-CAM (pad, seed 42; block5_conv3)", "",
              f"Grid: `{R['pad_42']}/gradcam_folliculitis_holdout.png` (third-party images — never commit).", "",
              "| holdout images | n | padding area % | Grad-CAM mass on padding % | outer-10% photo border area % | CAM mass on border % |", "|---|---|---|---|---|---|"]
        for k, lab in (("folliculitis_pred", "predicted Folliculitis"), ("other_pred", "predicted other"), ("grid", "grid (12 shown)"),
                       ("padded_only_fol", "padded images, pred Folliculitis"), ("padded_only_other", "padded images, pred other")):
            x = g[k]; L.append(f"| {lab} | {x['n']} | {100*x['pad_area']:.1f} | {100*x['cam_on_pad']:.1f} | {100*x['border_area']:.1f} | {100*x['cam_on_border']:.1f} |")
        L += ["", "GRADCAM_CONCLUSION_PLACEHOLDER", ""]
    L += ["## Overfitting check (selected checkpoint)", "", "| variant | seed | train acc (no aug) | val acc | gap (pp) |", "|---|---|---|---|---|"]
    for _, r in T.iterrows():
        if not pd.isna(r.get("train_acc_noaug", np.nan)):
            L.append(f"| {r['variant']} | {r['seed']} | {pct(r['train_acc_noaug'])} | {pct(r['val_acc'])} | {100*(r['train_acc_noaug']-r['val_acc']):+.1f} |")
    L += ["", "## What this means", "", "WHAT_THIS_MEANS_PLACEHOLDER", ""]
    if os.path.exists(f"{home}/ERROR.md"): L += ["**Errors occurred: see ERROR.md.**", ""]
    L += ["Notes: test/val have 48 images (1 image ≈ 2.1 pp); robust copies = Kaggle augmented copies of the 37 Kaggle test photos",
          "(group bootstrap CI); macro metrics on the holdout are over the true classes present. Run 1's holdout 'stretch' was a TF bilinear",
          "resize of the original file; run 2's stretch copies are PIL LANCZOS resizes (very close). Per-run files: metrics.json,",
          "predictions_eval_*.csv, cm_eval_*.png, learning_curves.png, history.csv, model_selection.json."]
    txt = "\n".join(L) + "\n"
    out = f"{HERE}/run2_summary.md" if not SMOKE else f"{home}/run2_summary.md"
    if os.path.exists(out):   # keep hand-written conclusions if the report is regenerated
        old = open(out).read()
        for tag in ("GRADCAM_CONCLUSION", "WHAT_THIS_MEANS"):
            import re
            mm = re.search(rf"<!--{tag}-->(.*?)<!--/{tag}-->", old, re.S)
            if mm: txt = txt.replace(f"{tag}_PLACEHOLDER", f"<!--{tag}-->{mm.group(1)}<!--/{tag}-->")
    txt = txt.replace("GRADCAM_CONCLUSION_PLACEHOLDER", "<!--GRADCAM_CONCLUSION-->_(conclusion pending visual review of the grid; see the numbers above)_<!--/GRADCAM_CONCLUSION-->")
    txt = txt.replace("WHAT_THIS_MEANS_PLACEHOLDER", "<!--WHAT_THIS_MEANS-->_(pending)_<!--/WHAT_THIS_MEANS-->")
    wtext(out, txt)
    key = "\n".join(L[:L.index("## Shortcut analysis (padding hypothesis)")] if "## Shortcut analysis (padding hypothesis)" in L else L)
    for v, s in RUNS:
        run = R[f"{v}_{s}"]
        if os.path.isdir(run): wtext(f"{run}/summary.md", f"# Run {os.path.basename(run)}\n\nFull report: `experiments/originals_vgg16/run2_summary.md`.\n\n" + key + "\n")
    print(txt)

# ------------------------------------------------------------------ driver
def driver(home):
    os.makedirs(f"{home}/steps", exist_ok=True); run_dirs(home); failed = set(); log("pipeline2 start", home, "SMOKE" if SMOKE else "")
    for st in STEPS:
        if os.path.exists(f"{home}/steps/{st}.done"): log(f"step {st}: already done"); continue
        if any(d in failed or not os.path.exists(f"{home}/steps/{d}.done") for d in deps(st)):
            log(f"step {st}: skipped (depends on a failed step)"); failed.add(st); continue
        ok = False
        for attempt in (1, 2):
            log(f"step {st}: attempt {attempt}")
            r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), home, "step", st], env=dict(os.environ, PYTHONHASHSEED="42"))
            if r.returncode == 0: ok = True; break
            log(f"step {st}: exit code {r.returncode}")
        if ok: wtext(f"{home}/steps/{st}.done", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        else:
            failed.add(st)
            with open(f"{home}/ERROR.md", "a") as fh: fh.write(f"## step `{st}` failed twice ({time.strftime('%Y-%m-%d %H:%M')}); traceback in pipeline.log\n\n")
    wtext(f"{home}/DONE", f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; failed steps: {sorted(failed) or 'none'}\n"); log("pipeline2 DONE; failed:", sorted(failed) or "none")

if __name__ == "__main__":
    home = os.path.abspath(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[2] == "step":
        st = sys.argv[3]
        try:
            if st in ("prep", "shortcut", "gradcam", "report"): globals()[f"step_{st}"](home)
            else:
                k, v, s = st.split("_"); (step_train if k == "train" else step_eval)(home, v, int(s))
        except Exception: traceback.print_exc(); sys.exit(1)
    else: driver(home)
