"""VGG16 on the 474 originals (originals_v1, split_801010), SAME configuration as results/vgg16_seed42_20261107_211549
(notebooks/VGG16_HD_local.ipynb), then evaluation. Unattended, resume-safe pipeline.

Usage:  python pipeline.py RUN_DIR                 # driver: runs all steps (each in its own subprocess), skips finished steps
        python pipeline.py RUN_DIR step <name>     # one step: train | eval_new | eval_old | summary
Env:    SMOKE=1 -> tiny run (1 epoch per phase, few batches) for testing the code.
Steps write RUN_DIR/steps/<name>.done when finished. A failing step is retried once; then ERROR.md is written and the steps
that do not depend on it still run. RUN_DIR/DONE is written at the end.
Training resume: weights + callback state are saved after every epoch (last_epoch.weights.h5, train_state.json); on restart
the phase continues from the last finished epoch (EarlyStopping / ReduceLROnPlateau / ModelCheckpoint state restored;
the Adam moment estimates restart from zero, which only matters if the run was interrupted)."""
import json, os, subprocess, sys, time, traceback
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
OLD_RUN = f"{PROJ}/results/vgg16_seed42_20261107_211549"
OV = f"{PROJ}/data_merged/originals_v1"; P224 = f"{OV}/processed_224"
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness",
           "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
SMOKE = os.environ.get("SMOKE") == "1"
STEPS = ["train", "eval_new", "eval_old", "summary"]
DEPENDS = {"eval_new": ["train"], "eval_old": [], "summary": []}
N_BOOT = 2000

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def wjson(path, obj):
    with open(path + ".tmp", "w") as fh: json.dump(obj, fh, indent=1, default=float); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)

def wtext(path, text):
    with open(path + ".tmp", "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)

# ------------------------------------------------------------------ config (copied from the old run's config.json + notebook)
def make_config(run):
    old = json.load(open(f"{OLD_RUN}/config.json"))
    keys = ["SEED", "IMG_SIZE", "BATCH", "MIXED_PRECISION", "USE_LEGACY_ADAM", "PREPROCESS", "DENSE_UNITS", "DROPOUT", "EPOCHS_P1",
            "LR_P1", "ES_PATIENCE_P1", "EPOCHS_P2", "LR_P2", "FINE_TUNE_FROM_LAYER", "ES_PATIENCE_P2", "AUG"]
    cfg = {k: old[k] for k in keys}
    cfg.update(  # notebook cell 41 / 32 / 18 (not in config.json)
        RLROP=dict(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7), ES_MONITOR="val_loss", RESTORE_BEST_WEIGHTS=True,
        CKPT_MONITOR="val_loss", LOSS="sparse_categorical_crossentropy", CLASS_WEIGHT=None, BASE_WEIGHTS="imagenet",
        SELECTION="lower val_loss of the phase-1 and phase-2 best checkpoints (as the old run, cell 53)",
        DATA_DIR=P224, SPLIT_COLUMN="split_801010", CLASSES=CLASSES, OLD_RUN=OLD_RUN, RUN_DIR=run, SMOKE=SMOKE)
    if SMOKE: cfg.update(EPOCHS_P1=3, EPOCHS_P2=2, ES_PATIENCE_P1=5, ES_PATIENCE_P2=5)
    return cfg

# ------------------------------------------------------------------ model (notebook cells 30 + 32, copied)
def build_model(tf, cfg):
    IMG_SIZE = tuple(cfg["IMG_SIZE"]); AUG = cfg["AUG"]
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip(AUG["flip"]),
        tf.keras.layers.RandomRotation(AUG["rotation"]),
        tf.keras.layers.RandomTranslation(AUG["shift"], AUG["shift"]),
        tf.keras.layers.RandomZoom(AUG["zoom"]),
    ], name="augmentation")
    base = tf.keras.applications.VGG16(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    assert cfg["PREPROCESS"] == "imagenet_vgg"
    x = tf.keras.applications.vgg16.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(cfg["DENSE_UNITS"], activation="relu")(x)
    x = tf.keras.layers.Dropout(cfg["DROPOUT"])(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs), base

def compile_model(tf, m, lr, cfg):
    opt = tf.keras.optimizers.legacy.Adam(lr) if cfg["USE_LEGACY_ADAM"] and hasattr(tf.keras.optimizers, "legacy") else tf.keras.optimizers.Adam(lr)
    m.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

def set_phase2(base, cfg):
    at = next(i for i, l in enumerate(base.layers) if l.name == cfg["FINE_TUNE_FROM_LAYER"])
    base.trainable = True
    for layer in base.layers[:at]: layer.trainable = False
    return at

# ------------------------------------------------------------------ step: train
def step_train(run):
    import numpy as np, pandas as pd, random
    import tensorflow as tf
    cfg = make_config(run); wjson(f"{run}/config.json", cfg); SEED = cfg["SEED"]
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    log("TF", tf.__version__, "GPU", tf.config.list_physical_devices("GPU"))
    def load_split(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(f"{P224}/{split}", image_size=tuple(cfg["IMG_SIZE"]), batch_size=cfg["BATCH"],
                                                           label_mode="int", shuffle=shuffle, seed=SEED)
    train_raw, val_raw = load_split("train", True), load_split("val", False)
    assert train_raw.class_names == val_raw.class_names == CLASSES, train_raw.class_names
    wjson(f"{run}/class_names.json", CLASSES)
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
            self.model.save_weights(LAST.replace(".weights.h5", ".tmp.weights.h5")); os.replace(LAST.replace(".weights.h5", ".tmp.weights.h5"), LAST)
            state["time_s"][str(self.ph)] += time.time() - self.t0; self.t0 = time.time()
            state["p"][str(self.ph)] = dict(epochs_done=epoch + 1, stopped=bool(self.model.stop_training),
                                           es=[int(self.es.wait), float(self.es.best), int(self.es.best_epoch) if self.es.best_epoch is not None else 0],
                                           rl=[int(self.rl.wait), float(self.rl.best), int(self.rl.cooldown_counter)], ck_best=float(self.ck.best),
                                           lr=float(tf.keras.backend.get_value(self.model.optimizer.lr)))
            wjson(ST, state); log(f"phase {self.ph} epoch {epoch + 1} saved", {k: round(float(v), 4) for k, v in (logs or {}).items()})

    def run_phase(ph, model, epochs, patience, lr):
        ck_path = f"{run}/ckpt_phase{ph}.weights.h5"; s = state["p"].get(str(ph)); done = s["epochs_done"] if s else 0
        if s and (s["stopped"] or done >= epochs): log(f"phase {ph} already finished ({done} epochs)"); return
        es_res = rl_res = None
        if s:  # resume inside the phase
            lp = f"{run}/log_phase{ph}.csv"   # drop log rows of an epoch that finished after the last saved state
            if os.path.exists(lp):
                lines = open(lp).read().splitlines(); wtext(lp, "\n".join(lines[:1 + done]) + "\n")
            model.load_weights(ck_path); best_w = model.get_weights(); model.load_weights(LAST)
            es_res = (s["es"][0], s["es"][1], s["es"][2], best_w); rl_res = tuple(s["rl"])
            tf.keras.backend.set_value(model.optimizer.lr, s["lr"]); log(f"phase {ph}: resuming after epoch {done}, lr {s['lr']}")
        es = ResES(resume=es_res, monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1)
        rl = ResRL(resume=rl_res, monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1)
        ck = tf.keras.callbacks.ModelCheckpoint(ck_path, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=0)
        if s: ck.best = s["ck_best"]
        cb = [es, rl, ck, tf.keras.callbacks.CSVLogger(f"{run}/log_phase{ph}.csv", append=bool(s)), Saver(ph, es, rl, ck)]
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, initial_epoch=done, callbacks=cb, verbose=2)

    tf.keras.utils.set_random_seed(SEED)   # cell 39
    model, base = build_model(tf, cfg)
    if not state["phase1_done"]:
        compile_model(tf, model, cfg["LR_P1"], cfg)
        if state["p"].get("1"): log("phase 1 resume")
        log("PHASE 1: head only, lr", cfg["LR_P1"]); run_phase(1, model, cfg["EPOCHS_P1"], cfg["ES_PATIENCE_P1"], cfg["LR_P1"])
        if not state["p"]["1"]["stopped"] and os.path.exists(LAST): model.load_weights(LAST)  # (no-op: model already holds these weights)
        model.save_weights(f"{run}/after_phase1.weights.h5"); state["phase1_done"] = True; wjson(ST, state)
    if not state["phase2_done"]:
        model.load_weights(f"{run}/after_phase1.weights.h5")
        at = set_phase2(base, cfg); compile_model(tf, model, cfg["LR_P2"], cfg)
        log(f"PHASE 2: fine-tune from {cfg['FINE_TUNE_FROM_LAYER']} (index {at}), lr", cfg["LR_P2"],
            "trainable params", int(sum(np.prod(w.shape) for w in model.trainable_weights)))
        run_phase(2, model, cfg["EPOCHS_P2"], cfg["ES_PATIENCE_P2"], cfg["LR_P2"])
        state["phase2_done"] = True; wjson(ST, state)
    # history + curves
    d1 = pd.read_csv(f"{run}/log_phase1.csv").assign(phase=1); d2 = pd.read_csv(f"{run}/log_phase2.csv").assign(phase=2)
    hist = pd.concat([d1, d2], ignore_index=True); hist.to_csv(f"{run}/history.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, k, t in zip(ax, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(hist[k].values, "o-", label="train (augmentation + dropout on)"); a.plot(hist["val_" + k].values, "o-", label="val")
        a.axvline(len(d1) - 0.5, color="gray", linestyle="--", label="start fine-tuning"); a.set_title(t); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(f"{run}/learning_curves.png", dpi=150); plt.close()
    # model selection (cell 53): evaluate both checkpoints on val, keep the lower val_loss
    res = {}
    for name in ("phase1", "phase2"):
        p = f"{run}/ckpt_{name.replace('phase', 'phase')}.weights.h5"
        if os.path.exists(p):
            m, _ = build_model(tf, cfg); m.load_weights(p); compile_model(tf, m, cfg["LR_P1"], cfg)
            l, a = m.evaluate(val_ds, verbose=0); res[name] = dict(val_loss=float(l), val_acc=float(a), path=p)
            log(f"{name}: val_loss {l:.4f} val_acc {a:.4f}")
    best = min(res, key=lambda k: res[k]["val_loss"])
    m, _ = build_model(tf, cfg); m.load_weights(res[best]["path"]); compile_model(tf, m, cfg["LR_P1"], cfg)
    m.save_weights(f"{run}/best_model.weights.h5")
    tr_eval = load_split("train", False).prefetch(tf.data.AUTOTUNE)
    if SMOKE: tr_eval = tr_eval.take(2)
    tl, ta = m.evaluate(tr_eval, verbose=0)  # train set WITHOUT augmentation/dropout, for the overfitting check
    wjson(f"{run}/model_selection.json", dict(selected=best, **res, train_eval_no_aug=dict(loss=float(tl), acc=float(ta))))
    # checkpoint_70.md
    bi = int(hist["val_loss"].idxmin()); r = hist.loc[bi]
    gap = hist.assign(gap=hist["accuracy"] - hist["val_accuracy"])
    txt = [f"# Checkpoint 70% (training finished) — {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"- Epochs run: phase 1 {len(d1)}/{cfg['EPOCHS_P1']}, phase 2 {len(d2)}/{cfg['EPOCHS_P2']} (total {len(hist)}).",
           f"- Training time: phase 1 {state['time_s']['1']/60:.1f} min, phase 2 {state['time_s']['2']/60:.1f} min.",
           f"- Best val loss {r['val_loss']:.4f} at overall epoch {bi + 1} (phase {int(r['phase'])}), val acc there {r['val_accuracy']:.4f}.",
           f"- Best val accuracy {hist['val_accuracy'].max():.4f} at overall epoch {int(hist['val_accuracy'].idxmax()) + 1}.",
           f"- Selected checkpoint (lower val loss, as the old run): **{best}** — val loss {res[best]['val_loss']:.4f}, val acc {res[best]['val_acc']:.4f}.",
           f"- Train set evaluated without augmentation/dropout with the selected weights: loss {tl:.4f}, acc {ta:.4f} "
           f"(vs val acc {res[best]['val_acc']:.4f}; gap {ta - res[best]['val_acc']:+.3f}).",
           f"- Curves: `{run}/learning_curves.png`; history: `history.csv`.", "", "| epoch | phase | train acc | val acc | train loss | val loss | lr |", "|---|---|---|---|---|---|---|"]
    for i, h in hist.iterrows():
        txt.append(f"| {i + 1} | {int(h['phase'])} | {h['accuracy']:.3f} | {h['val_accuracy']:.3f} | {h['loss']:.3f} | {h['val_loss']:.3f} | {h.get('lr', float('nan')):.0e} |")
    last = gap.iloc[-1]
    txt += ["", f"Overfitting signs: last epoch train acc {last['accuracy']:.3f} vs val acc {last['val_accuracy']:.3f} (gap {last['gap']:+.3f}); "
            f"train loss {last['loss']:.3f} vs val loss {last['val_loss']:.3f}. Note: val has only 48 images (1 val image = 2.1 pp)."]
    wtext(f"{run}/checkpoint_70.md", "\n".join(txt) + "\n"); log("\n".join(txt))

# ------------------------------------------------------------------ evaluation helpers
def load_paths(tf, np, paths, size=(224, 224)):
    """As image_dataset_from_directory / vgg16_model.load_image: decode RGB, bilinear resize (no crop), float32 0-255."""
    def one(p):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        return tf.cast(tf.image.resize(img, size, method="bilinear"), tf.float32)
    return one

def predict(tf, np, model, paths, batch=8):
    one = load_paths(tf, np, paths); out = []
    for i in range(0, len(paths), batch):
        out.append(model(tf.stack([one(p) for p in paths[i:i + batch]]), training=False).numpy().astype("float64"))
    p = np.concatenate(out); return p / p.sum(1, keepdims=True)

def metrics_for(np, df, cluster=None, seed=42):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    yt = df["true"].map(CLASSES.index).values; yp = df["pred"].map(CLASSES.index).values; conf = df["confidence"].values
    present = sorted(set(yt))
    acc = accuracy_score(yt, yp); bal = balanced_accuracy_score(yt, yp); mf1 = f1_score(yt, yp, labels=present, average="macro", zero_division=0)
    rng = np.random.default_rng(seed); accs, f1s = [], []
    if cluster is None: units = [np.array([i]) for i in range(len(yt))]
    else:
        g = df[cluster].values; units = [np.where(g == u)[0] for u in sorted(set(g))]
    for _ in range(N_BOOT):
        idx = np.concatenate([units[j] for j in rng.integers(0, len(units), len(units))])
        accs.append((yt[idx] == yp[idx]).mean()); f1s.append(f1_score(yt[idx], yp[idx], labels=present, average="macro", zero_division=0))
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=list(range(len(CLASSES))), zero_division=0)
    ok = yt == yp
    return dict(n=int(len(yt)), n_units=int(len(units)), bootstrap=("group (cluster) bootstrap" if cluster else "image bootstrap") + f", {N_BOOT} resamples, seed {seed}",
                accuracy=float(acc), accuracy_ci95=[float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
                balanced_accuracy=float(bal), macro_f1=float(mf1), macro_f1_ci95=[float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
                macro_over="true classes present (%d)" % len(present),
                per_class={c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i])) for i, c in enumerate(CLASSES)},
                confusion_matrix=confusion_matrix(yt, yp, labels=list(range(len(CLASSES)))).tolist(),
                mean_conf_correct=float(conf[ok].mean()) if ok.any() else None, mean_conf_wrong=float(conf[~ok].mean()) if (~ok).any() else None)

def plot_cm(np, cm, title, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cm = np.array(cm); fig, ax = plt.subplots(figsize=(9, 8)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()

def eval_sets(run, tag, model, sets):
    """sets: name -> (DataFrame with path,true,+extra cols, cluster col or None). Writes predictions_<tag>_<name>.csv, cm PNG, returns metrics."""
    import numpy as np, tensorflow as tf
    out = {}
    for name, (df, cluster) in sets.items():
        pf = f"{run}/predictions_{tag}_{name}.csv"
        if SMOKE: df = df.groupby("true", group_keys=False).head(2).reset_index(drop=True)
        t0 = time.time(); pr = predict(tf, np, model, list(df["abs_path"]))
        df = df.copy(); df["pred"] = [CLASSES[i] for i in pr.argmax(1)]; df["confidence"] = pr.max(1)
        for i, c in enumerate(CLASSES): df[f"p_{c}"] = pr[:, i]
        df.drop(columns=["abs_path"]).to_csv(pf + ".tmp", index=False); os.replace(pf + ".tmp", pf)
        m = metrics_for(np, df, cluster)
        if "source" in df and df["source"].nunique() > 1:
            m["accuracy_by_source"] = {s: dict(n=int(len(g)), accuracy=float((g["true"] == g["pred"]).mean())) for s, g in df.groupby("source")}
        plot_cm(np, m["confusion_matrix"], f"{tag} | {name} | n={m['n']} | acc {m['accuracy']:.3f}", f"{run}/cm_{tag}_{name}.png")
        out[name] = m; log(f"{tag} {name}: n={m['n']} acc {m['accuracy']:.4f} {m['accuracy_ci95']} macroF1 {m['macro_f1']:.4f} ({time.time()-t0:.0f}s)")
    return out

def holdout_sets(pd):
    H = pd.read_csv(f"{PROJ}/data_merged/merged_v1/holdout_external.csv", dtype=str)
    H["source"] = H["source"].map({"dermnet": "DermNet", "royprotity": "Roy & Protity", "fitzpatrick": "Fitzpatrick", "mendeley": "Mendeley"})
    sets = {}
    for cert in ("certain", "uncertain"):
        h = H[H.certainty == cert].reset_index(drop=True)
        a = pd.DataFrame(dict(file=h["path"], true=h["class"], source=h["source"], md5=h["md5"], abs_path=PROJ + "/" + h["path"]))
        b = a.copy(); b["file"] = f"data_merged/originals_v1/processed_224/holdout_external/{cert}/" + h["class"] + "/" + h["filename"]
        b["abs_path"] = PROJ + "/" + b["file"]
        sets[f"holdout_{cert}_A_stretch"] = (a, None); sets[f"holdout_{cert}_pad"] = (b, None)
    for _, (d, _) in sets.items(): assert all(os.path.exists(p) for p in d["abs_path"])
    return sets

# ------------------------------------------------------------------ step: eval_new
def step_eval_new(run):
    import numpy as np, pandas as pd, tensorflow as tf
    cfg = json.load(open(f"{run}/config.json")); model, _ = build_model(tf, cfg); model.load_weights(f"{run}/best_model.weights.h5")
    S = pd.read_csv(f"{OV}/selection_originals.csv", dtype=str)
    sets = {}
    for sp in ("test", "val"):
        s = S[S.split_801010 == sp].reset_index(drop=True)
        d = pd.DataFrame(dict(file=f"data_merged/originals_v1/processed_224/{sp}/" + s["class"] + "/" + s["chosen_file"], true=s["class"],
                              source=s["source"], group_id=s["group_id"], flag=s["flag"]))
        d["abs_path"] = PROJ + "/" + d["file"]; sets[f"originals_{sp}"] = (d, None)
    test_groups = set(S[S.split_801010 == "test"].group_id); other = set(S[S.split_801010 != "test"].group_id)
    M = pd.read_csv(f"{PROJ}/data_merged/merged_v1/manifest.csv", dtype=str)
    c = M[M.group_id.isin(test_groups) & (M.source == "kaggle")].reset_index(drop=True)
    assert not set(c.group_id) & other
    d = pd.DataFrame(dict(file=c["path"], true=c["class"], source=c["source"], group_id=c["group_id"])); d["abs_path"] = PROJ + "/" + d["file"]
    sets["robustness_test_copies"] = (d, "group_id")
    sets.update(holdout_sets(pd))
    res = eval_sets(run, "new", model, sets)
    wjson(f"{run}/metrics_new.json", res)

# ------------------------------------------------------------------ step: eval_old (old model on the same holdout)
def step_eval_old(run):
    import numpy as np, pandas as pd, tensorflow as tf
    sys.dont_write_bytecode = True; sys.path.insert(0, f"{PROJ}/scripts/scin_test"); import vgg16_model as V
    model, names, size, w = V.load_trained_model(OLD_RUN); assert names == CLASSES
    log("old model weights:", w)
    res = eval_sets(run, "old", model, holdout_sets(pd))
    # cross-check with the earlier external evaluation (TF 2.20, Variant A) on the same images
    prev = f"{PROJ}/experiments/external_evaluation/results/vgg16_external_20261202_115037/predictions_variantA.csv"
    if os.path.exists(prev):
        P = pd.read_csv(prev, dtype=str); key = "md5" if "md5" in P else None
        cur = pd.concat([pd.read_csv(f"{run}/predictions_old_holdout_{c}_A_stretch.csv", dtype=str) for c in ("certain", "uncertain")])
        if key is None:
            P["md5"] = P[[c for c in P.columns if "file" in c][0]].map(lambda f: f.split("__")[-1].split(".")[0][:10]); cur["md5"] = cur["md5"].str[:10]
        pc = [c for c in P.columns if c in ("pred", "predicted", "pred_class")]
        if pc:
            mg = cur.merge(P[["md5", pc[0]]].drop_duplicates("md5"), on="md5", how="inner")
            res["crosscheck_previous_variantA"] = dict(matched=int(len(mg)), same_prediction=float((mg["pred"] == mg[pc[0]]).mean()) if len(mg) else None)
            log("cross-check with previous external run:", res["crosscheck_previous_variantA"])
    wjson(f"{run}/metrics_old.json", res)

# ------------------------------------------------------------------ step: summary
def step_summary(run):
    new = json.load(open(f"{run}/metrics_new.json")) if os.path.exists(f"{run}/metrics_new.json") else {}
    old = json.load(open(f"{run}/metrics_old.json")) if os.path.exists(f"{run}/metrics_old.json") else {}
    sel = json.load(open(f"{run}/model_selection.json")) if os.path.exists(f"{run}/model_selection.json") else {}
    hist_ok = os.path.exists(f"{run}/history.csv")
    wjson(f"{run}/metrics.json", dict(new_model=new, old_model=old, model_selection=sel))
    pc = lambda m: f"{100*m['accuracy']:.1f} ({100*m['accuracy_ci95'][0]:.1f}–{100*m['accuracy_ci95'][1]:.1f})"
    L = [f"# VGG16 on originals_v1 (split_801010) — summary", "",
         f"Run: `{run}` | same config as `results/vgg16_seed42_20261107_211549` (5+5 epochs, lr 1e-3/1e-5, batch 8, seed 42) | no bug fixes applied (see checkpoint_50.md).",
         f"Selected checkpoint: {sel.get('selected', 'n/a')} (lower val loss, as the old run)."]
    if hist_ok:
        import csv as _c; H = list(_c.DictReader(open(f"{run}/history.csv")))
        L.append(f"Epochs: {len(H)} | val acc best checkpoint {sel.get(sel.get('selected', ''), {}).get('val_acc', float('nan')):.3f} | train acc (no aug) {sel.get('train_eval_no_aug', {}).get('acc', float('nan')):.3f}.")
    L += ["", "| set | n | accuracy % (95% CI) | balanced acc % | macro-F1 % | conf correct / wrong |", "|---|---|---|---|---|---|"]
    for tag, R in (("new", new), ("old", old)):
        for k, m in R.items():
            if not isinstance(m, dict) or "accuracy" not in m: continue
            cw = f"{m['mean_conf_correct'] or 0:.2f} / {m['mean_conf_wrong'] or 0:.2f}"
            L.append(f"| {tag}: {k} | {m['n']}{' (' + str(m['n_units']) + ' groups)' if m['n_units'] != m['n'] else ''} | {pc(m)} | {100*m['balanced_accuracy']:.1f} | {100*m['macro_f1']:.1f} | {cw} |")
    L += ["", "**Comparison (accuracy %)**", "", "| model | Kaggle-style test | external certain | external uncertain |", "|---|---|---|---|",
          "| old VGG16 (published numbers) | 88.82 (v3 test, n=1753, leaked: copies of test photos in train) | 37.9 (n=272 incl. Fitzpatrick/Mendeley) | 43.8 (n=73) |"]
    g = lambda R, k: pc(R[k]) if k in R else "n/a"
    L.append(f"| old VGG16, same 163/73 holdout, Variant A | — | {g(old, 'holdout_certain_A_stretch')} | {g(old, 'holdout_uncertain_A_stretch')} |")
    L.append(f"| new VGG16 (originals), Variant A | {g(new, 'originals_test')} (n=48, no leakage) | {g(new, 'holdout_certain_A_stretch')} | {g(new, 'holdout_uncertain_A_stretch')} |")
    L.append(f"| new VGG16, pad (training preprocessing) | — | {g(new, 'holdout_certain_pad')} | {g(new, 'holdout_uncertain_pad')} |")
    for tag, R in (("new", new), ("old", old)):
        m = R.get("holdout_certain_A_stretch")
        if m and "accuracy_by_source" in m:
            L.append(f"- {tag}, certain A, by source: " + ", ".join(f"{s} {100*v['accuracy']:.1f}% (n={v['n']})" for s, v in m["accuracy_by_source"].items()))
    if "crosscheck_previous_variantA" in old: L.append(f"- Old model cross-check vs earlier external run: {old['crosscheck_previous_variantA']}")
    L += ["", "Notes: external sets differ (old 272 certain incl. Fitzpatrick/Mendeley; new holdout 163 certain = DermNet + Roy & Protity only,",
          "since Fitzpatrick/Mendeley are now in train/val/test). Old model's Kaggle number is inflated by leakage. Test/val have 48 images:",
          "wide CIs. Robustness set = Kaggle augmented copies of the 37 Kaggle test photos (group bootstrap). Macro metrics on external sets",
          "are over the true classes present. Files: metrics.json, predictions_*.csv, cm_*.png, learning_curves.png."]
    if os.path.exists(f"{run}/ERROR.md"): L += ["", "**Errors occurred: see ERROR.md.**"]
    wtext(f"{run}/summary.md", "\n".join(L) + "\n"); print("\n".join(L))

# ------------------------------------------------------------------ driver
def driver(run):
    os.makedirs(f"{run}/steps", exist_ok=True); failed = set()
    log("pipeline start", run, "SMOKE" if SMOKE else "")
    for st in STEPS:
        if os.path.exists(f"{run}/steps/{st}.done"): log(f"step {st}: already done, skipped"); continue
        if any(d in failed or not os.path.exists(f"{run}/steps/{d}.done") for d in DEPENDS.get(st, [])):
            log(f"step {st}: skipped (depends on failed step)"); failed.add(st); continue
        ok = False
        for attempt in (1, 2):
            log(f"step {st}: attempt {attempt}")
            r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), run, "step", st], env=dict(os.environ, PYTHONHASHSEED="42"))
            if r.returncode == 0: ok = True; break
            log(f"step {st}: exit code {r.returncode}")
        if ok: wtext(f"{run}/steps/{st}.done", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        else:
            failed.add(st)
            with open(f"{run}/ERROR.md", "a") as fh:
                fh.write(f"## step `{st}` failed twice ({time.strftime('%Y-%m-%d %H:%M')})\nSee train.log for the traceback.\n\n")
    wtext(f"{run}/DONE", f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; failed steps: {sorted(failed) or 'none'}\n")
    log("pipeline DONE; failed:", sorted(failed) or "none")

if __name__ == "__main__":
    run = os.path.abspath(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[2] == "step":
        try: {"train": step_train, "eval_new": step_eval_new, "eval_old": step_eval_old, "summary": step_summary}[sys.argv[3]](run)
        except Exception: traceback.print_exc(); sys.exit(1)
    else: driver(run)
