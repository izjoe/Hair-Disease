"""MobileNetV2 on the 474 originals (originals_v1, split_801010: train 378 / val 48 / test 48), STRETCH 224x224, seeds 42,1,2,3..7.
Mirrors experiments/originals_vgg16/pipeline2.py + pipeline3.py (run-2 STRETCH protocol / final results); only the model differs
(model_mnv2.py, from notebooks/MobileNetV2_HD.ipynb). Unattended, resume-safe.

Usage: python pipeline_mnv2.py HOME             driver (HOME = experiments/originals_mobilenetv2/runs_final); finished steps are skipped
       python pipeline_mnv2.py HOME step NAME   one step
Steps: train_<s> -> eval_<s> -> post_<s> (s in SEEDS) -> metrics -> report
Env MNV2_SMOKE=1: smoke test (1 epoch per phase, full real data, seed 42 only, run folder inside HOME, extra model checks).
Training resume: weights + callback state saved after every epoch (last_epoch.weights.h5, train_state.json)."""
import json, os, shutil, subprocess, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import model_mnv2 as M                       # also puts experiments/originals_vgg16 on sys.path
import pipeline as P1                         # VGG16 pipeline: model-agnostic eval / metric / plot helpers
from pipeline import CLASSES, PROJ, OV, log, wjson, wtext
SMOKE = os.environ.get("MNV2_SMOKE") == "1"
SEEDS = [42] if SMOKE else [42, 1, 2, 3, 4, 5, 6, 7]
STRETCH = f"{OV}/processed_224_stretch"; PAD = f"{OV}/processed_224"
STEPS = [f"{k}_{s}" for s in SEEDS for k in ("train", "eval", "post")] + (["checks"] if SMOKE else []) + ["metrics", "report"]
def deps(st):
    if st.startswith("eval_"): return ["train_" + st[5:]]
    if st.startswith(("post_", "checks")): return ["eval_" + (st[5:] if st.startswith("post_") else "42")]
    return []
VGG_METRICS = f"{PROJ}/experiments/originals_vgg16/run3_final/all_runs_metrics.csv"

def run_dirs(home):
    f = f"{home}/runs.json"
    if os.path.exists(f): return {k: (v if os.path.isabs(v) else f"{PROJ}/{v}") for k, v in json.load(open(f)).items()}
    ts = time.strftime("%Y%m%d_%H%M%S"); root = home if SMOKE else f"{PROJ}/results"
    d = {str(s): f"{root}/mobilenetv2_orig_stretch_seed{s}_{ts}" for s in SEEDS}; wjson(f, d); return d

# ------------------------------------------------------------------ train (= pipeline2.step_train, model from model_mnv2)
def step_train(home, seed):
    import numpy as np, pandas as pd, random
    import tensorflow as tf
    run = run_dirs(home)[str(seed)]; os.makedirs(run, exist_ok=True)
    cfg = M.make_config(run); cfg.update(SEED=seed, SMOKE=SMOKE)
    if SMOKE: cfg.update(EPOCHS_P1=1, EPOCHS_P2=1)
    wjson(f"{run}/config.json", cfg); SEED = seed
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    def load_split(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(f"{cfg['DATA_DIR']}/{split}", image_size=(224, 224), batch_size=cfg["BATCH"],
                                                           label_mode="int", shuffle=shuffle, seed=SEED)
    train_raw, val_raw = load_split("train", True), load_split("val", False)
    assert train_raw.class_names == val_raw.class_names == CLASSES
    train_ds, val_ds = train_raw.prefetch(tf.data.AUTOTUNE), val_raw.prefetch(tf.data.AUTOTUNE)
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
            log(f"[mnv2 s{seed}] phase {self.ph} epoch {epoch + 1}", {k: round(float(x), 4) if k != "lr" else float(x) for k, x in (logs or {}).items()})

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
    model, base = M.build_model(tf, cfg)
    if not state["phase1_done"]:
        M.compile_model(tf, model, cfg["LR_P1"], cfg)
        log(f"[mnv2 s{seed}] PHASE 1 lr {cfg['LR_P1']}"); run_phase(1, model, cfg["EPOCHS_P1"], cfg["ES_PATIENCE_P1"])
        state["phase1_done"] = True; wjson(ST, state)
    if not state["phase2_done"]:
        model.load_weights(f"{run}/ckpt_phase1.weights.h5")      # phase 2 starts from the BEST phase-1 weights
        M.set_phase2(tf, base, cfg); M.compile_model(tf, model, cfg["LR_P2"], cfg)
        n_tr = int(sum(np.prod(w.shape) for w in model.trainable_weights))
        log(f"[mnv2 s{seed}] PHASE 2 from best phase-1 weights, layers >= {cfg['FINE_TUNE_AT']} ({cfg['FINE_TUNE_FROM_LAYER']}) unfrozen, BN frozen, "
            f"lr {cfg['LR_P2']}, trainable params {n_tr:,}")
        run_phase(2, model, cfg["EPOCHS_P2"], cfg["ES_PATIENCE_P2"])
        state["phase2_done"] = True; wjson(ST, state)
    d1 = pd.read_csv(f"{run}/log_phase1.csv").assign(phase=1); d2 = pd.read_csv(f"{run}/log_phase2.csv").assign(phase=2)
    hist = pd.concat([d1, d2], ignore_index=True); hist.to_csv(f"{run}/history.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for a, k, t in zip(ax[:2], ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(hist[k].values, label="train (aug + dropout on)"); a.plot(hist["val_" + k].values, label="val (48 images)")
        a.axvline(len(d1) - 0.5, color="gray", ls="--", label="start fine-tuning"); a.set_title(f"{t} — MobileNetV2 stretch, seed {seed}"); a.set_xlabel("epoch"); a.legend()
    ax[2].semilogy(hist["lr"].values); ax[2].axvline(len(d1) - 0.5, color="gray", ls="--"); ax[2].set_title("learning rate"); ax[2].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(f"{run}/learning_curves.png", dpi=130); plt.close()
    res = {}
    for name in ("phase1", "phase2"):
        m, _ = M.build_model(tf, cfg); m.load_weights(f"{run}/ckpt_{name}.weights.h5"); M.compile_model(tf, m, cfg["LR_P1"], cfg)
        l, a = m.evaluate(val_ds, verbose=0); res[name] = dict(val_loss=float(l), val_acc=float(a))
    best = min(res, key=lambda k: res[k]["val_loss"])
    m, _ = M.build_model(tf, cfg); m.load_weights(f"{run}/ckpt_{best}.weights.h5"); M.compile_model(tf, m, cfg["LR_P1"], cfg)
    m.save_weights(f"{run}/best_model.weights.h5")
    tl, ta = m.evaluate(load_split("train", False).prefetch(tf.data.AUTOTUNE), verbose=0)
    info = dict(selected=best, **res, train_eval_no_aug=dict(loss=float(tl), acc=float(ta)), epochs_phase1=len(d1), epochs_phase2=len(d2),
                best_epoch_overall=int(hist["val_loss"].idxmin()) + 1, train_time_min=dict(phase1=state["time_s"]["1"] / 60, phase2=state["time_s"]["2"] / 60))
    wjson(f"{run}/model_selection.json", info); log(f"[mnv2 s{seed}] done:", info)

# ------------------------------------------------------------------ eval (= pipeline2.step_eval for v = stretch)
def step_eval(home, seed):
    import numpy as np, pandas as pd, tensorflow as tf
    run = run_dirs(home)[str(seed)]; cfg = json.load(open(f"{run}/config.json"))
    model, _ = M.build_model(tf, cfg); model.load_weights(f"{run}/best_model.weights.h5")
    S = pd.read_csv(f"{OV}/selection_originals.csv", dtype=str); sets = {}
    for sp in ("test", "val"):
        s = S[S.split_801010 == sp].reset_index(drop=True)
        d = pd.DataFrame(dict(file=s["chosen_file"], true=s["class"], source=s["source"], group_id=s["group_id"]))
        d["abs_path"] = STRETCH + f"/{sp}/" + s["class"] + "/" + s["chosen_file"]; sets[f"originals_{sp}"] = (d, None)
    tg = set(S[S.split_801010 == "test"].group_id); other = set(S[S.split_801010 != "test"].group_id)
    Mf = pd.read_csv(f"{PROJ}/data_merged/merged_v1/manifest.csv", dtype=str)
    c = Mf[Mf.group_id.isin(tg) & (Mf.source == "kaggle")].reset_index(drop=True); assert not set(c.group_id) & other
    d = pd.DataFrame(dict(file=c["filename"], true=c["class"], source=c["source"], group_id=c["group_id"]))
    d["abs_path"] = STRETCH + "/robustness/" + c["class"] + "/" + c["filename"]; sets["robustness_test_copies"] = (d, "group_id")
    HF = f"{PROJ}/data_merged/merged_v1/holdout_external.csv"   # not in the public repo (image list of unlicensed sources)
    H = pd.read_csv(HF, dtype=str) if os.path.exists(HF) else pd.DataFrame(columns=["filename", "class", "source", "certainty"])
    if not os.path.exists(HF): log("eval: holdout_external.csv not found -> holdout sets skipped")
    H["source"] = H["source"].map({"dermnet": "DermNet", "royprotity": "Roy & Protity", "fitzpatrick": "Fitzpatrick", "mendeley": "Mendeley"})
    for cert in ("certain", "uncertain"):
        h = H[H.certainty == cert].reset_index(drop=True)
        if not len(h): continue
        for pv, D in (("stretch", STRETCH), ("pad", PAD)):
            d = pd.DataFrame(dict(file=h["filename"], true=h["class"], source=h["source"]))
            d["abs_path"] = D + f"/holdout_external/{cert}/" + h["class"] + "/" + h["filename"]
            sets[f"holdout_{cert}_{pv}" + ("" if pv == "stretch" else "_otherprep")] = (d, None)
    if os.environ.get("HAIR_EVAL_AVAILABLE_ONLY") == "1":   # opt-in: skip sets whose images are not available (e.g. holdout, not redistributed)
        for k in [k for k, (d, _) in sets.items() if not all(os.path.exists(p) for p in d["abs_path"])]: log("eval: skipping", k, "(input files missing)"); del sets[k]
    for _, (d, _) in sets.items(): assert all(os.path.exists(p) for p in d["abs_path"]), "missing input files"
    res = P1.eval_sets(run, "eval", model, sets)
    wjson(f"{run}/metrics.json", res)

def step_post(home, seed):
    run = run_dirs(home)[str(seed)]
    for sp in ("val", "test"):
        shutil.copyfile(f"{run}/predictions_eval_originals_{sp}.csv", f"{run}/predictions_{sp}.csv")
        shutil.copyfile(f"{run}/cm_eval_originals_{sp}.png", f"{run}/confusion_matrix_{sp}.png")

# ------------------------------------------------------------------ smoke-test checks
def step_checks(home):
    import numpy as np, pandas as pd, tensorflow as tf
    run = run_dirs(home)["42"]; cfg = json.load(open(f"{run}/config.json")); out = {}
    model, base = M.build_model(tf, cfg); model.load_weights(f"{run}/best_model.weights.h5")
    names = [l.name for l in model.layers]; out["model_layers"] = names
    i_base = names.index(base.name); pre = tf.keras.Model(model.input, model.layers[i_base - 1].output)   # output of preprocess_input
    S = pd.read_csv(f"{OV}/selection_originals.csv", dtype=str); s = S[S.split_801010 == "test"].head(16)
    x = tf.stack([tf.cast(tf.io.decode_jpeg(tf.io.read_file(f"{STRETCH}/test/{c}/{f}"), channels=3), tf.float32) for c, f in zip(s["class"], s["chosen_file"])])
    out["input_range"] = [float(tf.reduce_min(x)), float(tf.reduce_max(x))]
    p = pre(x, training=False).numpy(); out["preprocessed_range"] = [float(p.min()), float(p.max())]
    out["preprocess_equals_x/127.5-1"] = bool(np.allclose(p, x.numpy() / 127.5 - 1, atol=1e-5))
    aug = model.get_layer("augmentation")
    out["aug_identity_at_inference"] = bool(np.array_equal(aug(x, training=False).numpy(), x.numpy()))
    out["aug_changes_input_in_training"] = bool(not np.allclose(aug(x, training=True).numpy(), x.numpy()))
    y1, y2 = model(x, training=False).numpy(), model(x, training=False).numpy()
    out["inference_deterministic"] = bool(np.array_equal(y1, y2)); out["output_shape"] = list(y1.shape)
    out["softmax_sums_to_1"] = bool(np.allclose(y1.sum(1), 1, atol=1e-4))
    pv = pd.read_csv(f"{run}/predictions_val.csv"); pt = pd.read_csv(f"{run}/predictions_test.csv")
    out["prediction_columns"] = [c for c in pt.columns if c.startswith("p_")]
    out["prediction_class_order_ok"] = out["prediction_columns"] == [f"p_{c}" for c in CLASSES]
    out["argmax_matches_pred"] = bool((pt[[f"p_{c}" for c in CLASSES]].values.argmax(1) == pt["pred"].map(CLASSES.index).values).all())
    out["n_val_test"] = [len(pv), len(pt)]
    bm, _ = M.build_model(tf, cfg); M.set_phase2(tf, _, cfg)
    out["phase2_trainable_layers_in_base"] = sum(l.trainable for l in _.layers)
    out["phase2_trainable_params"] = int(sum(np.prod(w.shape) for w in bm.trainable_weights))
    out["files_in_run"] = sorted(os.listdir(run)); wjson(f"{home}/smoke_checks.json", out); log("checks:", json.dumps({k: v for k, v in out.items() if k != "files_in_run"}))
    assert out["prediction_class_order_ok"] and out["aug_identity_at_inference"] and out["inference_deterministic"]
    assert -1.0001 <= out["preprocessed_range"][0] and out["preprocessed_range"][1] <= 1.0001

# ------------------------------------------------------------------ metrics + report (same definitions as VGG16 final_results)
def step_metrics(home):
    import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
    import pipeline3 as P3                                  # VGG16 final metric function (labels = all 10 classes, zero_division=0)
    rows, full = [], {}; ref = None
    for s, run in run_dirs(home).items():
        name = os.path.basename(run)
        try:
            ms = json.load(open(f"{run}/model_selection.json")); out = dict(run=name, seed=int(s), epochs_p1=ms["epochs_phase1"], epochs_p2=ms["epochs_phase2"], selected=ms["selected"])
            for sp in ("val", "test"):
                d = pd.read_csv(f"{run}/predictions_{sp}.csv"); assert len(d) == 48, (name, sp, len(d)); out[sp] = P3.mets(np, d, boot=(sp == "test"))
            for c in ("certain", "uncertain"):
                hp = f"{run}/predictions_eval_holdout_{c}_stretch.csv"
                d = pd.read_csv(hp) if os.path.exists(hp) else None
                out[f"holdout_{c}"] = dict(n=len(d), accuracy=float((d["true"] == d["pred"]).mean())) if d is not None else dict(n=0, accuracy=float("nan"))
            full[name] = out; t, v = out["test"], out["val"]
            row = dict(run=name, model="MobileNetV2", group="stretch", preprocessing="stretch", seed=int(s), epochs_p1=out["epochs_p1"], epochs_p2=out["epochs_p2"],
                       selected_checkpoint=out["selected"], val_macro_f1=100 * v["macro_f1"], val_accuracy=100 * v["accuracy"], val_balanced_accuracy=100 * v["balanced_accuracy"],
                       test_accuracy=100 * t["accuracy"], test_accuracy_ci_lo=100 * t["accuracy_ci95"][0], test_accuracy_ci_hi=100 * t["accuracy_ci95"][1],
                       test_macro_f1=100 * t["macro_f1"], test_macro_f1_ci_lo=100 * t["macro_f1_ci95"][0], test_macro_f1_ci_hi=100 * t["macro_f1_ci95"][1],
                       test_balanced_accuracy=100 * t["balanced_accuracy"], holdout_certain_accuracy=100 * out["holdout_certain"]["accuracy"],
                       holdout_uncertain_accuracy=100 * out["holdout_uncertain"]["accuracy"],
                       val_classes_never_predicted="; ".join(v["classes_never_predicted"]), test_classes_never_predicted="; ".join(t["classes_never_predicted"]))
            for c in CLASSES: row[f"test_f1_{c}"] = 100 * t["per_class"][c]["f1"]
            rows.append(row); log("metrics:", name, f"valF1 {row['val_macro_f1']:.1f} testAcc {row['test_accuracy']:.1f} testF1 {row['test_macro_f1']:.1f}")
        except Exception as e:
            log("metrics FAILED for", name, repr(e))
            with open(f"{home}/ERROR.md", "a") as fh: fh.write(f"## metrics for `{name}` failed ({time.strftime('%Y-%m-%d %H:%M')}): {e!r}\n\n")
    pd.DataFrame(rows).to_csv(f"{home}/all_runs_metrics.csv", index=False); wjson(f"{home}/all_runs_metrics.json", full)

def step_report(home):
    import numpy as np, pandas as pd
    T = pd.read_csv(f"{home}/all_runs_metrics.csv"); T = T.assign(_s=T.seed.map([42, 1, 2, 3, 4, 5, 6, 7].index)).sort_values("_s").drop(columns="_s").reset_index(drop=True)
    ci = lambda r, k: f"{r[k]:.1f} ({r[k + '_ci_lo']:.1f}–{r[k + '_ci_hi']:.1f})"
    msd = lambda x: f"{np.mean(x):.1f}" if len(x) < 2 else f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"
    VIS = ["Model", "Preprocessing", "Seed", "Epochs (p1/p2)", "Macro-F1 validation", "Accuracy test (95% CI)", "Macro-F1 test (95% CI)"]
    main = pd.DataFrame({"Model": "MobileNetV2", "Preprocessing": "stretch", "Seed": T.seed, "Epochs (p1/p2)": [f"{a}/{b}" for a, b in zip(T.epochs_p1, T.epochs_p2)],
                         "Macro-F1 validation": T.val_macro_f1.map(lambda x: f"{x:.1f}"), "Accuracy test (95% CI)": [ci(r, "test_accuracy") for _, r in T.iterrows()],
                         "Macro-F1 test (95% CI)": [ci(r, "test_macro_f1") for _, r in T.iterrows()]})
    seeds = ", ".join(str(s) for s in T.seed)
    summ = pd.DataFrame([{"Model": "MobileNetV2", "Preprocessing": f"stretch, {len(T)} seeds ({seeds})", "Seed": f"n={len(T)}",
                          "Epochs (p1/p2)": f"{T.epochs_p1.mean():.1f}/{T.epochs_p2.mean():.1f}", "Macro-F1 validation": msd(T.val_macro_f1),
                          "Accuracy test (95% CI)": msd(T.test_accuracy), "Macro-F1 test (95% CI)": msd(T.test_macro_f1)}])
    def md(df): return ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in df.values]
    # combined VGG16 vs MobileNetV2 (stretch, all seeds of each)
    comb = []; V = pd.read_csv(VGG_METRICS) if os.path.exists(VGG_METRICS) else None
    for lab, G in (("VGG16", V[V.group == "stretch"] if V is not None else None), ("MobileNetV2", T)):
        if G is None or not len(G): comb.append({"Model": lab, "Preprocessing": "stretch", "Seeds": "n/a"}); continue
        comb.append({"Model": lab, "Preprocessing": "stretch", "Seeds": f"{len(G)} ({', '.join(str(s) for s in G.seed)})",
                     "Epochs (p1/p2)": f"{G.epochs_p1.mean():.1f}/{G.epochs_p2.mean():.1f}", "Macro-F1 validation": msd(G.val_macro_f1),
                     "Accuracy test": msd(G.test_accuracy), "Macro-F1 test": msd(G.test_macro_f1),
                     "Holdout certain accuracy": msd(G.holdout_certain_accuracy), "Holdout uncertain accuracy": msd(G.holdout_uncertain_accuracy)})
    C = pd.DataFrame(comb).fillna("")
    target = HERE if not SMOKE else home
    out_csv = pd.concat([main.assign(row_type="run", run=T.run), summ.assign(row_type="summary (mean ± SD)", run="")], ignore_index=True)
    out_csv.to_csv(f"{target}/final_results.csv", index=False); C.to_csv(f"{target}/final_results_vgg16_vs_mobilenetv2.csv", index=False)
    L = ["# MobileNetV2 on originals_v1 (474 originals, split_801010: train 378 / val 48 / test 48) — final results", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `experiments/originals_mobilenetv2/pipeline_mnv2.py` (state/logs: `{os.path.relpath(home, PROJ)}`).", "",
         "Protocol identical to the VGG16 final runs (`experiments/originals_vgg16/final_results.md`): stretch 224×224, max 50 + 50 epochs, "
         "EarlyStopping(val_loss, patience 8, restore_best_weights), phase 2 from the best phase-1 weights, batch 8, model = checkpoint with the lowest "
         "val_loss. MobileNetV2 settings from `notebooks/MobileNetV2_HD.ipynb` (alpha 1.0, GAP → Dropout 0.3 → Dense 10, Adam 1e-3 / 1e-5, layers ≥ 100 "
         "unfrozen in phase 2 with BatchNorm frozen); see `CONFIG_AND_CHANGES.md`.", "",
         "Macro-F1 = sklearn `f1_score(average=\"macro\", labels=all 10 classes, zero_division=0)` (a class never predicted counts as F1 = 0). "
         "95% CI = percentile bootstrap over the 48 test images, 2000 resamples, seed 42.", "",
         "## Main table (%, one row per run)", ""] + md(main[VIS]) + ["", "## Summary (mean ± SD over seeds; SD with ddof = 1)", ""] + md(summ[VIS]) + [
         "", "## VGG16 vs MobileNetV2 (stretch; mean ± SD over seeds, %)", ""] + md(C) + ["",
         "Holdout = external DermNet / Roy & Protity images (163 certain, 73 uncertain), stretch preprocessing. Test set n = 48 (1 image ≈ 2.1 percentage points).", "",
         "## Extra metrics", "", "| Seed | Selected ckpt | Val acc | Val bal. acc | Test bal. acc | Holdout certain acc | Holdout uncertain acc | Classes never predicted (val / test) |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        L.append(f"| {r.seed} | {r.selected_checkpoint} | {r.val_accuracy:.1f} | {r.val_balanced_accuracy:.1f} | {r.test_balanced_accuracy:.1f} | {r.holdout_certain_accuracy:.1f} | "
                 f"{r.holdout_uncertain_accuracy:.1f} | {r.val_classes_never_predicted if isinstance(r.val_classes_never_predicted, str) else '—'} / "
                 f"{r.test_classes_never_predicted if isinstance(r.test_classes_never_predicted, str) else '—'} |")
    L += ["", "Per-class test F1 (%):", "", "| Seed | " + " | ".join(CLASSES) + " |", "|" + "---|" * (1 + len(CLASSES))]
    for _, r in T.iterrows(): L.append(f"| {r.seed} | " + " | ".join(f"{r[f'test_f1_{c}']:.1f}" for c in CLASSES) + " |")
    if os.path.exists(f"{home}/ERROR.md"): L += ["", f"**Errors occurred: see `{os.path.relpath(home, PROJ)}/ERROR.md`.**"]
    wtext(f"{target}/final_results.md", "\n".join(L) + "\n"); print("\n".join(L))

# ------------------------------------------------------------------ driver
def driver(home):
    os.makedirs(f"{home}/steps", exist_ok=True); run_dirs(home); failed = set(); log("pipeline_mnv2 start", home, "SMOKE" if SMOKE else "")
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
    wtext(f"{home}/DONE", f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; failed steps: {sorted(failed) or 'none'}\n"); log("pipeline_mnv2 DONE; failed:", sorted(failed) or "none")

if __name__ == "__main__":
    home = os.path.abspath(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[2] == "step":
        st = sys.argv[3]
        try:
            if st in ("metrics", "report", "checks"): globals()[f"step_{st}"](home)
            else:
                k, s = st.split("_"); {"train": step_train, "eval": step_eval, "post": step_post}[k](home, int(s))
        except Exception: traceback.print_exc(); sys.exit(1)
    else: driver(home)
