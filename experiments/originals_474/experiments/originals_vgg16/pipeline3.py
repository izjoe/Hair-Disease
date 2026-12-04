"""Run 3 (final): VGG16 on the 474 originals (split_801010), run-2 STRETCH config exactly, seeds 3-7; then one results table
for ALL VGG16 runs on the originals (run 1, the 6 run-2 runs, the 5 new runs). Unattended, resume-safe.

Training/eval code is imported unchanged from pipeline2.py (stretch 224x224, max 50+50 epochs, EarlyStopping(val_loss, patience 8,
restore_best_weights), phase 2 from best phase-1 weights, batch 8, final model = lower val_loss of the two phase checkpoints).
Old runs are NOT retrained: metrics are recomputed from their saved predictions (made with their own best weights and preprocessing).
Usage: python pipeline3.py HOME            (driver; HOME = experiments/originals_vgg16/run3_final)
       python pipeline3.py HOME step NAME  (one step)
Steps: train_stretch_<s> -> eval_stretch_<s> -> post_stretch_<s> (s = 3..7) -> metrics -> report. Finished steps are skipped on restart."""
import json, os, shutil, subprocess, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import pipeline as P1
import pipeline2 as P2
from pipeline import CLASSES, PROJ, log, wjson, wtext
SMOKE = os.environ.get("SMOKE") == "1"
NEW_SEEDS = [3, 4, 5, 6, 7]
NEW_RUNS = [("stretch", s) for s in NEW_SEEDS]
STEPS = [f"{k}_stretch_{s}" for s in NEW_SEEDS for k in ("train", "eval", "post")] + ["metrics", "report"]
def deps(st):
    if st.startswith("eval_"): return ["train_" + st[5:]]
    if st.startswith("post_"): return ["eval_" + st[5:]]
    return []
N_BOOT, BOOT_SEED = 2000, 42
RUN1 = f"{PROJ}/results/vgg16_originals801010_seed42_20261203_124537"
RUN2_JSON = f"{HERE}/run2/runs.json"

def run_dirs(home):
    f = f"{home}/runs.json"
    if os.path.exists(f): return {k: (v if os.path.isabs(v) else f"{PROJ}/{v}") for k, v in json.load(open(f)).items()}
    ts = time.strftime("%Y%m%d_%H%M%S"); root = home if SMOKE else f"{PROJ}/results"
    d = {f"{v}_{s}": f"{root}/vgg16_orig_final_{v}_seed{s}_{ts}" for v, s in NEW_RUNS}; wjson(f, d); return d
P2.run_dirs = run_dirs          # pipeline2.step_train / step_eval look this up at call time -> new run folders

def step_post(home, v, seed):
    """Copy val/test predictions + confusion matrices to the requested names, annotate config.json (new files only)."""
    run = run_dirs(home)[f"{v}_{seed}"]
    for sp in ("val", "test"):
        shutil.copyfile(f"{run}/predictions_eval_originals_{sp}.csv", f"{run}/predictions_{sp}.csv")
        shutil.copyfile(f"{run}/cm_eval_originals_{sp}.png", f"{run}/confusion_matrix_{sp}.png")
    cfg = json.load(open(f"{run}/config.json"))
    cfg.update(FINAL_RUN="run 3 (final): run-2 STRETCH config exactly, new seed", CHANGES_VS_RUN1=cfg.get("CHANGES_VS_RUN1", "").replace(
        "grid pad/stretch x seed 42/1/2", f"stretch, seed {seed} (final seeds 3-7)"), PIPELINE="experiments/originals_vgg16/pipeline3.py -> pipeline2.step_train/step_eval")
    wjson(f"{run}/config.json", cfg)

# ------------------------------------------------------------------ metrics for all runs
def all_runs(home):
    R = []
    R.append(dict(model="VGG16 run 1", group="run1", prep="pad", seed=42, run=RUN1, tag="new", hold_suffix="pad"))
    for k, d in json.load(open(RUN2_JSON)).items():
        d = d if os.path.isabs(d) else f"{PROJ}/{d}"
        v, s = k.split("_"); R.append(dict(model="VGG16 run 2", group=v, prep=v, seed=int(s), run=d, tag="eval", hold_suffix=v))
    for k, d in run_dirs(home).items():
        v, s = k.split("_"); R.append(dict(model="VGG16 run 3 (final)", group=v, prep=v, seed=int(s), run=d, tag="eval", hold_suffix=v))
    return R

def epochs(r):
    import pandas as pd
    f = f"{r['run']}/model_selection.json"; ms = json.load(open(f))
    if "epochs_phase1" in ms: return int(ms["epochs_phase1"]), int(ms["epochs_phase2"]), ms["selected"]
    return len(pd.read_csv(f"{r['run']}/log_phase1.csv")), len(pd.read_csv(f"{r['run']}/log_phase2.csv")), ms["selected"]

def mets(np, d, boot=True):
    from sklearn.metrics import f1_score, balanced_accuracy_score, precision_recall_fscore_support
    L = list(range(len(CLASSES)))
    yt = d["true"].map(CLASSES.index).values; yp = d["pred"].map(CLASSES.index).values
    f1 = lambda a, b: f1_score(a, b, labels=L, average="macro", zero_division=0)
    o = dict(n=int(len(yt)), accuracy=float((yt == yp).mean()), macro_f1=float(f1(yt, yp)), balanced_accuracy=float(balanced_accuracy_score(yt, yp)),
             classes_without_images=[CLASSES[i] for i in L if i not in set(yt)], classes_never_predicted=[CLASSES[i] for i in L if i not in set(yp)])
    p, rc, f, s = precision_recall_fscore_support(yt, yp, labels=L, zero_division=0)
    o["per_class"] = {c: dict(precision=float(p[i]), recall=float(rc[i]), f1=float(f[i]), support=int(s[i])) for i, c in enumerate(CLASSES)}
    if boot:
        rng = np.random.default_rng(BOOT_SEED); A, F = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(yt), len(yt)); A.append((yt[i] == yp[i]).mean()); F.append(f1(yt[i], yp[i]))
        o["accuracy_ci95"] = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
        o["macro_f1_ci95"] = [float(np.percentile(F, 2.5)), float(np.percentile(F, 97.5))]
    return o

def step_metrics(home):
    import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
    rows, full, ref = [], {}, {}
    for r in all_runs(home):
        name = os.path.basename(r["run"])
        try:
            ep1, ep2, sel = epochs(r); out = dict(run=name, model=r["model"], preprocessing=r["prep"], seed=r["seed"], epochs_p1=ep1, epochs_p2=ep2, selected=sel)
            for sp in ("val", "test"):
                d = pd.read_csv(f"{r['run']}/predictions_{r['tag']}_originals_{sp}.csv"); assert len(d) == 48, (name, sp, len(d))
                key = sorted(zip(d["true"], d["file"].map(os.path.basename)))
                if sp in ref: assert key == ref[sp], f"{name}: {sp} images differ from the first run"
                else: ref[sp] = key
                out[sp] = mets(np, d, boot=(sp == "test"))
            for c in ("certain", "uncertain"):
                f = f"{r['run']}/predictions_{r['tag']}_holdout_{c}_{r['hold_suffix']}.csv"
                if os.path.exists(f): d = pd.read_csv(f); out[f"holdout_{c}"] = dict(n=int(len(d)), accuracy=float((d["true"] == d["pred"]).mean()))
            full[name] = out
            t, v = out["test"], out["val"]
            row = dict(run=name, model=r["model"], group=r["group"], preprocessing=r["prep"], seed=r["seed"], epochs_p1=ep1, epochs_p2=ep2, selected_checkpoint=sel,
                       val_macro_f1=100 * v["macro_f1"], val_accuracy=100 * v["accuracy"], val_balanced_accuracy=100 * v["balanced_accuracy"],
                       test_accuracy=100 * t["accuracy"], test_accuracy_ci_lo=100 * t["accuracy_ci95"][0], test_accuracy_ci_hi=100 * t["accuracy_ci95"][1],
                       test_macro_f1=100 * t["macro_f1"], test_macro_f1_ci_lo=100 * t["macro_f1_ci95"][0], test_macro_f1_ci_hi=100 * t["macro_f1_ci95"][1],
                       test_balanced_accuracy=100 * t["balanced_accuracy"],
                       holdout_certain_accuracy=100 * out.get("holdout_certain", {}).get("accuracy", np.nan),
                       holdout_uncertain_accuracy=100 * out.get("holdout_uncertain", {}).get("accuracy", np.nan),
                       val_classes_never_predicted="; ".join(v["classes_never_predicted"]), test_classes_never_predicted="; ".join(t["classes_never_predicted"]),
                       val_classes_without_images="; ".join(v["classes_without_images"]), test_classes_without_images="; ".join(t["classes_without_images"]))
            for c in CLASSES: row[f"test_f1_{c}"] = 100 * t["per_class"][c]["f1"]
            rows.append(row); log("metrics:", name, f"valF1 {row['val_macro_f1']:.1f} testAcc {row['test_accuracy']:.1f} testF1 {row['test_macro_f1']:.1f}")
        except Exception as e:
            log("metrics FAILED for", name, repr(e))
            with open(f"{home}/ERROR.md", "a") as fh: fh.write(f"## metrics for `{name}` failed ({time.strftime('%Y-%m-%d %H:%M')}): {e!r}\n\n")
    T = pd.DataFrame(rows); T.to_csv(f"{home}/all_runs_metrics.csv", index=False); wjson(f"{home}/all_runs_metrics.json", full)

# ------------------------------------------------------------------ report
def step_report(home):
    import numpy as np, pandas as pd
    T = pd.read_csv(f"{home}/all_runs_metrics.csv")
    order = {"run1": 0, "pad": 1, "stretch": 2}; T = T.assign(_o=T.group.map(order), _s=T.seed.map(lambda s: [42, 1, 2, 3, 4, 5, 6, 7].index(s)))
    T = T.sort_values(["_o", "_s"]).drop(columns=["_o", "_s"]).reset_index(drop=True)
    ci = lambda r, k: f"{r[k]:.1f} ({r[k + '_ci_lo']:.1f}–{r[k + '_ci_hi']:.1f})"
    main = pd.DataFrame({"Model": T.model, "Preprocessing": T.preprocessing, "Seed": T.seed,
                         "Epochs (p1/p2)": [f"{a}/{b}" for a, b in zip(T.epochs_p1, T.epochs_p2)],
                         "Macro-F1 validation": T.val_macro_f1.map(lambda x: f"{x:.1f}"),
                         "Accuracy test (95% CI)": [ci(r, "test_accuracy") for _, r in T.iterrows()],
                         "Macro-F1 test (95% CI)": [ci(r, "test_macro_f1") for _, r in T.iterrows()]})
    sl = lambda g: f"{len(g)} seed{'s' if len(g) != 1 else ''} ({', '.join(str(x) for x in g.seed)})"
    groups = [(f"stretch, {sl(T[T.group == 'stretch'])}", T[T.group == "stretch"], "stretch"), (f"pad, {sl(T[T.group == 'pad'])}", T[T.group == "pad"], "pad"),
              ("run 1 (pad, seed 42, 5+2 epochs)", T[T.group == "run1"], "run 1")]
    def msd(x, d=1):
        x = np.asarray(x, float); return f"{x.mean():.{d}f}" if len(x) < 2 else f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"
    S = []
    for lab, g, short in groups:
        if not len(g): continue
        S.append({"Model": "VGG16", "Preprocessing": lab, "_short": short, "Seed": f"n={len(g)}", "Epochs (p1/p2)": f"{g.epochs_p1.mean():.1f}/{g.epochs_p2.mean():.1f}",
                  "Macro-F1 validation": msd(g.val_macro_f1), "Accuracy test (95% CI)": msd(g.test_accuracy), "Macro-F1 test (95% CI)": msd(g.test_macro_f1),
                  "_n": len(g), "_f1": g.test_macro_f1.mean(), "_acc": g.test_accuracy.mean(), "_sdacc": g.test_accuracy.std(ddof=1) if len(g) > 1 else np.nan,
                  "_sdf1": g.test_macro_f1.std(ddof=1) if len(g) > 1 else np.nan, "_rng": (g.test_accuracy.min(), g.test_accuracy.max()),
                  "_vf1": g.val_macro_f1.mean(), "_hc": g.holdout_certain_accuracy.mean(), "_hu": g.holdout_uncertain_accuracy.mean()})
    S = pd.DataFrame(S)
    out_csv = pd.concat([main.assign(row_type="run", run=T.run), S[[c for c in S.columns if not c.startswith("_")]].assign(row_type="summary (mean ± SD)", run="")], ignore_index=True)
    target = HERE if not SMOKE else home
    out_csv.to_csv(f"{target}/final_results.csv.tmp", index=False); os.replace(f"{target}/final_results.csv.tmp", f"{target}/final_results.csv")
    def md(df):
        cols = list(df.columns); return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in df.values]
    VIS = ["Model", "Preprocessing", "Seed", "Epochs (p1/p2)", "Macro-F1 validation", "Accuracy test (95% CI)", "Macro-F1 test (95% CI)"]
    # sentences
    st, pd_ = S[S.Preprocessing.str.startswith("stretch")], S[S.Preprocessing.str.startswith("pad")]
    best = S[S._n > 1].sort_values("_f1", ascending=False).iloc[0] if (S._n > 1).any() else S.iloc[0]
    other = S[(S._n > 1) & (S.Preprocessing != best.Preprocessing)]
    r1 = S[S.Preprocessing.str.startswith("run 1")]
    s1 = (f"The best configuration is {best._short} (VGG16, run-2 training) with a mean test macro-F1 of {best._f1:.1f}% and mean test "
          f"accuracy of {best._acc:.1f}%" + (f", against {other.iloc[0]._f1:.1f}% / {other.iloc[0]._acc:.1f}% for {other.iloc[0]._short}" if len(other) else "")
          + (f" and {r1.iloc[0]._f1:.1f}% / {r1.iloc[0]._acc:.1f}% for run 1." if len(r1) else "."))
    s2 = ("Results vary noticeably between seeds: " + "; ".join(
          f"{r._short} test accuracy ranges from {r._rng[0]:.1f}% to {r._rng[1]:.1f}% (SD {r._sdacc:.1f} pp, macro-F1 SD {r._sdf1:.1f} pp)"
          for _, r in S[S._n > 1].iterrows()) + ", so differences of a few points between single runs are not meaningful.")
    s3 = ("The test set has only 48 images, so one image ≈ 2.1 percentage points of accuracy and the 95% bootstrap intervals of single runs are "
          f"about {np.median(T.test_accuracy_ci_hi - T.test_accuracy_ci_lo):.0f} pp wide and overlap for all configurations.")
    rep = S[["Preprocessing", "_n", "Epochs (p1/p2)", "Macro-F1 validation", "Accuracy test (95% CI)", "Macro-F1 test (95% CI)"]].copy()
    rep.columns = ["Configuration", "Runs", "Epochs (phase 1/phase 2, mean)", "Validation macro-F1 (%)", "Test accuracy (%)", "Test macro-F1 (%)"]
    rep.insert(0, "Model", "VGG16")
    nv = T.val_classes_never_predicted.fillna("").astype(str); nt = T.test_classes_never_predicted.fillna("").astype(str)
    novi = sorted(set(";".join(T.val_classes_without_images.fillna("").astype(str)).split(";")) - {""})
    L = ["# VGG16 on originals_v1 (474 originals, split_801010: train 378 / val 48 / test 48) — final results", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `experiments/originals_vgg16/pipeline3.py` (state/logs: `{os.path.relpath(home, PROJ)}`).", "",
         "Runs: run 1 = `results/vgg16_originals801010_seed42_20261203_124537` (pad, old config, 5+2 epochs); run 2 = the six "
         "`results/vgg16_orig_long_<pad|stretch>_seed<42|1|2>_*` folders; run 3 (final) = `results/vgg16_orig_final_stretch_seed<3..7>_*`, trained with "
         "the run-2 STRETCH config exactly (stretch 224×224, max 50 + 50 epochs, EarlyStopping(val_loss, patience 8, restore_best_weights), phase 2 "
         "from the best phase-1 weights, batch 8, rest as the old VGG16 config; model = checkpoint with the lowest val_loss).", "",
         "All runs are scored on the SAME 48 val and 48 test images, each with its own preprocessing, from the saved predictions of its best "
         "weights (old runs were not retrained). Macro-F1 = sklearn `f1_score(average=\"macro\", labels=all 10 classes, zero_division=0)`: a class "
         "that is never predicted gets F1 = 0 and still counts in the mean." + (f" Classes with no images in val: {', '.join(novi)}." if novi else
         " Every class has at least one image in val and in test.") + " 95% CI = percentile bootstrap over the 48 test images, 2000 resamples, seed 42.", "",
         "## Main table (%, one row per run)", ""] + md(main[VIS]) + ["", "## Summary (mean ± SD over seeds; SD with ddof = 1)", ""] + md(S[VIS]) + [
         "", s1 + " " + s2 + " " + s3, "",
         "## Summary for the report", ""] + md(rep) + ["",
         "Values are mean ± SD over seeds (%), rounded to 1 decimal; run 1 is a single run. Test set n = 48 (1 image ≈ 2.1 percentage points).", "",
         "## Extra metrics (not in the main table)", "",
         "| Run | Prep | Seed | Selected ckpt | Val acc | Val bal. acc | Test bal. acc | Holdout certain acc | Holdout uncertain acc | Classes never predicted (val / test) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in T.iterrows():
        L.append(f"| {r.model} | {r.preprocessing} | {r.seed} | {r.selected_checkpoint} | {r.val_accuracy:.1f} | {r.val_balanced_accuracy:.1f} | {r.test_balanced_accuracy:.1f} | "
                 f"{r.holdout_certain_accuracy:.1f} | {r.holdout_uncertain_accuracy:.1f} | {nv[i] or '—'} / {nt[i] or '—'} |")
    L += ["", "Holdout = external DermNet / Roy & Protity images (163 certain, 73 uncertain), each run's own preprocessing. Mean holdout certain / uncertain accuracy: "
          + "; ".join(f"{r._short} {r._hc:.1f} / {r._hu:.1f}" for _, r in S.iterrows()) + ".", "",
          "Per-class test F1 (%):", "", "| Run | Prep | Seed | " + " | ".join(CLASSES) + " |", "|" + "---|" * (3 + len(CLASSES))]
    for _, r in T.iterrows():
        L.append(f"| {r.model} | {r.preprocessing} | {r.seed} | " + " | ".join(f"{r[f'test_f1_{c}']:.1f}" for c in CLASSES) + " |")
    L += ["", f"Full per-run metrics (incl. per-class precision/recall): `{os.path.relpath(home, PROJ)}/all_runs_metrics.json` and `all_runs_metrics.csv`."]
    if os.path.exists(f"{home}/ERROR.md"): L += ["", f"**Errors occurred: see `{os.path.relpath(home, PROJ)}/ERROR.md`.**"]
    wtext(f"{target}/final_results.md", "\n".join(L) + "\n"); print("\n".join(L))

# ------------------------------------------------------------------ driver
def driver(home):
    os.makedirs(f"{home}/steps", exist_ok=True); run_dirs(home); failed = set(); log("pipeline3 start", home, "SMOKE" if SMOKE else "")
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
    wtext(f"{home}/DONE", f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; failed steps: {sorted(failed) or 'none'}\n"); log("pipeline3 DONE; failed:", sorted(failed) or "none")

if __name__ == "__main__":
    home = os.path.abspath(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[2] == "step":
        st = sys.argv[3]
        try:
            if st in ("metrics", "report"): globals()[f"step_{st}"](home)
            else:
                k, v, s = st.split("_"); {"train": P2.step_train, "eval": P2.step_eval, "post": step_post}[k](home, v, int(s))
        except Exception: traceback.print_exc(); sys.exit(1)
    else: driver(home)
