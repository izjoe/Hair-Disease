# MobileNetV2 — local originals pipeline: configuration and changes vs the Colab code

Colab source: `notebooks/MobileNetV2_HD.ipynb` (TF 2.21 / Keras 3). Saved Colab run used for cross-checks:
`results/mobilenetv2_seed42_20261021_042340/` (`config.json`, `final_model.keras` → `config.json` inside the zip).
Local code: `model_mnv2.py` (model, rebuild function) and `pipeline_mnv2.py` (train / eval / metrics / report driver), TF 2.15 + tensorflow-metal (Keras 2).

## Step 1 — configuration

| Item | Colab value (source) | Local value |
|---|---|---|
| Input size | 224×224×3 — found in notebook cell 3 (`IMG_SIZE`) | 224×224×3 (unchanged) |
| Preprocessing | `Rescaling(1/127.5, offset=-1)` inside the model, raw 0–255 input — found in cell 14 | `mobilenet_v2.preprocess_input` inside the model (same formula x/127.5 − 1 → [−1, 1]); raw RGB 0–255 input. Images: `originals_v1/processed_224_stretch/` |
| Augmentation | RandomFlip("horizontal"), RandomRotation(0.05), RandomZoom(0.1), RandomContrast(0.1) inside the model — found in cells 3 + 13 (Keras-3 defaults: fill_mode reflect, contrast value_range (0, 255); confirmed in `final_model.keras` config) | **VGG16 augmentation, copied exactly from `experiments/originals_vgg16/pipeline.py`**: RandomFlip("horizontal"), RandomRotation(0.05), RandomTranslation(0.1, 0.1), RandomZoom(0.1) — no RandomContrast (all reflect fill; verified identical layer configs) |
| Base weights | `imagenet` — found in cell 14 | `imagenet` |
| alpha | not set in code → default 1.0 — found in `final_model.keras` (base name `mobilenetv2_1.00_224`) | 1.0 |
| Frozen layers (phase 1) | whole backbone (`base.trainable = False`), base called with `training=False` — found in cell 14 | same |
| Unfrozen in fine-tuning | `base.layers[100:]` (`FINE_TUNE_AT = 100`, first layer `block_11_expand_relu`), all BatchNorm layers stay frozen → 36 trainable backbone layers — found in cells 3 + 21; confirmed in `final_model.keras` | same (Keras 2.15 MobileNetV2 has the same 154 layers in the same order; only the input layer is named `input_1` instead of `input_layer`). Asserted in code |
| Head | GlobalAveragePooling2D → Dropout(0.3) → Dense(10, softmax) — found in cell 14 | same |
| Optimizer | `tf.keras.optimizers.Adam(lr)` (Keras 3 Adam, defaults) — found in cell 14 | `tf.keras.optimizers.legacy.Adam(lr)` (same defaults) |
| Learning rates | phase 1 1e-3, phase 2 1e-5 — found in cell 3 | same |
| Epochs | phase 1 max 10, phase 2 max 25 — found in cell 3 | **max 50 + 50** (VGG16 originals protocol) |
| Callbacks | EarlyStopping(val_loss, patience 4 / 6, restore_best_weights), ReduceLROnPlateau(val_loss, 0.5, patience 2, min_lr 1e-7), ModelCheckpoint(val_loss, best only, `.keras`), CSVLogger — found in cells 3 + 18 | EarlyStopping(val_loss, **patience 8 / 8**, restore_best_weights), same ReduceLROnPlateau, ModelCheckpoint(val_loss, best only, **weights only `.weights.h5`**), CSVLogger, + per-epoch resume checkpoint |
| Phase-2 start | weights in memory after phase 1 (EarlyStopping-restored best) — found in cells 22/49 | **explicitly loads the best phase-1 checkpoint** (protocol) |
| Model selection | lower val_loss of the two phase checkpoints — found in cell 24 | same |
| Loss | sparse_categorical_crossentropy — found in cell 14 | same |
| Class weights | none — found in cells 43/49 (no `class_weight`) | none |
| Batch size | 32 — found in cell 3 | **8** (protocol) |
| Seed | 42 — found in cell 3 (`tf.keras.utils.set_random_seed`) | **42, 1, 2, 3, 4, 5, 6, 7** (protocol) |
| Data | `dataset_224_v3` (Kaggle, leaked splits) — found in cell 3 | **originals_v1, split_801010 (378 / 48 / 48), stretch**, + external holdout (163 certain / 73 uncertain) |

## Differences from the Colab code, and why

1. **Data**: originals_v1 split_801010 with stretch preprocessing instead of `dataset_224_v3` — the task is to compare with the VGG16 originals runs on exactly the same images.
2. **Augmentation = VGG16 augmentation** (flip horizontal, rotation 0.05, translation 0.1, zoom 0.1; Colab's RandomContrast(0.1) removed, translation added) — decided by the user on 2026-12-04 so that the only differences between VGG16 and MobileNetV2 are the architecture and the model-specific training settings (learning rates, unfrozen layers, head, ReduceLROnPlateau — the last is in fact identical in both). The smoke test (2026-12-04) ran with the Colab augmentation; the change only affects the augmentation Sequential, whose layer configs were then checked against the VGG16 model (identical).
3. **Batch 8, max 50 + 50 epochs, EarlyStopping patience 8 in both phases, phase 2 explicitly from the best phase-1 checkpoint, seeds 42/1/2/3–7** — VGG16 originals protocol (run 2 / final), so the two models differ only in the model.
4. **`preprocess_input` instead of `Rescaling(1/127.5, offset=-1)`** — requested pattern (same as VGG16); numerically identical (checked in the smoke test).
5. **Keras 3 → Keras 2 port**: `tf.keras.optimizers.legacy.Adam` (the new Keras-2 Adam is slow on Apple-silicon / tensorflow-metal; same as the VGG16 local runs); checkpoints as `save_weights` `.weights.h5` + `build_model()` rebuild instead of full `.keras` models (`.keras` files are not portable between Keras 3 and Keras 2). No layer-name changes were needed except the automatically named input layer.
6. **Resume support**: last-epoch weights + EarlyStopping / ReduceLROnPlateau / ModelCheckpoint state saved after every epoch (`train_state.json`), so an interrupted run continues. Adam moment estimates restart from zero after an interruption (only matters if a run is interrupted).
7. **Evaluation** replaced by the VGG16 originals evaluation (same functions): predictions on val / test / Kaggle augmented copies of the test photos / external holdout (stretch, plus pad as "other preprocessing"), confusion matrices, image bootstrap 2000 resamples seed 42 (Colab: 1000 resamples), macro-F1 over all 10 classes with `zero_division=0`. Colab-only diagnostics (pHash leakage check, sample grids, confident-error grids, AUC, kappa) are not reproduced.
8. Final dense layer has `dtype="float32"` (as in the VGG16 local model; no effect without mixed precision).
