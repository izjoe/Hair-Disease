"""MobileNetV2 model for the originals pipeline (TF 2.15 / Keras 2 port of notebooks/MobileNetV2_HD.ipynb, cells 3/13/14/21).

Rebuild function + .weights.h5: build_model(tf, cfg) always rebuilds the same graph, so weights saved with save_weights() can be
loaded into a fresh build (no .keras files, which differ between Keras 3 on Colab and Keras 2 locally)."""
import os, sys
VGG_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../originals_vgg16"))
sys.path.insert(0, VGG_DIR)
from pipeline import CLASSES, PROJ  # same class order / project root as the VGG16 pipeline

COLAB_NOTEBOOK = "notebooks/MobileNetV2_HD.ipynb"
COLAB_RUN = "results/mobilenetv2_seed42_20261021_042340"

def make_config(run):
    """MobileNetV2-specific values from the Colab notebook + the VGG16 originals protocol (run-2 STRETCH / final)."""
    return dict(
        MODEL="MobileNetV2", ALPHA=1.0, BASE_WEIGHTS="imagenet", IMG_SIZE=[224, 224],
        PREPROCESS="mobilenet_v2.preprocess_input inside the model (x/127.5 - 1 -> [-1, 1]); input = raw RGB 0-255",
        AUG=dict(flip="horizontal", rotation=0.05, shift=0.1, zoom=0.1),             # = VGG16 originals pipeline (pipeline.build_model), not Colab
        HEAD="GlobalAveragePooling2D -> Dropout -> Dense(10, softmax)", DROPOUT=0.3, # Colab cell 14
        FINE_TUNE_AT=100, FINE_TUNE_FROM_LAYER="block_11_expand_relu", FREEZE_BN_IN_PHASE2=True,  # Colab cell 21
        BASE_CALLED_WITH_TRAINING_FALSE=True,
        OPTIMIZER="Adam (tf.keras.optimizers.legacy.Adam, Keras defaults beta1 0.9 / beta2 0.999 / eps 1e-7)", USE_LEGACY_ADAM=True,
        LR_P1=1e-3, LR_P2=1e-5,                                                      # Colab cell 3
        LOSS="sparse_categorical_crossentropy", CLASS_WEIGHT=None,
        RLROP=dict(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),          # Colab cell 18 (= VGG16)
        # protocol (identical to the VGG16 originals final runs)
        BATCH=8, EPOCHS_P1=50, EPOCHS_P2=50, ES_PATIENCE_P1=8, ES_PATIENCE_P2=8, ES_MONITOR="val_loss", RESTORE_BEST_WEIGHTS=True,
        CKPT_MONITOR="val_loss", PHASE2_START="best phase-1 weights (ckpt_phase1)",
        SELECTION="lower val_loss of the phase-1 and phase-2 best checkpoints",
        DATA_DIR=f"{PROJ}/data_merged/originals_v1/processed_224_stretch", PREPROCESSING="stretch", SPLIT_COLUMN="split_801010",
        CLASSES=CLASSES, COLAB_NOTEBOOK=COLAB_NOTEBOOK, COLAB_RUN=COLAB_RUN, RUN_DIR=run)

def build_model(tf, cfg):
    IMG = tuple(cfg["IMG_SIZE"]); A = cfg["AUG"]
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip(A["flip"]),
        tf.keras.layers.RandomRotation(A["rotation"]),
        tf.keras.layers.RandomTranslation(A["shift"], A["shift"]),
        tf.keras.layers.RandomZoom(A["zoom"]),
    ], name="augmentation")                              # identical layers/order/parameters to experiments/originals_vgg16/pipeline.py
    base = tf.keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights=cfg["BASE_WEIGHTS"], alpha=cfg["ALPHA"])
    base.trainable = False
    inputs = tf.keras.Input(shape=IMG + (3,))
    x = augment(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)   # = Colab Rescaling(1/127.5, offset=-1)
    x = base(x, training=False)                                  # BN always in inference mode (as Colab)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(cfg["DROPOUT"])(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs), base

def compile_model(tf, m, lr, cfg):
    opt = tf.keras.optimizers.legacy.Adam(lr) if cfg["USE_LEGACY_ADAM"] and hasattr(tf.keras.optimizers, "legacy") else tf.keras.optimizers.Adam(lr)
    m.compile(optimizer=opt, loss=cfg["LOSS"], metrics=["accuracy"])

def set_phase2(tf, base, cfg):
    """Colab cell 21: unfreeze layers with index >= FINE_TUNE_AT, BatchNorm layers stay frozen."""
    base.trainable = True
    for layer in base.layers[:cfg["FINE_TUNE_AT"]]: layer.trainable = False
    if cfg["FREEZE_BN_IN_PHASE2"]:
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
    assert base.layers[cfg["FINE_TUNE_AT"]].name == cfg["FINE_TUNE_FROM_LAYER"]
