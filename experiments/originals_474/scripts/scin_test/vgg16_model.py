"""Rebuild the trained VGG16 (weights-only checkpoint) exactly as in notebooks/VGG16_HD_local.ipynb.

Copied from the notebook:
  - Cell 13 (augmentation Sequential, name="augmentation")
  - Cell 14 build_model()
Values come from the run's config.json. Preprocessing (vgg16.preprocess_input) is INSIDE the model:
feed raw RGB float32 pixels in 0-255, 224x224. Augmentation is inactive with training=False.
"""
import json, os
import numpy as np
import tensorflow as tf

RUN_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "results/vgg16_seed42_20261107_211549")


def load_trained_model(run_dir=RUN_DIR):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    class_names = json.load(open(os.path.join(run_dir, "class_names.json")))
    IMG_SIZE = tuple(cfg["IMG_SIZE"]); AUG = cfg["AUG"]; PREPROCESS = cfg["PREPROCESS"]
    DENSE_UNITS = cfg["DENSE_UNITS"]; DROPOUT = cfg["DROPOUT"]; NUM_CLASSES = len(class_names)
    assert PREPROCESS == "imagenet_vgg", PREPROCESS

    # ---- Cell 13 (copied) ----
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip(AUG["flip"]),
        tf.keras.layers.RandomRotation(AUG["rotation"]),
        tf.keras.layers.RandomTranslation(AUG["shift"], AUG["shift"]),
        tf.keras.layers.RandomZoom(AUG["zoom"]),
    ], name="augmentation")

    # ---- Cell 14 build_model (copied) ----
    def build_model():
        base = tf.keras.applications.VGG16(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
        base.trainable = False
        inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
        x = augment(inputs)
        if PREPROCESS == "imagenet_vgg":
            x = tf.keras.applications.vgg16.preprocess_input(x)
        else:
            x = tf.keras.layers.Rescaling(1 / 255.0)(x)
        if PREPROCESS == "imagenet_torch":
            x = tf.keras.layers.Normalization(mean=[0.485, 0.456, 0.406],
                                              variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2])(x)
        x = base(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(DENSE_UNITS, activation="relu")(x)
        x = tf.keras.layers.Dropout(DROPOUT)(x)
        outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
        return tf.keras.Model(inputs, outputs), base

    model, _ = build_model()
    w = os.path.join(run_dir, "final_model.weights.h5")
    if not os.path.exists(w):
        w = os.path.join(run_dir, "ckpt_phase2.weights.h5")
    model.load_weights(w)
    return model, class_names, IMG_SIZE, w


def load_image(path, img_size=(224, 224)):
    """Same as image_dataset_from_directory(image_size=...): decode RGB, bilinear resize
    (no aspect-ratio crop), float32 in 0-255. NO /255, NO preprocess_input (both inside the model)."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size, method="bilinear")
    return tf.cast(img, tf.float32)


def predict_paths(model, paths, img_size=(224, 224), batch=8):
    out = []
    for i in range(0, len(paths), batch):
        x = tf.stack([load_image(p, img_size) for p in paths[i:i + batch]])
        out.append(model(x, training=False).numpy().astype("float64"))
    p = np.concatenate(out)
    return p / p.sum(axis=1, keepdims=True)
