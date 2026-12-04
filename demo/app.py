import argparse
import csv
import math
import os
from functools import lru_cache
from pathlib import Path

ZERO_GPU = os.getenv("SPACES_ZERO_GPU") == "1"
if ZERO_GPU:
    import spaces

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torch import nn
from torchvision import models
from torchvision.transforms import functional as TF


ARCHITECTURES = {
    "EfficientNet-B2": (
        models.efficientnet_b2, models.EfficientNet_B2_Weights.IMAGENET1K_V1,
        "classifier.1", "features.8", "efficientnet_b2",
    ),
    "ResNet152": (
        models.resnet152, models.ResNet152_Weights.IMAGENET1K_V2,
        "fc", "layer4", "resnet152",
    ),
    "Inception V3": (
        models.inception_v3, models.Inception_V3_Weights.IMAGENET1K_V1,
        "fc", "Mixed_7c", "inception_v3",
    ),
    "DenseNet169": (
        models.densenet169, models.DenseNet169_Weights.IMAGENET1K_V1,
        "classifier", "features.denseblock4", "densenet169",
    ),
    "ResNet50": (
        models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2,
        "fc", "layer4", "resnet50",
    ),
}


@lru_cache(maxsize=3)
def load_checkpoint(name, path, modified):
    """Load the Kaggle state dict on CPU without downloading ImageNet weights."""
    build, weights, head_name, layer_name, _ = ARCHITECTURES[name]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    options = {"aux_logits": False, "init_weights": False} if name == "Inception V3" else {}
    model = build(weights=None, **options)
    parent_path, _, attribute = head_name.rpartition(".")
    parent = model.get_submodule(parent_path)
    head = getattr(parent, attribute)
    setattr(parent, attribute, nn.Linear(head.in_features, len(classes)))
    model.load_state_dict(checkpoint["model"], strict=True)
    if name == "Inception V3":
        # The pretrained torchvision constructor enables this during training.
        model.transform_input = True
    return model.eval().requires_grad_(False), classes, model.get_submodule(layer_name), weights.transforms()


def classify(image, model, layer, transform):
    captured = []
    hook = layer.register_forward_hook(lambda _layer, _args, output: captured.append(output))
    try:
        with torch.enable_grad():
            batch = transform(image).unsqueeze(0).to(next(model.parameters()).device).requires_grad_(True)
            logits = model(batch)
            index = logits.argmax(dim=1).item()
            activation = captured[0]
            gradient, = torch.autograd.grad(logits[0, index], activation)
            cam = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=batch.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0].detach()
            scale = cam.max() - cam.min()
            cam = (cam - cam.min()) / scale if scale > 0 else torch.zeros_like(cam)
    finally:
        hook.remove()
    return logits[0].detach().softmax(0).tolist(), cam.cpu().numpy()


def overlay(image, cam, transform):
    # Match torchvision's resize and center crop before mapping back to the preview.
    resized = TF.resize(image, transform.resize_size, interpolation=transform.interpolation)
    crop_height, crop_width = cam.shape
    left = round((resized.width - crop_width) / 2)
    top = round((resized.height - crop_height) / 2)
    mask = Image.new("L", resized.size)
    mask.paste(Image.fromarray((cam * 165).astype(np.uint8)), (left, top))
    preview = image.copy()
    preview.thumbnail((1200, 1200))
    mask = mask.resize(preview.size, Image.Resampling.BILINEAR)
    highlighted = Image.composite(Image.new("RGB", preview.size, "#ff513f"), preview, mask)
    # The contour threshold is relative to this image's normalized Grad-CAM.
    region = mask.point(lambda value: 255 if value >= 115 else 0).getbbox()
    if region:
        x0, y0, x1, y1 = region
        ImageDraw.Draw(highlighted).rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffd166", width=3)
    return highlighted


def build_demo(checkpoint_dir):
    available = [
        name for name, (*_, slug) in ARCHITECTURES.items()
        if (checkpoint_dir / slug / "checkpoint.pt").is_file()
    ]
    validation = {}
    comparison_path = checkpoint_dir / "comparison.csv"
    if comparison_path.is_file():
        with comparison_path.open(newline="") as comparison:
            for row in csv.DictReader(comparison):
                try:
                    score = float(row["validation_macro_f1"])
                    if math.isfinite(score):
                        validation[row["model"]] = score
                except (KeyError, TypeError, ValueError):
                    continue
    default = max(
        available,
        key=lambda name: (validation.get(ARCHITECTURES[name][-1], -1), name == "ResNet50"),
        default=None,
    )

    gpu_models = {}
    if ZERO_GPU:
        for name in available:
            slug = ARCHITECTURES[name][-1]
            path = checkpoint_dir / slug / "checkpoint.pt"
            model_bundle = load_checkpoint(name, path, path.stat().st_mtime_ns)
            model_bundle[0].to("cuda")
            gpu_models[name] = model_bundle

    def predict(upload, name):
        if upload is None:
            return None, None, None, "Hãy tải lên một ảnh."
        if name not in available:
            return None, None, None, "Chưa có checkpoint để phân loại."
        slug = ARCHITECTURES[name][-1]
        path = checkpoint_dir / slug / "checkpoint.pt"
        if not path.is_file():
            return None, None, None, f"Thiếu checkpoint cho {name}. Cần đặt tệp tại {path}."
        try:
            bundle = gpu_models[name] if ZERO_GPU else load_checkpoint(name, path, path.stat().st_mtime_ns)
            model, classes, layer, transform = bundle
        except (RuntimeError, OSError, KeyError, ValueError) as error:
            return None, None, None, f"Checkpoint không tương thích với {name}: {error}"
        image = ImageOps.exif_transpose(upload).convert("RGB")
        scores, cam = classify(image, model, layer, transform)
        size = cam.shape[0]
        analyzed = TF.center_crop(TF.resize(image, transform.resize_size, interpolation=transform.interpolation), [size, size])
        heatmap = overlay(image, cam, transform)
        return analyzed, heatmap, dict(zip(classes, scores)), (
            f"Đầu vào mô hình {size} × {size}. Màu đỏ và khung vàng biểu thị vùng chú ý Grad-CAM."
        )

    if ZERO_GPU:
        predict = spaces.GPU(duration=30)(predict)

    with gr.Blocks(title="Phân tích ảnh da đầu") as demo:
        gr.Markdown("# Phân tích ảnh da đầu\nDemo nghiên cứu phân loại ảnh và giải thích dự đoán.")
        with gr.Row():
            with gr.Column():
                upload = gr.Image(type="pil", sources=["upload"], label="Ảnh tải lên")
                name = gr.Dropdown(available, value=default, label="Mô hình")
                submit = gr.Button("Phân tích ảnh", variant="primary")
            with gr.Column():
                scores = gr.Label(num_top_classes=3, label="Ba lớp có điểm cao nhất")
                status = gr.Textbox(label="Trạng thái", interactive=False)
        with gr.Row():
            analyzed = gr.Image(label="Vùng ảnh đưa vào mô hình", interactive=False)
            heatmap = gr.Image(label="Vùng chú ý Grad-CAM", interactive=False)
        submit.click(predict, [upload, name], [analyzed, heatmap, scores, status], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path(__file__).resolve().parent / "checkpoints"
    )
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio URL")
    args = parser.parse_args()
    if not any(
        (args.checkpoints / slug / "checkpoint.pt").is_file()
        for *_, slug in ARCHITECTURES.values()
    ):
        parser.error(f"No trained checkpoints found in {args.checkpoints}")
    build_demo(args.checkpoints).launch(share=args.share)
