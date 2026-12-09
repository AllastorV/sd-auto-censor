"""ComfyUI nodes for Auto-Censor — thin wrappers over the same engine the Forge tab uses.

scripts/nudenet_detect.py and scripts/censor_engine.py are pure numpy/cv2 (no gradio/webui),
so they are loaded straight from the Forge extension's scripts/ folder: one engine, two front-ends.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_SCRIPTS = Path(__file__).resolve().parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"auto_censor_{name}", _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nd = _load("nudenet_detect")
ce = _load("censor_engine")

STYLES = ["mosaic", "blur", "bar", "barsV", "barsH", "manga", "glitch", "sticker", "frosted", "static"]
SHAPES = ["auto", "rect", "ellipse"]
BG_EFFECTS = ["glitch", "grayscale", "blur", "reverse glitch", "reverse grayscale", "reverse blur", "none"]
QUICK = ["Exposed only", "All sensitive", "All"]


def _to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray((t.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8))


def _to_tensor(pil: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pil.convert("RGB")).astype(np.float32) / 255.0)


def _pick(boxes: list, quick: str) -> list:
    if quick == "Exposed only":
        return [b for b in boxes if b.get("exposed")]
    if quick == "All sensitive":
        return [b for b in boxes if b.get("sensitive")]
    return list(boxes)


class AutoCensorDetect:
    """NudeNet detection → boxes (feed into Auto Censor) + a preview with labelled frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "sensitivity": ("FLOAT", {"default": 0.22, "min": 0.05, "max": 0.6, "step": 0.01}),
            "quick_pick": (QUICK, {"default": "Exposed only"}),
        }}

    RETURN_TYPES = ("CENSOR_BOXES", "IMAGE")
    RETURN_NAMES = ("boxes", "preview")
    FUNCTION = "run"
    CATEGORY = "image/auto-censor"

    def run(self, image, sensitivity, quick_pick):
        boxes_out, previews = [], []
        for img in image:
            pil = _to_pil(img)
            boxes = _pick(nd.detect(pil, float(sensitivity)), quick_pick)
            arr = np.asarray(pil.convert("RGB")).copy()
            ce.draw_frames(arr, boxes, {"frameLabels": True})
            boxes_out.append(boxes)
            previews.append(_to_tensor(Image.fromarray(arr)))
        return (boxes_out, torch.stack(previews))


class AutoCensor:
    """Censor / stylize detected regions. Without a `boxes` input it detects on its own."""

    @classmethod
    def INPUT_TYPES(cls):
        stickers = [n for n, _ in ce.list_stickers()] or ["none"]
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (["censor", "stylize"],),
                "style": (STYLES, {"default": "mosaic"}),
                "shape": (SHAPES, {"default": "auto"}),
                "mosaic_blocks": ("INT", {"default": 10, "min": 3, "max": 40}),
                "blur_strength": ("INT", {"default": 70, "min": 10, "max": 100}),
                "glitch_intensity": ("INT", {"default": 70, "min": 10, "max": 100}),
                "glitch_seed": ("INT", {"default": 7, "min": 0, "max": 2**31 - 1}),
                "bar_count": ("INT", {"default": 9, "min": 2, "max": 24}),
                "bar_thickness": ("FLOAT", {"default": 0.55, "min": 0.1, "max": 1.0, "step": 0.05}),
                "bar_color": ("STRING", {"default": "#0a0a0a"}),
                "frost_amount": ("INT", {"default": 60, "min": 10, "max": 100}),
                "static_intensity": ("INT", {"default": 100, "min": 10, "max": 100}),
                "static_mono": ("BOOLEAN", {"default": True}),
                "static_scanlines": ("BOOLEAN", {"default": False}),
                "padding": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
                "merge_gap": ("INT", {"default": 30, "min": 0, "max": 100}),
                "stylize_effect": (BG_EFFECTS, {"default": "glitch"}),
                "stylize_intensity": ("INT", {"default": 70, "min": 0, "max": 100}),
                "sticker": (stickers,),
                "sticker_fit": (["cover", "contain", "stretch"],),
                "sticker_scale": ("INT", {"default": 100, "min": 50, "max": 200}),
                "sticker_opacity": ("INT", {"default": 100, "min": 0, "max": 100}),
                "sticker_rotation": ("INT", {"default": 0, "min": -180, "max": 180}),
                "sticker_per_box": ("BOOLEAN", {"default": True}),
                "sensitivity": ("FLOAT", {"default": 0.22, "min": 0.05, "max": 0.6, "step": 0.01}),
                "quick_pick": (QUICK, {"default": "Exposed only"}),
            },
            "optional": {
                "boxes": ("CENSOR_BOXES",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image/auto-censor"

    def run(self, image, mode, style, shape, mosaic_blocks, blur_strength, glitch_intensity, glitch_seed,
            bar_count, bar_thickness, bar_color, frost_amount, static_intensity, static_mono,
            static_scanlines, padding, merge_gap, stylize_effect, stylize_intensity, sticker,
            sticker_fit, sticker_scale, sticker_opacity, sticker_rotation, sticker_per_box,
            sensitivity, quick_pick, boxes=None, mask=None):
        sticker_path = dict(ce.list_stickers()).get(sticker)
        opts = {
            "mode": mode, "style": style, "shape": shape, "barColor": bar_color,
            "mosaicBlocks": mosaic_blocks, "blurStrength": blur_strength,
            "glitchIntensity": glitch_intensity, "glitchSeed": glitch_seed,
            "barCount": bar_count, "barThickness": bar_thickness,
            "padding": padding, "mergeGap": merge_gap,
            "bgEffect": stylize_effect, "bgIntensity": stylize_intensity,
            "frostAmount": frost_amount, "staticIntensity": static_intensity,
            "staticMono": static_mono, "staticScanlines": static_scanlines,
            "stickerPath": sticker_path, "stickerFit": sticker_fit, "stickerScale": sticker_scale,
            "stickerOpacity": sticker_opacity, "stickerRotation": sticker_rotation,
            "stickerPerBox": sticker_per_box,
        }
        outs = []
        for i, img in enumerate(image):
            pil = _to_pil(img)
            if boxes is not None:
                sel = boxes[min(i, len(boxes) - 1)]  # a single box list applies to the whole batch
            else:
                sel = _pick(nd.detect(pil, float(sensitivity)), quick_pick)
            manual = None
            if mask is not None:
                m = mask[min(i, mask.shape[0] - 1)]
                if float(m.max()) > 0.5:  # an all-zero mask means "no brush"
                    manual = Image.fromarray((m.cpu().numpy().clip(0, 1) * 255).astype(np.uint8), "L")
            outs.append(_to_tensor(ce.apply_auto_censor(pil, sel, opts, manual)))
        return (torch.stack(outs),)


NODE_CLASS_MAPPINGS = {"AutoCensorDetect": AutoCensorDetect, "AutoCensor": AutoCensor}
NODE_DISPLAY_NAME_MAPPINGS = {"AutoCensorDetect": "Auto-Censor Detect", "AutoCensor": "Auto-Censor"}
