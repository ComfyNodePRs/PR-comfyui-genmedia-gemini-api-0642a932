# Placeholder image nodes for Nano Banana series.
# Generates local placeholder images with parameter info overlay
# using PIL — no API calls required.

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .constants import (
    GEMINI_25_FLASH_IMAGE_ASPECT_RATIO,
    GEMINI_31_FLASH_IMAGE_ASPECT_RATIO,
    GEMINI_31_FLASH_IMAGE_SIZE,
    GEMINI_3_PRO_IMAGE_ASPECT_RATIO,
    MAX_SEED,
    GeminiFlashImageModel,
    GeminiFlash2ImageModel,
    GeminiProImageModel,
)

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

_SIZE_MAP = {"512": 512, "1K": 1024, "2K": 2048, "4K": 4096}

_BG_COLOR = (45, 45, 45)        # #2D2D2D
_BORDER_COLOR = (255, 215, 0)   # #FFD700
_TEXT_COLOR = (224, 224, 224)    # #E0E0E0
_HATCH_COLOR = (60, 60, 60)     # subtle crosshatch
_HEADER_COLOR = (255, 215, 0)   # gold header
_BORDER_WIDTH = 4
_HATCH_SPACING = 24


def _get_font(size: int = 16) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def compute_pixel_size(aspect_ratio: str, image_size: str = "1K") -> Tuple[int, int]:
    """Convert aspect_ratio + image_size to (width, height) in pixels."""
    long_edge = _SIZE_MAP.get(image_size, 1024)

    if aspect_ratio == "auto":
        aspect_ratio = "1:1"

    w_ratio, h_ratio = map(int, aspect_ratio.split(":"))

    if w_ratio >= h_ratio:
        width = long_edge
        height = int(long_edge * h_ratio / w_ratio)
    else:
        height = long_edge
        width = int(long_edge * w_ratio / h_ratio)

    # round to multiple of 8
    width = max(8, (width // 8) * 8)
    height = max(8, (height // 8) * 8)
    return width, height


def _draw_crosshatch(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    """Draw subtle diagonal crosshatch pattern."""
    for offset in range(-max(width, height), max(width, height), _HATCH_SPACING):
        draw.line([(offset, 0), (offset + height, height)], fill=_HATCH_COLOR, width=1)


def _wrap_text(text: str, max_chars: int) -> list:
    """Wrap text to fit within max_chars per line."""
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        lines.append(current)
    return lines


def generate_placeholder_image(
    node_label: str,
    width: int,
    height: int,
    params: dict,
) -> Image.Image:
    """Generate a placeholder PIL image with parameter info overlay."""
    img = Image.new("RGB", (width, height), _BG_COLOR)
    draw = ImageDraw.Draw(img)

    # crosshatch
    _draw_crosshatch(draw, width, height)

    # border
    for i in range(_BORDER_WIDTH):
        draw.rectangle([i, i, width - 1 - i, height - 1 - i], outline=_BORDER_COLOR)

    # adaptive font size based on image dimensions
    min_dim = min(width, height)
    header_size = max(12, min(32, min_dim // 8))
    body_size = max(10, min(20, min_dim // 12))
    footer_size = max(10, min(18, min_dim // 10))

    header_font = _get_font(header_size)
    body_font = _get_font(body_size)
    footer_font = _get_font(footer_size)

    margin = _BORDER_WIDTH + 8
    y = margin

    # header
    draw.text((margin, y), node_label, fill=_HEADER_COLOR, font=header_font)
    y += header_size + 8

    # separator line
    draw.line([(margin, y), (width - margin, y)], fill=_BORDER_COLOR, width=1)
    y += 6

    # parameter lines
    max_chars = max(20, (width - margin * 2) // (body_size * 6 // 10))
    prompt_text = params.pop("prompt", "")
    system_instruction = params.pop("system_instruction", "")

    for key, value in params.items():
        line = f"{key}: {value}"
        draw.text((margin, y), line, fill=_TEXT_COLOR, font=body_font)
        y += body_size + 4
        if y > height - margin - footer_size - body_size * 4:
            break

    # prompt (wrapped, max 3 lines)
    if prompt_text and y < height - margin - footer_size - body_size * 2:
        y += 4
        draw.text((margin, y), "prompt:", fill=_HEADER_COLOR, font=body_font)
        y += body_size + 2
        prompt_lines = _wrap_text(prompt_text, max_chars)[:3]
        if len(prompt_lines) == 3 and len(_wrap_text(prompt_text, max_chars)) > 3:
            prompt_lines[2] = prompt_lines[2][:max_chars - 3] + "..."
        for line in prompt_lines:
            if y > height - margin - footer_size - body_size:
                break
            draw.text((margin, y), line, fill=_TEXT_COLOR, font=body_font)
            y += body_size + 2

    # system_instruction (truncated)
    if system_instruction and y < height - margin - footer_size - body_size:
        y += 4
        si_display = system_instruction[:40] + ("..." if len(system_instruction) > 40 else "")
        draw.text((margin, y), f"system: {si_display}", fill=_TEXT_COLOR, font=body_font)
        y += body_size + 4

    # footer: size info
    size_text = f"{width} x {height} px"
    bbox = draw.textbbox((0, 0), size_text, font=footer_font)
    text_w = bbox[2] - bbox[0]
    draw.text(
        (width - margin - text_w, height - margin - footer_size),
        size_text,
        fill=_HEADER_COLOR,
        font=footer_font,
    )

    return img


def _pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    """Convert PIL Image to ComfyUI IMAGE tensor (1, H, W, C) float32 [0,1]."""
    img = pil_image.convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np)[None,]


def _build_param_summary(params: dict, width: int, height: int) -> str:
    """Build human-readable parameter summary string."""
    lines = [f"size: {width}x{height}"]
    for key, value in params.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Placeholder: Gemini 2.5 Flash Image
# ---------------------------------------------------------------------------

class Placeholder25FlashImage:

    def __init__(self) -> None:
        pass

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "required": {
                "model": (
                    [model.name for model in GeminiFlashImageModel],
                    {"default": GeminiFlashImageModel.GEMINI_25_FLASH_IMAGE.name},
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A vivid landscape painting of a futuristic city",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_SEED,
                        "control_after_generate": True,
                    },
                ),
                "aspect_ratio": (
                    GEMINI_25_FLASH_IMAGE_ASPECT_RATIO,
                    {"default": "auto"},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_p": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_k": ("INT", {"default": 32, "min": 1, "max": 64}),
                "output_mode": (
                    ["IMAGE+TEXT", "IMAGE"],
                    {"default": "IMAGE+TEXT"},
                ),
            },
            "optional": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "system_instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "Optional system instruction for the model",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("Placeholder Image", "param_summary")

    FUNCTION = "generate_placeholder"
    CATEGORY = "Google AI/Placeholder"

    def generate_placeholder(
        self,
        model: str,
        prompt: str,
        seed: int,
        aspect_ratio: str,
        temperature: float,
        top_p: float,
        top_k: int,
        output_mode: str = "IMAGE+TEXT",
        image1: Optional[torch.Tensor] = None,
        image2: Optional[torch.Tensor] = None,
        image3: Optional[torch.Tensor] = None,
        system_instruction: str = "",
    ) -> Tuple[torch.Tensor, str]:
        width, height = compute_pixel_size(aspect_ratio)

        params = {
            "model": model,
            "aspect_ratio": aspect_ratio,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "output_mode": output_mode,
            "prompt": prompt,
            "system_instruction": system_instruction,
        }

        pil_img = generate_placeholder_image(
            node_label="Placeholder: 2.5 Flash",
            width=width,
            height=height,
            params=dict(params),
        )
        summary = _build_param_summary(params, width, height)
        return (_pil_to_tensor(pil_img), summary)


# ---------------------------------------------------------------------------
# Placeholder: Gemini 3.1 Flash Image
# ---------------------------------------------------------------------------

class Placeholder31FlashImage:

    def __init__(self) -> None:
        pass

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "required": {
                "model": (
                    [model.name for model in GeminiFlash2ImageModel],
                    {"default": GeminiFlash2ImageModel.GEMINI_31_FLASH_IMAGE.name},
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A vivid landscape painting of a futuristic city",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_SEED,
                        "control_after_generate": True,
                    },
                ),
                "aspect_ratio": (
                    GEMINI_31_FLASH_IMAGE_ASPECT_RATIO,
                    {"default": "auto"},
                ),
                "image_size": (
                    GEMINI_31_FLASH_IMAGE_SIZE,
                    {"default": "1K"},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_p": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_k": ("INT", {"default": 32, "min": 1, "max": 64}),
                "output_mode": (
                    ["IMAGE+TEXT", "IMAGE"],
                    {"default": "IMAGE+TEXT"},
                ),
            },
            "optional": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "thinking_level": (
                    ["minimal", "High"],
                    {"default": "minimal"},
                ),
                "include_thoughts": (
                    "BOOLEAN",
                    {"default": False},
                ),
                "system_instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "Optional system instruction for the model",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("Placeholder Image", "param_summary", "thought_image")

    FUNCTION = "generate_placeholder"
    CATEGORY = "Google AI/Placeholder"

    def generate_placeholder(
        self,
        model: str,
        prompt: str,
        seed: int,
        aspect_ratio: str,
        image_size: str,
        temperature: float,
        top_p: float,
        top_k: int,
        output_mode: str = "IMAGE+TEXT",
        thinking_level: str = "minimal",
        include_thoughts: bool = False,
        image1: Optional[torch.Tensor] = None,
        image2: Optional[torch.Tensor] = None,
        image3: Optional[torch.Tensor] = None,
        system_instruction: str = "",
    ) -> Tuple[torch.Tensor, str, torch.Tensor]:
        width, height = compute_pixel_size(aspect_ratio, image_size)

        params = {
            "model": model,
            "aspect_ratio": aspect_ratio,
            "image_size": image_size,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "output_mode": output_mode,
            "thinking_level": thinking_level,
            "prompt": prompt,
            "system_instruction": system_instruction,
        }

        pil_img = generate_placeholder_image(
            node_label="Placeholder: 3.1 Flash",
            width=width,
            height=height,
            params=dict(params),
        )
        summary = _build_param_summary(params, width, height)
        thought_image = torch.zeros(1, 1, 1, 3)
        return (_pil_to_tensor(pil_img), summary, thought_image)


# ---------------------------------------------------------------------------
# Placeholder: Gemini 3 Pro Image
# ---------------------------------------------------------------------------

class Placeholder3ProImage:

    def __init__(self) -> None:
        pass

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, Any]]:
        return {
            "required": {
                "model": (
                    [model.name for model in GeminiProImageModel],
                    {"default": GeminiProImageModel.GEMINI_3_PRO_IMAGE.name},
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A vivid landscape painting of a futuristic city",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_SEED,
                        "control_after_generate": True,
                    },
                ),
                "aspect_ratio": (
                    GEMINI_3_PRO_IMAGE_ASPECT_RATIO,
                    {"default": "auto"},
                ),
                "image_size": (
                    ["1K", "2K", "4K"],
                    {"default": "1K"},
                ),
                "output_mime_type": (
                    ["PNG", "JPEG"],
                    {"default": "PNG"},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_p": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "top_k": ("INT", {"default": 32, "min": 1, "max": 64}),
                "output_mode": (
                    ["IMAGE+TEXT", "IMAGE"],
                    {"default": "IMAGE+TEXT"},
                ),
            },
            "optional": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),
                "image5": ("IMAGE",),
                "image6": ("IMAGE",),
                "system_instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "Optional system instruction for the model",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("Placeholder Image", "param_summary")

    FUNCTION = "generate_placeholder"
    CATEGORY = "Google AI/Placeholder"

    def generate_placeholder(
        self,
        model: str,
        prompt: str,
        seed: int,
        aspect_ratio: str,
        image_size: str,
        output_mime_type: str,
        temperature: float,
        top_p: float,
        top_k: int,
        output_mode: str = "IMAGE+TEXT",
        image1: Optional[torch.Tensor] = None,
        image2: Optional[torch.Tensor] = None,
        image3: Optional[torch.Tensor] = None,
        image4: Optional[torch.Tensor] = None,
        image5: Optional[torch.Tensor] = None,
        image6: Optional[torch.Tensor] = None,
        system_instruction: str = "",
    ) -> Tuple[torch.Tensor, str]:
        width, height = compute_pixel_size(aspect_ratio, image_size)

        params = {
            "model": model,
            "aspect_ratio": aspect_ratio,
            "image_size": image_size,
            "output_mime_type": output_mime_type,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "output_mode": output_mode,
            "prompt": prompt,
            "system_instruction": system_instruction,
        }

        pil_img = generate_placeholder_image(
            node_label="Placeholder: 3 Pro",
            width=width,
            height=height,
            params=dict(params),
        )
        summary = _build_param_summary(params, width, height)
        return (_pil_to_tensor(pil_img), summary)


# ---------------------------------------------------------------------------
# Node registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "Placeholder25FlashImage": Placeholder25FlashImage,
    "Placeholder31FlashImage": Placeholder31FlashImage,
    "Placeholder3ProImage": Placeholder3ProImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Placeholder25FlashImage": "Placeholder: Gemini 2.5 Flash Image (\U0001f9ea)",
    "Placeholder31FlashImage": "Placeholder: Gemini 3.1 Flash Image (\U0001f9ea)",
    "Placeholder3ProImage": "Placeholder: Gemini 3 Pro Image (\U0001f9ea)",
}
