# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Gemini 3.1 Flash Image (Nano Banana 2) custom node

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .constants import (
    GEMINI_31_FLASH_IMAGE_ASPECT_RATIO,
    GEMINI_31_FLASH_IMAGE_SIZE,
    GEMINI_31_FLASH_IMAGE_USER_AGENT,
    MAX_SEED,
    GeminiFlash2ImageModel,
)
from .custom_exceptions import APIExecutionError, APIInputError, ConfigurationError
from .gemini_flash_image_api import GeminiFlashImageAPI


class Gemini31FlashImage:
    """
    A ComfyUI node for generating images using the Gemini 3.1 Flash Image model.
    """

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
    RETURN_NAMES = ("Generated Image", "response_text", "thought_image")

    FUNCTION = "generate_and_return_image"
    CATEGORY = "Google AI/GeminiFlashImage"

    def generate_and_return_image(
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
        gcp_project_id: Optional[str] = None,
        gcp_region: Optional[str] = None,
    ) -> Tuple[torch.Tensor, str, torch.Tensor]:
        try:
            gemini_flash_image_api = GeminiFlashImageAPI(
                project_id=gcp_project_id,
                region=gcp_region,
                user_agent=GEMINI_31_FLASH_IMAGE_USER_AGENT,
            )
        except ConfigurationError as e:
            raise RuntimeError(
                f"Gemini 3.1 Flash Image API Configuration Error: {e}"
            ) from e
        if aspect_ratio != "auto" and aspect_ratio not in GEMINI_31_FLASH_IMAGE_ASPECT_RATIO:
            raise RuntimeError(
                f"Invalid aspect ratio: {aspect_ratio}. Valid aspect ratios are: {GEMINI_31_FLASH_IMAGE_ASPECT_RATIO}."
            )

        model_id = GeminiFlash2ImageModel[model].value

        try:
            result = gemini_flash_image_api.generate_image(
                model=model_id,
                aspect_ratio=aspect_ratio,
                image_size=image_size,
                prompt=prompt,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                system_instruction=system_instruction,
                output_mode=output_mode,
                thinking_level=thinking_level,
                include_thoughts=include_thoughts,
                image1=image1,
                image2=image2,
                image3=image3,
            )
        except APIInputError as e:
            raise RuntimeError(f"Image generation input error: {e}") from e
        except APIExecutionError as e:
            raise RuntimeError(f"Image generation API error: {e}") from e
        except Exception as e:
            raise RuntimeError(
                f"An unexpected error occurred during image generation: {e}"
            ) from e

        if not result.images:
            raise RuntimeError(
                "Gemini API failed to generate images or generated no valid images."
            )

        output_tensors: List[torch.Tensor] = []
        for img in result.images:
            img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np)[None,]
            output_tensors.append(img_tensor)
        batched_images_tensor = torch.cat(output_tensors, dim=0)

        # thought_image output
        if result.thought_images:
            thought_tensors: List[torch.Tensor] = []
            for img in result.thought_images:
                img = img.convert("RGB")
                img_np = np.array(img).astype(np.float32) / 255.0
                img_tensor = torch.from_numpy(img_np)[None,]
                thought_tensors.append(img_tensor)
            thought_image_tensor = torch.cat(thought_tensors, dim=0)
        else:
            thought_image_tensor = torch.zeros(1, 1, 1, 3)

        response_text = result.response_text
        if result.thought_text:
            response_text = result.thought_text + "\n---\n" + response_text

        return (batched_images_tensor, response_text, thought_image_tensor)


NODE_CLASS_MAPPINGS = {"Gemini31FlashImage": Gemini31FlashImage}

NODE_DISPLAY_NAME_MAPPINGS = {"Gemini31FlashImage": "Gemini 3.1 Flash Image (🍌🍌)"}
