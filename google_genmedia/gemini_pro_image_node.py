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

# This is a preview version of Gemini 3 Pro Image custom node

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .constants import (
    GEMINI_3_PRO_IMAGE_ASPECT_RATIO,
    MAX_SEED,
    GeminiProImageModel,
)
from .custom_exceptions import APIExecutionError, APIInputError, ConfigurationError
from .gemini_pro_image_api import GeminiProImageAPI


class Gemini3ProImage:
    """
    A ComfyUI node for generating images from text prompts using the Google Imagen API.
    """

    def __init__(self) -> None:
        """
        Initializes the ImagenTextToImageNode.
        """
        pass

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, Any]]:
        """
        Defines the input types and widgets for the ComfyUI node.

        Returns:
            A dictionary specifying the required and optional input parameters.
        """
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
                    [
                        "1K",
                        "2K",
                        "4K",
                    ],
                    {"default": "1K"},
                ),
                "output_mime_type": (
                    [
                        "PNG",
                        "JPEG",
                    ],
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
    RETURN_NAMES = ("Generated Image", "response_text")

    FUNCTION = "generate_and_return_image"
    CATEGORY = "Google AI/GeminiProImage"

    def generate_and_return_image(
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
        gcp_project_id: Optional[str] = None,
        gcp_region: Optional[str] = None,
    ) -> Tuple[torch.Tensor, str]:
        try:
            gemini_pro_image_api = GeminiProImageAPI(
                project_id=gcp_project_id, region=gcp_region
            )
        except ConfigurationError as e:
            raise RuntimeError(
                f"Gemini Pro Image API Configuration Error: {e}"
            ) from e

        output_mime_type = "image/" + output_mime_type.lower()

        if aspect_ratio != "auto" and aspect_ratio not in GEMINI_3_PRO_IMAGE_ASPECT_RATIO:
            raise RuntimeError(
                f"Invalid aspect ratio: {aspect_ratio}. Valid aspect ratios are: {GEMINI_3_PRO_IMAGE_ASPECT_RATIO}."
            )

        try:
            result = gemini_pro_image_api.generate_image(
                model=model,
                aspect_ratio=aspect_ratio,
                image_size=image_size,
                output_mime_type=output_mime_type,
                prompt=prompt,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                system_instruction=system_instruction,
                output_mode=output_mode,
                image1=image1,
                image2=image2,
                image3=image3,
                image4=image4,
                image5=image5,
                image6=image6,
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
        return (batched_images_tensor, result.response_text)


NODE_CLASS_MAPPINGS = {"Gemini3ProImage": Gemini3ProImage}

NODE_DISPLAY_NAME_MAPPINGS = {"Gemini3ProImage": "Gemini 3 Pro Image (🍌)"}
