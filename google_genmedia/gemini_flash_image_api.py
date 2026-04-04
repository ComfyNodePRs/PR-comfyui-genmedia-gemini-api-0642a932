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

# This is a preview version of Gemini 2.5 Flash Image custom node

from io import BytesIO
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from google import genai
from google.api_core import exceptions as api_core_exceptions
from google.genai import types
from PIL import Image

from . import utils
from .base import VertexAIClient
from .constants import (
    GEMINI_25_FLASH_IMAGE_MAX_OUTPUT_TOKEN,
    GEMINI_25_FLASH_IMAGE_USER_AGENT,
    GeminiFlashImageModel,
)
from .custom_exceptions import ConfigurationError
from .logger import get_node_logger
from .retry import api_error_retry

logger = get_node_logger(__name__)


@dataclass
class GeminiFlashImageResult:
    """Result from Gemini Flash Image generation."""

    images: List[Image.Image] = field(default_factory=list)
    response_text: str = ""
    thought_images: List[Image.Image] = field(default_factory=list)
    thought_text: str = ""


class GeminiFlashImageAPI(VertexAIClient):
    """
    A class to interact with the Gemini Flash Image Preview model.
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        region: Optional[str] = None,
        user_agent: str = GEMINI_25_FLASH_IMAGE_USER_AGENT,
    ):
        """Initializes the Gemini Flash Image client.
        Args:
            project_id (Optional[str], optional): The GCP project ID. If not provided, it will be inferred from the environment. Defaults to None.
            region (Optional[str], optional): The GCP region. If not provided, it will be inferred from the environment. Defaults to None.
            user_agent (str, optional): The user agent string. Defaults to GEMINI_25_FLASH_IMAGE_USER_AGENT.
        Raises:
            ConfigurationError: If client initialization fails.
        """
        super().__init__(
            gcp_project_id=project_id,
            gcp_region=region,
            user_agent=user_agent,
        )

    @api_error_retry
    def generate_image(
        self,
        model: str,
        aspect_ratio: str,
        prompt: str,
        temperature: float,
        top_p: float,
        top_k: int,
        system_instruction: str,
        output_mode: str = "IMAGE+TEXT",
        image_size: Optional[str] = None,
        thinking_level: Optional[str] = None,
        include_thoughts: bool = False,
        image1: Optional[torch.Tensor] = None,
        image2: Optional[torch.Tensor] = None,
        image3: Optional[torch.Tensor] = None,
    ) -> GeminiFlashImageResult:
        """Generates an image using the Gemini Flash Image model.

        Args:
            model: The name of the Gemini model to use. default: gemini-2.5-flash-image-preview
            aspect_ratio: The desired aspect ratio of the output image.
            prompt: The text prompt for image generation.
            temperature: Controls randomness in token generation.
            top_p: The cumulative probability of tokens to consider for sampling.
            top_k: The number of highest probability tokens to consider for sampling.
            hate_speech_threshold: Safety threshold for hate speech.
            harassment_threshold: Safety threshold for harassment.
            sexually_explicit_threshold: Safety threshold for sexually explicit
              content.
            dangerous_content_threshold: Safety threshold for dangerous content.
            system_instruction: System-level instructions for the model.
            image1: An optional primary input image tensor for image-to-image tasks.
            image2: An optional second input image tensor. Defaults to None.
            image3: An optional third input image tensor. Defaults to None.

        Returns:
            A GeminiFlashImageResult containing generated images, response text,
            thought images, and thought text.

        Raises:
            APIInputError: If input parameters are invalid.
            APIExecutionError: If the API call fails due to quota, permissions, or server issues.
        """
        try:
            model = GeminiFlashImageModel[model]
        except KeyError:
            pass  # Accept model ID string directly (e.g., from Gemini 3.1 Flash)

        if output_mode == "IMAGE":
            response_modalities = ["IMAGE"]
        else:
            response_modalities = ["TEXT", "IMAGE"]

        generate_content_config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_output_tokens=GEMINI_25_FLASH_IMAGE_MAX_OUTPUT_TOKEN,
            response_modalities=response_modalities,
            image_config=types.ImageConfig(
                **({"aspect_ratio": aspect_ratio} if aspect_ratio and aspect_ratio != "auto" else {}),
                **({"image_size": image_size} if image_size else {}),
            ),
            system_instruction=system_instruction,
            **({"thinking_config": types.ThinkingConfig(
                thinking_level=thinking_level,
                include_thoughts=include_thoughts,
            )} if thinking_level else {}),
        )

        contents = [types.Part.from_text(text=prompt)]

        for i, image_tensor in enumerate([image1, image2, image3]):
            if image_tensor is not None:
                for j in range(image_tensor.shape[0]):
                    single_image = image_tensor[j].unsqueeze(0)
                    image_bytes = utils.tensor_to_pil_to_bytes(single_image)
                    contents.append(
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png")
                    )
                    logger.info(f"Appended image {i+1}, part {j+1} to contents.")

        response = self.client.models.generate_content(
            model=model, contents=contents, config=generate_content_config
        )

        result = GeminiFlashImageResult()

        for part in response.candidates[0].content.parts:
            is_thought = getattr(part, "thought", False)
            if is_thought:
                if part.text is not None:
                    result.thought_text += part.text + "\n"
                    logger.info(f"thought text: {part.text[:100]}...")
                elif part.inline_data is not None:
                    image = Image.open(BytesIO(part.inline_data.data))
                    result.thought_images.append(image)
            else:
                if part.text is not None:
                    result.response_text += part.text
                    logger.info(f"response text: {part.text}")
                elif part.inline_data is not None:
                    image = Image.open(BytesIO(part.inline_data.data))
                    result.images.append(image)

        return result
