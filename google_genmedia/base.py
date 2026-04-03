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

# This is a preview version of Google GenAI custom nodes

import os
from typing import Optional

from google import genai

from .config import get_gcp_metadata
from .custom_exceptions import ConfigurationError
from .logger import get_node_logger

logger = get_node_logger(__name__)


class VertexAIClient:
    """
    A base class for initializing Vertex AI clients.
    Supports both Vertex AI (ADC) and Google AI (API key) authentication.
    """

    def __init__(
        self,
        gcp_project_id: Optional[str] = None,
        gcp_region: Optional[str] = None,
        user_agent: Optional[str] = None,
    ):
        """
        Initializes the GenAI client.

        If GOOGLE_API_KEY or GEMINI_API_KEY environment variable is set,
        uses Google AI (API key) mode. Otherwise, falls back to Vertex AI (ADC).

        Args:
            gcp_project_id: The GCP project ID. If provided, overrides metadata lookup.
            gcp_region: The GCP region. If provided, overrides metadata lookup.
            user_agent: The user agent string for the client.

        Raises:
            ConfigurationError: If using Vertex AI mode and GCP Project or region
                cannot be determined, or if client initialization fails.
        """
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        http_options = None
        if user_agent:
            http_options = genai.types.HttpOptions(headers={"user-agent": user_agent})

        if api_key:
            # Google AI mode (API key) — no project/region needed
            try:
                self.client = genai.Client(
                    api_key=api_key,
                    http_options=http_options,
                )
            except Exception as e:
                raise ConfigurationError(
                    f"Failed to initialize genai.Client with API key: {e}"
                )
            logger.info("Using Google AI (API key) authentication")
        else:
            # Vertex AI mode (ADC) — requires project/region
            self.project_id = gcp_project_id or get_gcp_metadata("project/project-id")
            if gcp_region:
                self.region = gcp_region
            else:
                zone_metadata = get_gcp_metadata("instance/zone")
                if zone_metadata:
                    try:
                        zone_name = zone_metadata.split("/")[-1]
                        self.region = "-".join(zone_name.split("-")[:-1])
                    except Exception as e:
                        logger.error(
                            f"Failed to parse region from zone metadata '{zone_metadata}': {e}"
                        )
                        self.region = None
                else:
                    self.region = None

            if not self.project_id:
                raise ConfigurationError(
                    "GCP Project is required and could not be determined."
                )
            if not self.region:
                raise ConfigurationError(
                    "GCP region is required and could not be determined."
                )

            logger.info(f"Project is {self.project_id}, region is {self.region}")

            try:
                self.client = genai.Client(
                    vertexai=True,
                    project=self.project_id,
                    location=self.region,
                    http_options=http_options,
                )
            except Exception as e:
                raise ConfigurationError(
                    f"Failed to initialize genai.Client for Vertex AI: {e}"
                )
