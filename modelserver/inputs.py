"""Job input, validated the same way the old worker did (predict/image/predict.py)."""

import os
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SIZE_LIST = range(256, 1537, 8)
SD_SCHEDULER_CHOICES = [
    "K_LMS",
    "PNDM",
    "DDIM",
    "K_EULER",
    "K_EULER_ANCESTRAL",
    "HEUN",
    "DPM++_2M",
    "DPM++_2S",
    "DEIS",
    "UNI_PC",
    "DDPM",
]
PROCESS_TYPES = ["generate", "upscale", "generate_and_upscale"]
EXTENSIONS = ["png", "jpeg", "webp"]
DEFAULT_MODEL = "Stable Diffusion 3"


def _choice(value, choices):
    if value not in choices:
        raise ValueError(f'"{value}" is not in the list of choices')
    return value


class PredictInput(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    num_outputs: int = Field(default=1, ge=1, le=10)
    init_image_url: Optional[str] = None
    mask_image_url: Optional[str] = None
    prompt_strength: Optional[float] = Field(default=None, ge=0, le=1)
    num_inference_steps: int = Field(default=30, ge=1, le=500)
    guidance_scale: float = Field(default=7.5, ge=1, le=20)
    model: str = DEFAULT_MODEL
    scheduler: str = "K_LMS"
    seed: Optional[int] = None
    prompt_flores_200_code: Optional[str] = None
    negative_prompt_flores_200_code: Optional[str] = None
    prompt_prefix: Optional[str] = None
    negative_prompt_prefix: Optional[str] = None
    output_image_extension: str = "jpeg"
    output_image_quality: int = 90
    image_to_upscale: Optional[str] = None
    process_type: str = "generate"
    width: int = 512
    height: int = 512
    signed_urls: Optional[list[str]] = None

    @field_validator("scheduler")
    @classmethod
    def _scheduler(cls, v):
        return _choice(v, SD_SCHEDULER_CHOICES)

    @field_validator("output_image_extension")
    @classmethod
    def _ext(cls, v):
        return _choice(v, EXTENSIONS)

    @field_validator("process_type")
    @classmethod
    def _process_type(cls, v):
        return _choice(v, PROCESS_TYPES)

    @model_validator(mode="after")
    def _sizes_and_urls(self):
        if self.process_type != "upscale":
            _choice(self.width, SIZE_LIST)
            _choice(self.height, SIZE_LIST)
        urls = len(self.signed_urls) if self.signed_urls is not None else 0
        if self.process_type in ("generate", "generate_and_upscale") and urls < self.num_outputs:
            raise ValueError(
                f"🔴 Signed URLs are required for {self.num_outputs} outputs. Got {urls}."
            )
        if self.process_type == "upscale" and urls < 1:
            raise ValueError("🔴 A signed URL is required for the image to upscale.")
        return self

    def resolved_seed(self) -> int:
        """The old worker picked a random 3-byte seed when none was given."""
        return self.seed if self.seed is not None else int.from_bytes(os.urandom(3), "big")
