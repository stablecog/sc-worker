"""FLUX.1 schnell in plain bf16 (no quanto: its fp8 mode only dequantized every
weight back to bf16 on each forward pass, which cost time and saved memory we
don't need on GB10)."""

import torch
from diffusers import FluxPipeline
from PIL import Image

from modelserver import fastload
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generators

MAX_INFERENCE_STEPS = 4


class Flux(Model):
    key = "flux"
    name = "FLUX.1"

    def load(self) -> None:
        self.pipe = fastload.load_pipeline(
            FluxPipeline,
            fastload.snapshot_dir("black-forest-labs/FLUX.1-schnell"),
            dtype=torch.bfloat16,
        )

    def warmup(self) -> None:
        self.generate(PredictInput(prompt="warmup", num_inference_steps=1, width=512, height=512, seed=0, signed_urls=["x"]))

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        n = inp.num_outputs
        out = self.pipe(
            prompt=inp.prompt,
            generator=generators(inp.resolved_seed(), n),
            guidance_scale=0,
            num_images_per_prompt=n,
            num_inference_steps=min(inp.num_inference_steps, MAX_INFERENCE_STEPS),
            width=inp.width,
            height=inp.height,
        )
        return list(out.images)
