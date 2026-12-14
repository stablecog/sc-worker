"""SSD-1B (SDXL family, with the SDXL refiner) and Stable Diffusion 3.

Same behaviour as the old models/stable_diffusion/generate.py, except all images of
a job are generated in one batched call (one generator per image, seeded seed+i,
so the images match what n separate calls gave)."""

import logging

import torch
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DEISMultistepScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
    StableDiffusion3Img2ImgPipeline,
    StableDiffusion3Pipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image

from modelserver import fastload
from modelserver.config import PREPARED_DIR
from modelserver.images import download_and_fit_image
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

log = logging.getLogger(__name__)

SCHEDULERS = {
    "K_LMS": LMSDiscreteScheduler,
    "PNDM": PNDMScheduler,
    "DDIM": DDIMScheduler,
    "K_EULER": EulerDiscreteScheduler,
    "K_EULER_ANCESTRAL": EulerAncestralDiscreteScheduler,
    "HEUN": HeunDiscreteScheduler,
    "DPM++_2M": DPMSolverMultistepScheduler,
    "DPM++_2S": DPMSolverSinglestepScheduler,
    "DEIS": DEISMultistepScheduler,
    "UNI_PC": UniPCMultistepScheduler,
    "DDPM": DDPMScheduler,
}


def apply_prefixes(inp: PredictInput) -> tuple[str, str]:
    prompt, negative = inp.prompt, inp.negative_prompt
    if inp.prompt_prefix is not None:
        prompt = f"{inp.prompt_prefix} {prompt}"
    if inp.negative_prompt_prefix is not None:
        if not negative:
            negative = inp.negative_prompt_prefix
        else:
            negative = f"{inp.negative_prompt_prefix} {negative}"
    return prompt, negative


class _SDModel(Model):
    swap_scheduler = True

    text2img = None
    img2img = None
    refiner = None

    def load(self) -> None:
        raise NotImplementedError

    def _remember_scheduler(self):
        self.scheduler_config = self.text2img.scheduler.config

    def warmup(self) -> None:
        self.generate(
            PredictInput(
                # the SDXL refiner runs 30% of the steps, so fewer than 4 leaves it none
                prompt="warmup", num_inference_steps=4, width=512, height=512,
                scheduler="K_EULER", seed=0, signed_urls=["x"],
            )
        )

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        prompt, negative = apply_prefixes(inp)
        n = inp.num_outputs
        seed = inp.resolved_seed()
        kwargs = {}
        if self.refiner is not None:
            kwargs["output_type"] = "latent"

        if inp.init_image_url is not None and self.img2img is not None:
            pipe = self.img2img
            kwargs["image"] = download_and_fit_image(inp.init_image_url, inp.width, inp.height)
            kwargs["strength"] = inp.prompt_strength
        else:
            pipe = self.text2img
            kwargs["width"] = inp.width
            kwargs["height"] = inp.height

        if self.swap_scheduler:
            pipe.scheduler = SCHEDULERS[inp.scheduler].from_config(self.scheduler_config)

        # One image at a time: a batch would multiply the job's peak memory by n.
        images = []
        for i in range(n):
            image = pipe(
                prompt=prompt,
                negative_prompt=negative,
                guidance_scale=inp.guidance_scale,
                generator=generator(seed + i),
                num_images_per_prompt=1,
                num_inference_steps=inp.num_inference_steps,
                **kwargs,
            ).images[0]
            if self.refiner is not None:
                image = self.refiner(
                    prompt=prompt,
                    negative_prompt=negative,
                    guidance_scale=inp.guidance_scale,
                    num_inference_steps=inp.num_inference_steps,
                    image=image[None] if isinstance(image, torch.Tensor) else image,
                    generator=generator(seed + i),
                    num_images_per_prompt=1,
                ).images[0]
            images.append(image)
        return images


class SSD1B(_SDModel):
    key = "ssd1b"
    name = "SSD-1B"

    def load(self) -> None:
        self.text2img = fastload.load_pipeline(
            StableDiffusionXLPipeline,
            fastload.snapshot_dir("segmind/SSD-1B"),
            dtype=torch.float16,
            variant="fp16",
            add_watermarker=False,
        )
        self.refiner = fastload.load_pipeline(
            StableDiffusionXLImg2ImgPipeline,
            fastload.snapshot_dir("stabilityai/stable-diffusion-xl-refiner-1.0"),
            dtype=torch.float16,
            variant="fp16",
            add_watermarker=False,
        )
        self.img2img = StableDiffusionXLImg2ImgPipeline(**self.text2img.components)
        self._remember_scheduler()


class SD3(_SDModel):
    key = "sd3"
    name = "Stable Diffusion 3"
    swap_scheduler = False  # the old worker kept SD3's own flow-matching scheduler

    def load(self) -> None:
        folder = PREPARED_DIR / "sd3"
        if not (folder / "model_index.json").exists():
            raise SystemExit(f"{folder} is missing; run: python -m modelserver.prepare sd3")
        self.text2img = fastload.load_pipeline(StableDiffusion3Pipeline, folder, dtype=torch.float16)
        self.img2img = StableDiffusion3Img2ImgPipeline(**self.text2img.components)
        self._remember_scheduler()
