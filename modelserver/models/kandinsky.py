"""Kandinsky 2.2, same behaviour as the old models/kandinsky/generate.py.

One image at a time, each with its own generator (seed + i) going through prior,
negative prior and decoder in the same order as before."""

import logging

import torch
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    KandinskyV22Pipeline,
    KandinskyV22PriorPipeline,
)
from PIL import Image

from modelserver import fastload
from modelserver.images import crop_images, download_and_fit_image
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

log = logging.getLogger(__name__)

PRIOR_STEPS = 25
PRIOR_GUIDANCE_SCALE = 4.0
NEGATIVE_PREFIX = "overexposed"


class Kandinsky22(Model):
    key = "kandinsky"
    name = "Kandinsky 2.2"

    def load(self) -> None:
        self.prior = fastload.load_pipeline(
            KandinskyV22PriorPipeline,
            fastload.snapshot_dir("kandinsky-community/kandinsky-2-2-prior"),
            dtype=torch.float16,
        )
        self.text2img = fastload.load_pipeline(
            KandinskyV22Pipeline,
            fastload.snapshot_dir("kandinsky-community/kandinsky-2-2-decoder"),
            dtype=torch.float16,
        )
        self.scheduler_config = self.text2img.scheduler.config

    def _scheduler(self, name: str):
        # Only these three, as before; any other name fails the job (KeyError).
        return {
            "DDPM": lambda: DDPMScheduler.from_config(self.scheduler_config),
            "DDIM": lambda: DDIMScheduler(),
            "DPM++_2M": lambda: DPMSolverMultistepScheduler(),
        }[name]()

    def warmup(self) -> None:
        self.generate(
            PredictInput(prompt="warmup", num_inference_steps=2, width=512, height=512,
                         scheduler="DDPM", seed=0, signed_urls=["x"])
        )

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        prompt = inp.prompt
        if inp.prompt_prefix is not None:
            prompt = f"{inp.prompt_prefix} {prompt}"
        negative = inp.negative_prompt
        if inp.negative_prompt_prefix is not None:
            negative = inp.negative_prompt_prefix if not negative else f"{inp.negative_prompt_prefix} {negative}"
        negative = NEGATIVE_PREFIX if not negative else f"{NEGATIVE_PREFIX}, {negative}"

        n = inp.num_outputs
        seed = inp.resolved_seed()
        self.text2img.scheduler = self._scheduler(inp.scheduler)

        if inp.init_image_url is not None:
            init_image = download_and_fit_image(inp.init_image_url, inp.width, inp.height)
            weights = [inp.prompt_strength, 1 - inp.prompt_strength]
            images = []
            for i in range(n):
                g = generator(seed + i)
                prior_out = self.prior.interpolate(
                    [prompt, init_image], weights,
                    negative_prompt=negative,
                    num_inference_steps=PRIOR_STEPS,
                    guidance_scale=PRIOR_GUIDANCE_SCALE,
                    num_images_per_prompt=1,
                    generator=g,
                )
                images.append(
                    self.text2img(
                        **prior_out, width=inp.width, height=inp.height,
                        num_inference_steps=inp.num_inference_steps,
                        guidance_scale=inp.guidance_scale, generator=g,
                    ).images[0]
                )
        else:
            images = []
            for i in range(n):
                g = generator(seed + i)
                img_emb = self.prior(
                    prompt=prompt, num_inference_steps=PRIOR_STEPS, guidance_scale=PRIOR_GUIDANCE_SCALE,
                    num_images_per_prompt=1, generator=g,
                )
                neg_emb = self.prior(
                    prompt=negative, num_inference_steps=PRIOR_STEPS, guidance_scale=PRIOR_GUIDANCE_SCALE,
                    num_images_per_prompt=1, generator=g,
                )
                images.append(
                    self.text2img(
                        image_embeds=img_emb.image_embeds,
                        negative_image_embeds=neg_emb.image_embeds,
                        width=inp.width, height=inp.height,
                        num_inference_steps=inp.num_inference_steps,
                        guidance_scale=inp.guidance_scale,
                        generator=g,
                    ).images[0]
                )

        return crop_images(list(images), inp.width, inp.height)
