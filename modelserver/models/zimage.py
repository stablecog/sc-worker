"""Z-Image Turbo (Tongyi-MAI/Z-Image-Turbo): fp8 transformer + torch.compile.

~6.2 s per 1024x1024 image on GB10 (13 s in bf16), ~17 GB. 9 steps (the diffusers
default for this model: 8 transformer passes), no guidance. num_inference_steps and
guidance_scale from the job are ignored: the model is distilled for exactly this.

Width and height must be multiples of 16; other sizes render rounded up and are resized
back (only 672x840 among the website's sizes).
"""

import logging

import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel
from PIL import Image

from modelserver import fastload, fp8
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

log = logging.getLogger(__name__)

REPO = "Tongyi-MAI/Z-Image-Turbo"
STEPS = 9
GROUPS = r"^(layers|noise_refiner|context_refiner)\.\d+\."


class ZImage(Model):
    key = "zimage"
    name = "Z-Image Turbo"

    def load(self) -> None:
        folder = fastload.snapshot_dir(REPO)
        fp8.setup_compile()
        with fp8.evicting(folder):
            # the checkpoint is fp32 (~25 GB): stream it in as bf16 and quantize block by block
            transformer = fp8.load_direct(
                fp8.empty_diffusers_model(ZImageTransformer2DModel, folder / "transformer"),
                folder / "transformer",
                qcfg=fp8.fp8_dynamic(),
                group_re=GROUPS,
            )
            self.pipe = fastload.load_pipeline(ZImagePipeline, folder, dtype=torch.bfloat16, transformer=transformer)
        self.pipe.transformer.compile(fullgraph=False, dynamic=True)

    def _caption_len(self, prompt: str) -> int:
        emb = self.pipe.encode_prompt(prompt, device="cuda", do_classifier_free_guidance=False)[0]
        emb = emb[0] if isinstance(emb, (list, tuple)) else emb
        return emb.shape[-2] if emb.dim() == 3 else emb.shape[0]

    def warmup(self) -> None:
        # The compiled graph guards on caption length % 32 and image tokens % 32; warm a
        # caption of each kind at a size of each kind, so no job ever compiles.
        words = "a quiet mountain lake at dawn with pine trees mist soft light birds reeds stones".split()
        prompts: dict[bool, str] = {}
        for n in range(3, 90):
            p = " ".join((words * 8)[:n])
            prompts.setdefault(self._caption_len(p) % 32 == 0, p)
            if len(prompts) == 2:
                break
        fp8.warm(lambda p, w, h: self._render(p, w, h, 0), prompts.values())

    def _render(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        w, h = fp8.round_up(width, height)
        image = self.pipe(
            prompt=prompt,
            width=w,
            height=h,
            generator=generator(seed),
            num_inference_steps=STEPS,
            guidance_scale=0.0,
        ).images[0]
        return fp8.fit(image, width, height)

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        seed = inp.resolved_seed()
        # one image at a time: a batch would multiply the job's peak memory by n
        return [self._render(inp.prompt, inp.width, inp.height, seed + i) for i in range(inp.num_outputs)]
