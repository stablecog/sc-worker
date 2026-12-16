"""ERNIE-Image Turbo (baidu/ERNIE-Image-Turbo): fp8 transformer + torch.compile.

~9.2 s per 1024x1024 image on GB10 (16.6 s in bf16), ~18.5 GB. 8 steps, guidance 1.0;
num_inference_steps and guidance_scale from the job are ignored (the model is distilled
for exactly this). The prompt enhancer (pe, a 7 GB LLM that rewrites the prompt, ~19 s
per image) is not loaded.

Width and height must be multiples of 16; other sizes render rounded up and are resized
back (only 672x840 among the website's sizes).
"""

import torch
from diffusers import ErnieImagePipeline, ErnieImageTransformer2DModel
from PIL import Image

from modelserver import fastload, fp8
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

REPO = "baidu/ERNIE-Image-Turbo"
STEPS = 8
GUIDANCE = 1.0
GROUPS = r"^layers\.\d+\."
WARMUP_PROMPTS = [
    "a red apple",
    "A cinematic photo of an old fisherman mending a net on a wooden dock at sunrise, "
    "golden light, mist over the water, 35mm film",
]


class ErnieImage(Model):
    key = "ernie"
    name = "ERNIE-Image Turbo"

    def load(self) -> None:
        folder = fastload.snapshot_dir(REPO)
        fp8.setup_compile()
        with fp8.evicting(folder):
            transformer = fp8.load_direct(
                fp8.empty_diffusers_model(ErnieImageTransformer2DModel, folder / "transformer"),
                folder / "transformer",
                qcfg=fp8.fp8_dynamic(),
                group_re=GROUPS,
            )
            self.pipe = fastload.load_pipeline(
                ErnieImagePipeline, folder, dtype=torch.bfloat16, transformer=transformer, pe=None, pe_tokenizer=None
            )
        self.pipe.transformer.compile(fullgraph=False, dynamic=True)

    def warmup(self) -> None:
        # a short and a long prompt at a square and a non-square size: no job compiles after this
        fp8.warm(lambda p, w, h: self._render(p, w, h, 0), WARMUP_PROMPTS)

    def _render(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        w, h = fp8.round_up(width, height)
        image = self.pipe(
            prompt=prompt,
            width=w,
            height=h,
            generator=generator(seed),
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            use_pe=False,
        ).images[0]
        return fp8.fit(image, width, height)

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        seed = inp.resolved_seed()
        # one image at a time: a batch would multiply the job's peak memory by n
        return [self._render(inp.prompt, inp.width, inp.height, seed + i) for i in range(inp.num_outputs)]
