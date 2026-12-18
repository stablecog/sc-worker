"""Z-Image Turbo (Tongyi-MAI/Z-Image-Turbo): fp8 transformer + torch.compile.

~6.2 s per 1024x1024 image on GB10 (13 s in bf16), ~17 GB. 9 steps (the diffusers
default for this model: 8 transformer passes), no guidance. num_inference_steps and
guidance_scale from the job are ignored: the model is distilled for exactly this.

Width and height must be multiples of 16; other sizes render rounded up and are resized
back (all of sc-go's fixed sizes already are).

Image to image: with init_image_url, ZImageImg2ImgPipeline (sharing the same modules and
compiled transformer) starts from the init image, noised by prompt_strength (diffusers'
strength: 0 keeps the image, 1 ignores it; the website sends 1 - image strength). It runs
only about the last 9 * strength of the 9 steps, so it is faster than text to image.
"""

import logging

import torch
from diffusers import ZImageImg2ImgPipeline, ZImagePipeline, ZImageTransformer2DModel
from PIL import Image

from modelserver import fastload, fp8
from modelserver.images import download_and_fit_image
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

log = logging.getLogger(__name__)

REPO = "Tongyi-MAI/Z-Image-Turbo"
STEPS = 9
DEFAULT_STRENGTH = 0.7  # sc-go sends one always; this matches its Z-Image default
MIN_STRENGTH = 0.1  # 0 would leave no steps to run
GROUPS = r"^(layers|noise_refiner|context_refiner)\.\d+\."


def _tuple_output(module, args, kwargs):
    return args, {**kwargs, "return_dict": False}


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
        # ZImagePipeline calls the transformer with return_dict=False, the img2img pipeline
        # leaves it out; the compiled graph guards on it, so img2img would compile its own
        # variant of every shape. Always pass False (the pipelines index [0] either way).
        self.pipe.transformer.register_forward_pre_hook(_tuple_output, with_kwargs=True)
        self.pipe.transformer.compile(fullgraph=False, dynamic=True)
        self.img2img = ZImageImg2ImgPipeline(**self.pipe.components)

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

    def _render(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        init: Image.Image | None = None,
        strength: float | None = None,
    ) -> Image.Image:
        w, h = fp8.round_up(width, height)
        kwargs = dict(
            prompt=prompt,
            width=w,
            height=h,
            generator=generator(seed),
            num_inference_steps=STEPS,
            guidance_scale=0.0,
        )
        pipe = self.pipe
        if init is not None:
            pipe = self.img2img
            kwargs["image"] = init
            kwargs["strength"] = max(MIN_STRENGTH, DEFAULT_STRENGTH if strength is None else strength)
        return fp8.fit(pipe(**kwargs).images[0], width, height)

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        seed = inp.resolved_seed()
        init = None
        if inp.init_image_url is not None:
            init = download_and_fit_image(inp.init_image_url, *fp8.round_up(inp.width, inp.height))
        # one image at a time: a batch would multiply the job's peak memory by n
        return [
            self._render(inp.prompt, inp.width, inp.height, seed + i, init, inp.prompt_strength)
            for i in range(inp.num_outputs)
        ]
