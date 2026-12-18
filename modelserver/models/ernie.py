"""ERNIE-Image Turbo (baidu/ERNIE-Image-Turbo): fp8 transformer + torch.compile.

~9.2 s per 1024x1024 image on GB10 (16.6 s in bf16), ~18.5 GB. 8 steps, guidance 1.0;
num_inference_steps and guidance_scale from the job are ignored (the model is distilled
for exactly this). The prompt enhancer (pe, a 7 GB LLM that rewrites the prompt, ~19 s
per image) is not loaded.

Width and height must be multiples of 16; other sizes render rounded up and are resized
back (all of sc-go's fixed sizes already are).

Image to image: diffusers has no img2img pipeline for ERNIE, so with init_image_url the
init image is encoded the way the pipeline decodes (VAE, 2x2 patchify, BN normalize),
noised to the sigma of step t_start, and the normal pipeline runs only the last
STEPS - t_start steps (its scheduler is told to start there). prompt_strength works as in
diffusers' img2img pipelines: 0 keeps the image, 1 ignores it. Same transformer calls as
text to image, so no extra compiles.
"""

import contextlib

import torch
from diffusers import ErnieImagePipeline, ErnieImageTransformer2DModel
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from modelserver import fastload, fp8
from modelserver.images import download_and_fit_image
from modelserver.inputs import PredictInput
from modelserver.models.base import Model, generator

REPO = "baidu/ERNIE-Image-Turbo"
STEPS = 8
GUIDANCE = 1.0
DEFAULT_STRENGTH = 0.8  # sc-go sends one always; this matches its ERNIE default
GROUPS = r"^layers\.\d+\."
WARMUP_PROMPTS = [
    "a red apple",
    "A cinematic photo of an old fisherman mending a net on a wooden dock at sunrise, "
    "golden light, mist over the water, 35mm film",
]


@contextlib.contextmanager
def _start_at(scheduler, t_start: int):
    """Make the pipeline's set_timesteps(sigmas=...) keep only the steps from t_start on."""
    original = scheduler.set_timesteps

    def set_timesteps(*args, sigmas=None, **kwargs):
        return original(*args, sigmas=sigmas[t_start:], **kwargs)

    scheduler.set_timesteps = set_timesteps
    try:
        yield
    finally:
        del scheduler.set_timesteps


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

    def _init_latents(self, image: Image.Image, width: int, height: int, strength: float, seed: int):
        pipe = self.pipe
        # at least one step runs, and strength 1 runs them all from pure noise
        t_start = min(STEPS - 1, int(STEPS - STEPS * strength))
        pipe.scheduler.set_timesteps(sigmas=torch.linspace(1.0, 0.0, STEPS + 1)[:-1], device="cuda")
        sigma = pipe.scheduler.sigmas[t_start].item()  # after the scheduler's shift
        x = pipe.image_processor.preprocess(image, height=height, width=width).to("cuda", pipe.vae.dtype)
        z = pipe._patchify_latents(pipe.vae.encode(x).latent_dist.mode())
        mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(z)
        std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + 1e-5).to(z)
        z = ((z - mean) / std).to(torch.bfloat16)
        noise = randn_tensor(z.shape, generator=generator(seed), device=z.device, dtype=z.dtype)
        return sigma * noise + (1.0 - sigma) * z, t_start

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
            guidance_scale=GUIDANCE,
            use_pe=False,
        )
        start = contextlib.nullcontext()
        if init is not None:
            strength = DEFAULT_STRENGTH if strength is None else strength
            kwargs["latents"], t_start = self._init_latents(init, w, h, strength, seed)
            start = _start_at(self.pipe.scheduler, t_start)
        with start:
            image = self.pipe(**kwargs).images[0]
        return fp8.fit(image, width, height)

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
