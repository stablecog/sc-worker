"""Ming Image 0.2 (inclusionAI/Ming-Image-0.2-Design): fp8 MLLM + fp8 DiT + torch.compile.

~13.3 s per image on GB10 (19.6 s in bf16), ~32 GB (54 GB in bf16). 12 steps and cfg 1.0,
the checkpoint's own sampling profile; num_inference_steps and guidance_scale from the
job are ignored. Text-to-image only has 1024 and 2048 buckets: every website size renders
at ~1 MP with the requested aspect ratio and is Lanczos-resized to the requested size
(Ming's run_generation does that), so every size takes about the same time. Aspect ratios
beyond 1:4 / 4:1 are refused.

Runs in its own venv (requirements-ming.txt: transformers 4.57.1, diffusers 0.36.0,
torchao 0.14.1; newer combinations break it) with the Ming-Image source checked out at a
pinned commit into <venv>/src/ming-image by scctl deploy (SC_MING_SRC overrides).

fp8 fixes found while benchmarking (black images otherwise):
- MLLM: fp8 weight-only (Float8WeightOnlyConfig); lm_head stays bf16.
- MoE expert weights have all-zero rows (pruned neurons): per-row fp8 gives them scale 0
  and 0/0 = NaN, so the loader puts 1e-6 in one element of each such row.
- DiT: zero padding tokens give activation scale 0, so activation_value_lb=1e-6.
"""

import logging
import os
import sys
from pathlib import Path

import torch
from PIL import Image

from modelserver import fastload, fp8
from modelserver.inputs import PredictInput
from modelserver.models.base import Model

log = logging.getLogger(__name__)

REPO = "inclusionAI/Ming-Image-0.2-Design"
MLLM_GROUPS = r"^model\.model\.layers\.\d+\."
DIT_GROUPS = r"^(layers|noise_refiner|context_refiner)\.\d+\."
WARMUP_PROMPTS = [
    "a red apple",
    "A cinematic photo of an old fisherman mending a net on a wooden dock at sunrise, "
    "golden light, mist over the water, 35mm film",
]


def ming_src() -> Path:
    return Path(os.environ.get("SC_MING_SRC") or Path(sys.prefix) / "src" / "ming-image")


def _fix_rotary(root: torch.nn.Module) -> None:
    """Rotary inv_freq buffers are computed, not stored: rebuild those modules on the GPU
    (the model was built on meta)."""
    for name, mod in list(root.named_modules()):
        buf = mod._buffers.get("inv_freq")
        if buf is not None and buf.is_meta:
            with torch.device("cuda"):
                new = type(mod)(config=mod.config) if hasattr(mod, "config") else type(mod)(buf.numel() * 2)
            parent, _, attr = name.rpartition(".")
            setattr(root.get_submodule(parent) if parent else root, attr, new)


class MingImage(Model):
    key = "ming"
    name = "Ming Image 0.2"

    def load(self) -> None:
        src = ming_src()
        if not (src / "infer.py").is_file():
            raise SystemExit(f"Ming-Image source not found at {src} (built by scctl deploy from requirements-ming.txt)")
        sys.path.insert(0, str(src))
        fp8.setup_compile()

        import diffusion.generator as G
        import infer
        from configuration_bailingmm2 import BailingMM2Config
        from inference_profile import load_checkpoint_capabilities
        from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
        from processing_bailingmm2 import load_bailingmm2_processor

        d = fastload.snapshot_dir(REPO)
        self.infer = infer
        self.profile = load_checkpoint_capabilities(d)
        self.sampling = self.profile.resolve_sampling_parameters(steps=None, cfg=None)
        self.processor = load_bailingmm2_processor(d / "mllm")
        cfg = BailingMM2Config.from_dict(BailingMM2Config.get_config_dict(str(d / "mllm"))[0])
        cfg._attn_implementation = "eager"

        with fp8.evicting(d):
            with torch.device("meta"):
                model = BailingMM2NativeForConditionalGeneration(cfg)
            _fix_rotary(model)
            fp8.load_direct(
                model,
                d / "mllm",
                qcfg=fp8.fp8_weight_only(),
                group_re=MLLM_GROUPS,
                filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear) and "lm_head" not in fqn,
                fix_zero_rows=True,
            )

            # Ming loads its DiT with DiffusionTransformer.from_pretrained, which is slow on
            # GB10 (338 s for the whole model the stock way, 43 s like this): build it on
            # meta and load it directly instead, quantizing block by block.
            def fast_dit(path, subfolder=None, torch_dtype=torch.bfloat16, **kw):
                conf = G.DiffusionTransformer.load_config(path, subfolder=subfolder)
                with torch.device("meta"):
                    dit = G.DiffusionTransformer.from_config(conf, **kw)
                return fp8.load_direct(
                    dit,
                    os.path.join(path, subfolder),
                    dtype=torch_dtype,
                    qcfg=fp8.fp8_dynamic(activation_value_lb=1e-6),
                    group_re=DIT_GROUPS,
                    fix_zero_rows=True,
                )

            G.DiffusionTransformer.from_pretrained = staticmethod(fast_dit)
            # connector, projections, VAE and scheduler load the stock way
            model.load_image_gen_modules(str(d), torch_dtype=torch.bfloat16, device="cuda")
        model.eval()
        torch.cuda.empty_cache()
        self.model = model
        model.diffusion_loss.train_model.transformer.compile(fullgraph=False, dynamic=True)

    def _caption_len(self, prompt: str) -> int:
        """Caption tokens the DiT gets for a prompt (MLLM output plus its direct-VLM states).
        Runs only the MLLM: the generator's sample() records the lengths and stops the job."""
        gen = self.model.diffusion_loss
        seen: list[int] = []

        class _Stop(Exception):
            pass

        def probe(encoder_hidden_states=None, *a, extra_vit_input=None, directvlm_hidden_states=None, **kw):
            n = 0
            if encoder_hidden_states is not None:
                n += encoder_hidden_states.shape[-2]
                if extra_vit_input is not None:
                    n += extra_vit_input.shape[-2]
            if directvlm_hidden_states is not None:
                n += directvlm_hidden_states.shape[-2]
            seen.append(n)
            raise _Stop

        gen.sample = probe
        try:
            self._render(prompt, 1024, 1024, 1)
        except _Stop:
            pass
        finally:
            del gen.sample
        return seen[0]

    def warmup(self) -> None:
        # The compiled DiT pads its caption and its image tokens to multiples of 32 and
        # branches on whether padding was needed, so it has one graph per combination. Warm
        # a prompt of each caption kind at every served size, so no job ever compiles.
        words = "a quiet mountain lake at dawn with pine trees mist soft light birds reeds stones".split()
        prompts: dict[bool, str] = {}
        for p in WARMUP_PROMPTS + [" ".join((words * 8)[:n]) for n in range(3, 90)]:
            prompts.setdefault(self._caption_len(p) % 32 == 0, p)
            if len(prompts) == 2:
                break
        log.info("Warm-up prompts by caption kind: %s", {k: len(v) for k, v in prompts.items()})
        fp8.warm(lambda p, w, h: self._render(p, w, h, 1), prompts.values())

    def _render(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        return self.infer.run_generation(
            self.model,
            self.processor,
            self.profile,
            task="text-to-image",
            prompt=prompt,
            input_image=None,
            resolution=1024,
            sampling=self.sampling,
            seed=seed,
            num_layers=1,
            dtype=torch.bfloat16,
            width=width,
            height=height,
        )[0]

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        seed = inp.resolved_seed()
        # one image at a time: a batch would multiply the job's peak memory by n
        return [self._render(inp.prompt, inp.width, inp.height, seed + i) for i in range(inp.num_outputs)]
