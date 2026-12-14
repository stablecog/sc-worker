"""AuraSR 4x upscaler.

Two speedups over the library as-is, together about 1.5x on 1024 -> 4096:
- the modulated convolution is rewritten into ordinary batched convolutions
  (same maths, see _modconv_forward);
- it runs under fp16 autocast (mean pixel difference to fp32 is under 0.1/255).
  SC_AURASR_DTYPE=fp32 turns that off.
"""

import json
import logging
import os

import torch
from accelerate import init_empty_weights
from aura_sr import AuraSR, UnetUpsampler
from PIL import Image
from safetensors import safe_open

from modelserver import fastload
from modelserver.images import is_url, load_upscale_input
from modelserver.inputs import PredictInput

log = logging.getLogger(__name__)

TILE_BATCH = int(os.environ.get("SC_AURASR_TILE_BATCH", "64"))
AUTOCAST = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[
    os.environ.get("SC_AURASR_DTYPE", "fp16")
]


def _modconv_forward(self, fmap, mod=None, kernel_mod=None):
    """Same maths as aura_sr.AdaptiveConv2DMod.forward, reordered to run fast.

    The original builds one kernel per tile (a softmax mix of n shared kernels,
    scaled by the tile's style vector, then demodulated) and runs them as a grouped
    convolution with groups=batch, which is a slow path. Here the style scaling is
    applied to the input instead of the weights, the n shared kernels run as one
    ordinary batched convolution, and the per-tile mix and demodulation are applied
    to the outputs:  conv(x, sum_n a_n W_n * s) * d  ==  d * sum_n a_n conv(x * s, W_n).
    """
    import torch.nn.functional as F
    from aura_sr import get_same_padding

    b, h = fmap.shape[0], fmap.shape[-2]
    if mod.shape[0] != b:
        mod = mod.repeat(b // mod.shape[0], 1)
    weights = self.weights  # (n, o, i, k, k)
    n, o = weights.shape[0], weights.shape[1]
    scale = mod + 1  # (b, i)

    if self.adaptive:
        if kernel_mod.shape[0] != b:
            kernel_mod = kernel_mod.repeat(b // kernel_mod.shape[0], 1)
        attn = kernel_mod.softmax(dim=-1)  # (b, n)
    else:
        attn = torch.ones(b, n, device=fmap.device, dtype=fmap.dtype)

    padding = get_same_padding(h, self.kernel, self.dilation, self.stride)
    out = F.conv2d(fmap * scale[:, :, None, None], weights.reshape(n * o, *weights.shape[2:]), padding=padding)
    out = out.view(b, n, o, *out.shape[-2:])
    out = (out * attn[:, :, None, None, None]).sum(dim=1)  # (b, o, h, w)

    if self.demod:
        mixed = torch.einsum("bn,noikl->boikl", attn, weights) * scale[:, None, :, None, None]
        inv_norm = mixed.pow(2).sum(dim=(2, 3, 4)).clamp(min=self.eps).rsqrt()  # (b, o)
        out = out * inv_norm[:, :, None, None]
    return out


def use_fast_modconv() -> None:
    from aura_sr import AdaptiveConv2DMod

    AdaptiveConv2DMod.forward = _modconv_forward


def load_aurasr(repo: str = "fal/AuraSR-v2", device: str = "cuda") -> AuraSR:
    folder = fastload.snapshot_dir(repo)
    config = json.loads((folder / "config.json").read_text())
    with safe_open(str(folder / "model.safetensors"), framework="pt", device=device) as fh:
        state = {k: fh.get_tensor(k) for k in fh.keys()}
    with fastload._BUILD_LOCK, init_empty_weights(include_buffers=False):
        upsampler = UnetUpsampler(**config)
    upsampler.load_state_dict(state, strict=True, assign=True)
    upsampler.to(device).eval().requires_grad_(False)
    model = AuraSR.__new__(AuraSR)
    model.upsampler = upsampler
    model.input_image_size = config["input_image_size"]
    return model


class AuraSRUpscaler:
    key = "upscaler"
    name = "AuraSR"

    def load(self) -> None:
        use_fast_modconv()
        self.model = load_aurasr()

    def warmup(self) -> None:
        self.upscale([Image.new("RGB", (256, 256), (127, 127, 127))])

    def upscale(self, images: list[Image.Image]) -> list[Image.Image]:
        with torch.autocast("cuda", dtype=AUTOCAST, enabled=AUTOCAST is not None):
            return [
                self.model.upscale_4x_overlapped(img.convert("RGB"), max_batch_size=TILE_BATCH)
                for img in images
            ]

    def upscale_input(self, inp: PredictInput) -> list[Image.Image]:
        """process_type == "upscale": the image comes from input.image_to_upscale."""
        if not inp.image_to_upscale or not is_url(inp.image_to_upscale):
            raise ValueError("image_to_upscale must be a URL")
        return self.upscale([load_upscale_input(inp.image_to_upscale)])
