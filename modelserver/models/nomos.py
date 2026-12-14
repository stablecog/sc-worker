"""Nomos2 4x upscaler: RealPLKSR with a DySample upsampler, 7M parameters
(Phips/4xNomos2_realplksr_dysample, CC BY 4.0).

About 5 s for 1024 -> 4096 on GB10, against ~50 s for AuraSR, with the same or
better detail. It runs in fp32 on purpose: in bf16 DySample's sampling grid loses
too much precision and the output turns blocky, and fp16 drifts ~3/255 from fp32.
"""

import numpy as np
import torch
from PIL import Image

from modelserver.models.base import Upscaler

REPO = "Phips/4xNomos2_realplksr_dysample"
WEIGHTS = "4xNomos2_realplksr_dysample.safetensors"
SCALE = 4
# Upscaled in tiles of at most TILE x TILE input pixels, each with PAD pixels of
# context around it, so tile borders don't show. Peak GPU memory stays around
# 6.5 GB whatever the input size; an input up to 1024x1024 is a single tile.
TILE, PAD = 1024, 128


class Nomos2Upscaler(Upscaler):
    key = "nomos2"
    name = "Nomos2"

    def load(self) -> None:
        from huggingface_hub import hf_hub_download
        from spandrel import ModelLoader

        # one file from the repo, not a snapshot; offline (HF_HUB_OFFLINE) it must be cached
        desc = ModelLoader(device="cuda").load_from_file(hf_hub_download(REPO, WEIGHTS))
        if desc.scale != SCALE:
            raise RuntimeError(f"{WEIGHTS} is a {desc.scale}x model, expected {SCALE}x")
        self.model = desc.model.cuda().float().eval().requires_grad_(False)

    def upscale(self, images: list[Image.Image]) -> list[Image.Image]:
        return [self._upscale(img.convert("RGB")) for img in images]

    def _upscale(self, image: Image.Image) -> Image.Image:
        x = torch.from_numpy(np.array(image)).cuda().permute(2, 0, 1)[None].float().div(255)
        _, _, h, w = x.shape
        out = torch.empty(1, 3, h * SCALE, w * SCALE, device="cuda")
        for y0 in range(0, h, TILE):
            for x0 in range(0, w, TILE):
                ya, yb = max(y0 - PAD, 0), min(y0 + TILE + PAD, h)
                xa, xb = max(x0 - PAD, 0), min(x0 + TILE + PAD, w)
                o = self.model(x[:, :, ya:yb, xa:xb])
                th, tw = (min(y0 + TILE, h) - y0) * SCALE, (min(x0 + TILE, w) - x0) * SCALE
                oy, ox = (y0 - ya) * SCALE, (x0 - xa) * SCALE
                out[:, :, y0 * SCALE : y0 * SCALE + th, x0 * SCALE : x0 * SCALE + tw] = o[:, :, oy : oy + th, ox : ox + tw]
                del o
        out = out[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(out)
