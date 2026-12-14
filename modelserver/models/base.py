import logging

import torch
from PIL import Image

from modelserver.inputs import PredictInput

log = logging.getLogger(__name__)


def generators(seed: int, n: int) -> list[torch.Generator]:
    """One generator per image, seeded seed+i, so a batch of n gives the same
    images as the old worker's n separate calls."""
    return [torch.Generator(device="cuda").manual_seed(seed + i) for i in range(n)]


class Model:
    key: str
    name: str  # what input.model says

    def load(self) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        """Run once before taking jobs so the first real job isn't slow."""

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        raise NotImplementedError
