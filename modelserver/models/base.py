import logging

import torch
from PIL import Image

from modelserver.inputs import PredictInput

log = logging.getLogger(__name__)


def generator(seed: int) -> torch.Generator:
    """Image i of a job uses generator(seed + i), as the old worker did."""
    return torch.Generator(device="cuda").manual_seed(seed)


class Model:
    key: str
    name: str  # what input.model says

    def load(self) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        """Run once before taking jobs so the first real job isn't slow."""

    def generate(self, inp: PredictInput) -> list[Image.Image]:
        raise NotImplementedError


class Upscaler:
    """A 4x upscaler. upscale() takes images (generate_and_upscale gives it the
    generator's raw output); upscale_input() is process_type upscale, where the
    image comes from input.image_to_upscale."""

    key: str
    name: str

    def load(self) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        self.upscale([Image.new("RGB", (256, 256), (127, 127, 127))])

    def upscale(self, images: list[Image.Image]) -> list[Image.Image]:
        raise NotImplementedError

    def upscale_input(self, inp: PredictInput) -> list[Image.Image]:
        from modelserver.images import is_url, load_upscale_input

        if not inp.image_to_upscale or not is_url(inp.image_to_upscale):
            raise ValueError("image_to_upscale must be a URL")
        return self.upscale([load_upscale_input(inp.image_to_upscale)])
