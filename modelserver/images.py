"""Image helpers: downloading inputs, cropping, and encoding outputs exactly as the old worker did."""

from io import BytesIO
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps

MAX_UPSCALE_INPUT_BYTES = 8 * 1024 * 1024


def download_image(url: str) -> Image.Image:
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        raise Exception(f"Failed to download image from {url}")
    return Image.open(BytesIO(response.content)).convert("RGB")


def download_and_fit_image(url: str, width: int, height: int) -> Image.Image:
    image = download_image(url)
    if image.width == width and image.height == height:
        return image
    return ImageOps.fit(image, (width, height))


def load_upscale_input(url: str, timeout: int = 10) -> Image.Image:
    """Same checks the old upscaler did on image_to_upscale."""
    if not url or not urlparse(url).scheme:
        raise ValueError("Invalid URL")
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("image/"):
        raise ValueError(f"URL does not point to an image (Content-Type: {content_type})")
    if len(response.content) > MAX_UPSCALE_INPUT_BYTES:
        raise ValueError(
            f"Image size ({len(response.content)} bytes) exceeds maximum allowed size ({MAX_UPSCALE_INPUT_BYTES} bytes)"
        )
    return Image.open(BytesIO(response.content))


def is_url(value: str) -> bool:
    try:
        r = urlparse(value)
        return all([r.scheme, r.netloc])
    except ValueError:
        return False


def crop_images(images: list[Image.Image], width: int, height: int) -> list[Image.Image]:
    out = []
    for image in images:
        w, h = image.size
        if w < width or h < height:
            out.append(image)
            continue
        left, top = (w - width) / 2, (h - height) / 2
        out.append(image.crop((left, top, left + width, top + height)))
    return out


CONTENT_TYPES = {"jpeg": "image/jpeg", "jpg": "image/jpeg", "png": "image/png", "webp": "image/webp"}


def encode(image: Image.Image, extension: str, quality: int) -> bytes:
    """Same conversion the old upload step did before uploading."""
    if extension == "jpeg":
        image = image.convert("RGB")
    buf = BytesIO()
    image.save(buf, format=extension.upper(), quality=quality)
    return buf.getvalue()


def to_raw(image: Image.Image) -> tuple[dict, bytes]:
    image = image.convert("RGB")
    return {"format": "raw", "width": image.width, "height": image.height}, image.tobytes()


def from_raw(meta: dict, data: bytes) -> Image.Image:
    return Image.frombytes("RGB", (meta["width"], meta["height"]), data)
