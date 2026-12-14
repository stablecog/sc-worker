"""One-time conversion of checkpoints that aren't already in diffusers format.

    python -m modelserver.prepare sd3
    python -m modelserver.prepare nomos2    (just downloads its weights)

SD3 ships as one original-format file; diffusers converts it on every load. This
converts it once (same call and dtype the old worker used), saves it in diffusers
format under $SC_PREPARED_DIR/sd3, then fast-loads the saved copy and checks it
matches the converted model tensor for tensor. Writes to a temp dir and renames,
so a half-written copy is never picked up.
"""

import gc
import logging
import shutil
import sys
import time

import torch

from modelserver import fastload
from modelserver.config import PREPARED_DIR

log = logging.getLogger("prepare")

SD3_SINGLE_FILE = (
    "https://huggingface.co/stabilityai/stable-diffusion-3-medium/blob/main/"
    "sd3_medium_incl_clips_t5xxlfp8.safetensors"
)


def prepare_sd3() -> None:
    from diffusers import StableDiffusion3Pipeline

    out = PREPARED_DIR / "sd3"
    tmp = PREPARED_DIR / "sd3.tmp"
    shutil.rmtree(tmp, ignore_errors=True)

    s = time.time()
    ref = StableDiffusion3Pipeline.from_single_file(SD3_SINGLE_FILE, torch_dtype=torch.float16)
    log.info("Converted single file in %.1fs", time.time() - s)
    ref.save_pretrained(tmp, safe_serialization=True)
    log.info("Saved to %s", tmp)

    problems = 0
    for name, ref_c in ref.components.items():
        if not isinstance(ref_c, torch.nn.Module):
            continue
        # check one component at a time to keep peak memory low
        comps = fastload.load_components(tmp, dtype=torch.float16, skip=tuple(n for n in ref.components if n != name))
        problems += fastload.compare(name, ref_c, comps[name])
        del comps
        gc.collect()
        torch.cuda.empty_cache()
    fast_settings = fastload.pipeline_settings(type(ref), tmp)
    ref_settings = {k: v for k, v in ref.config.items() if k in fast_settings or (not k.startswith("_") and not isinstance(v, (list, tuple)))}
    if ref_settings != fast_settings:
        log.error("Pipeline settings differ: %s != %s", ref_settings, fast_settings)
        problems += 1
    if problems:
        raise SystemExit(f"Prepared SD3 does not match the converted model ({problems} problems); not installing it")

    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    log.info("✅ Prepared %s", out)


def prepare_nomos2() -> None:
    """Download the Nomos2 upscaler weights into the HF cache (run without HF_HUB_OFFLINE)."""
    from huggingface_hub import hf_hub_download

    from modelserver.models.nomos import REPO, WEIGHTS

    log.info("✅ %s", hf_hub_download(REPO, WEIGHTS))


PREPARERS = {"sd3": prepare_sd3, "nomos2": prepare_nomos2}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if len(sys.argv) != 2 or sys.argv[1] not in PREPARERS:
        raise SystemExit(f"usage: python -m modelserver.prepare {'|'.join(PREPARERS)}")
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    PREPARERS[sys.argv[1]]()


if __name__ == "__main__":
    main()
