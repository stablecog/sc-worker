"""Check that fastload gives exactly what from_pretrained gives.

Loads a pipeline both ways (reference on the CPU, fastload on the GPU) and compares
every parameter and buffer of every module: dtype, shape and values, exactly.

    python scripts/verify_fastload.py ssd1b|refiner|kandinsky-prior|kandinsky-decoder|sd3|flux
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modelserver import fastload  # noqa: E402
from modelserver.fastload import compare  # noqa: E402

CASES = {
    "ssd1b": ("StableDiffusionXLPipeline", "segmind/SSD-1B", torch.float16, "fp16", {"add_watermarker": False}),
    "refiner": ("StableDiffusionXLImg2ImgPipeline", "stabilityai/stable-diffusion-xl-refiner-1.0", torch.float16, "fp16", {"add_watermarker": False}),
    "kandinsky-prior": ("KandinskyV22PriorPipeline", "kandinsky-community/kandinsky-2-2-prior", torch.float16, None, {}),
    "kandinsky-decoder": ("KandinskyV22Pipeline", "kandinsky-community/kandinsky-2-2-decoder", torch.float16, None, {}),
    "flux": ("FluxPipeline", "black-forest-labs/FLUX.1-schnell", torch.bfloat16, None, {}),
}


def main(case: str) -> int:
    import diffusers

    cls_name, repo, dtype, variant, extra = CASES[case]
    cls = getattr(diffusers, cls_name)
    folder = fastload.snapshot_dir(repo)

    s = time.time()
    fast = fastload.load_pipeline(cls, folder, dtype=dtype, variant=variant, **extra)
    print(f"fastload: {time.time() - s:.1f}s")

    s = time.time()
    kw = {"torch_dtype": dtype, **extra}
    if variant:
        kw["variant"] = variant
    ref = cls.from_pretrained(folder, **kw)
    print(f"from_pretrained (CPU): {time.time() - s:.1f}s")

    problems = 0
    for name, ref_c in ref.components.items():
        fast_c = fast.components.get(name)
        if isinstance(ref_c, torch.nn.Module):
            problems += compare(name, ref_c, fast_c)
        elif type(ref_c) is not type(fast_c):
            print(f"  {name}: {type(ref_c).__name__} != {type(fast_c).__name__}")
            problems += 1
    ref_cfg = {k: v for k, v in ref.config.items() if not k.startswith("_") and not isinstance(v, (list, tuple))}
    fast_cfg = {k: v for k, v in fast.config.items() if not k.startswith("_") and not isinstance(v, (list, tuple))}
    if ref_cfg != fast_cfg:
        print(f"  pipeline settings differ: {ref_cfg} != {fast_cfg}")
        problems += 1
    else:
        print(f"  pipeline settings: {ref_cfg} OK")
    print("RESULT", case, "OK" if problems == 0 else f"{problems} PROBLEMS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
