"""fp8 weights + torch.compile, shared by the Z-Image, ERNIE and Ming servers.

On GB10 a forward pass is bound by memory bandwidth (~273 GB/s), so fp8 weights
(torchao, dynamic per-row activation scaling) halve the bytes read per step. Uncompiled
fp8 is slower than bf16 (each layer quantizes its activations in separate kernels);
torch.compile fuses that and makes it ~2x faster than bf16.

load_direct() builds the weights in place on the GPU and quantizes each transformer block
as soon as all of its tensors are in, so loading peaks at the fp8 model plus one bf16
block. (Z-Image ships its transformer in fp32: loading it whole and quantizing afterwards
would peak at ~25 GB.)

Runs in both the main venv and the Ming venv (older transformers/diffusers/torchao), so
it only uses torch, safetensors, accelerate and torchao.
"""

import glob
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
from PIL import Image
from safetensors import safe_open

log = logging.getLogger(__name__)

# Every size the website sends for these models (the "large" tier of each aspect ratio in
# the site's src/lib/ts/constants/generationSize.ts). Dynamic shapes alone don't cover
# them: in production Ming recompiled at 896x1120 and 1280x720 (80-115 s jobs) after a
# warm-up at only 1024x1024 and 608x912. Sizes that don't recompile cost one image each.
WARMUP_SIZES = [
    (1024, 1024),  # 1:1
    (896, 1120),  # 4:5
    (832, 1248),  # 2:3, the site's default
    (1248, 832),  # 3:2
    (720, 1280),  # 9:16
    (1280, 720),  # 16:9
    (1536, 640),  # 2.4:1
    (608, 912),  # 2:3 medium, the earlier warm-up size
]


def setup_compile() -> None:
    """Call before the first compiled forward."""
    import torch._inductor.config as inductor_config
    import torch.fx.experimental._config as fx_config

    # With duck shaping, width == height makes dynamo treat them as one symbol, so the
    # graph specializes on square images and every non-square size recompiles.
    fx_config.use_duck_shape = False
    # Each inductor compile worker is a full Python process; the default (one per core)
    # takes several GB of RAM next to production. The unit sets
    # TORCHINDUCTOR_COMPILE_THREADS=2; this covers runs outside systemd.
    if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
        inductor_config.compile_threads = 2


def fp8_dynamic(activation_value_lb: Optional[float] = None):
    """fp8 weights and activations, per-row scales. activation_value_lb keeps an all-zero
    activation row (padding tokens) from getting scale 0, which gives 0/0 = NaN."""
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow

    kw = {"activation_value_lb": activation_value_lb} if activation_value_lb is not None else {}
    return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow(), **kw)


def fp8_weight_only():
    from torchao.quantization import Float8WeightOnlyConfig

    return Float8WeightOnlyConfig()


# --- page cache ---


def evict(path: str | Path) -> None:
    """Drop a file's pages from the page cache. CUDA on GB10 allocates only from MemFree
    and doesn't reclaim page cache, so cached weight files make a load fail with RAM to spare."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


@contextmanager
def evicting(folder: str | Path, interval: float = 0.5):
    """Keep every file under folder out of the page cache while the block runs (for
    loaders that read files we don't control, e.g. from_pretrained)."""
    files = [f for f in glob.glob(f"{folder}/**/*", recursive=True) if os.path.isfile(f)]
    done = threading.Event()

    def loop():
        while not done.is_set():
            for f in files:
                evict(f)
            done.wait(interval)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join()
        for f in files:
            evict(f)


# --- direct loading ---


def empty_diffusers_model(cls: type, folder: str | Path) -> torch.nn.Module:
    """A diffusers model with its parameters on meta and its (computed) buffers real."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        return cls.from_config(cls.load_config(folder))


def _assign(root: torch.nn.Module, key: str, t: torch.Tensor) -> None:
    path, _, name = key.rpartition(".")
    mod = root.get_submodule(path) if path else root
    if name in mod._parameters:
        mod._parameters[name] = torch.nn.Parameter(t, requires_grad=False)
    else:
        mod._buffers[name] = t


def _keep_fp32(model: torch.nn.Module, dtype: torch.dtype) -> list[str]:
    keep = list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
    if dtype == torch.float16:
        keep += list(getattr(model, "_keep_in_fp32_modules", None) or [])
    return keep


def load_direct(
    model: torch.nn.Module,
    folder: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    qcfg=None,
    group_re: Optional[str] = None,
    filter_fn: Optional[Callable[[torch.nn.Module, str], bool]] = None,
    fix_zero_rows: bool = False,
    device: str = "cuda",
) -> torch.nn.Module:
    """Fill a model built on meta from folder/*.safetensors, tensor by tensor straight onto
    the GPU. With qcfg, each group (the part of a key group_re matches, e.g. "layers.3.")
    is quantized as soon as its last tensor is in, and everything outside the groups at
    the end. filter_fn picks the modules to quantize (default: every nn.Linear).

    fix_zero_rows: Ming's MoE experts have all-zero weight rows (pruned neurons); per-row
    fp8 gives them scale 0 and 0/0 = NaN (black images). Putting 1e-6 in one element of
    such a row avoids that and changes the output by nothing measurable.
    """
    from torchao.quantization import quantize_

    s = time.time()
    folder = str(folder)
    files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {folder}")
    own = set(model.state_dict().keys())
    rx = re.compile(group_re) if group_re else None

    def group(k: str) -> Optional[str]:
        m = rx.match(k) if rx else None
        return m.group(0) if m else None

    # count only the keys the checkpoint has, so computed buffers don't hold a group open
    left: dict[Optional[str], int] = {}
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():
                if k in own:
                    left[group(k)] = left.get(group(k), 0) + 1
    keep_fp32 = _keep_fp32(model, dtype)
    linear = filter_fn or (lambda m, fqn: isinstance(m, torch.nn.Linear))
    n = 0
    for f in files:
        with safe_open(f, framework="pt", device=device) as fh:
            for k in fh.keys():
                if k not in own:
                    continue
                t = fh.get_tensor(k)
                if t.is_floating_point():
                    target = torch.float32 if any(p in k.split(".") for p in keep_fp32) else dtype
                    t = t.to(target)
                    if fix_zero_rows and qcfg is not None and t.dim() == 2:
                        zero = t.abs().amax(dim=1) == 0
                        if zero.any():
                            t[zero, 0] = 1e-6
                _assign(model, k, t)
                n += 1
                g = group(k)
                left[g] -= 1
                if g is not None and left[g] == 0 and qcfg is not None:
                    quantize_(model.get_submodule(g.rstrip(".")), qcfg, filter_fn=filter_fn)
        evict(f)

    still_meta = [k for k, v in [*model.named_parameters(), *model.named_buffers()] if v.is_meta]
    if still_meta:
        raise RuntimeError(f"{type(model).__name__} in {folder}: weights missing from checkpoint: {still_meta[:10]}")
    if qcfg is not None:
        # everything outside the groups (embedders, final layers, a vision tower, ...)
        quantize_(model, qcfg, filter_fn=lambda m, fqn: not (rx and rx.match(fqn + ".")) and linear(m, fqn))
    # buffers built on the CPU (computed, not stored) go to the GPU as they are
    for name, buf in list(model.named_buffers()):
        if buf.device.type != torch.device(device).type:
            _assign(model, name, buf.to(device))
    model.eval()
    model.requires_grad_(False)
    torch.cuda.empty_cache()
    log.info("Loaded %d tensors from %s in %.1fs (%s)", n, Path(folder).name, time.time() - s,
             type(qcfg).__name__ if qcfg is not None else str(dtype).replace("torch.", ""))
    return model


# --- sizes ---


def round_up(width: int, height: int, multiple: int = 16) -> tuple[int, int]:
    return (width + multiple - 1) // multiple * multiple, (height + multiple - 1) // multiple * multiple


def fit(image: Image.Image, width: int, height: int) -> Image.Image:
    if image.size == (width, height):
        return image
    return image.resize((width, height), Image.Resampling.LANCZOS)


def warm(run: Callable[[str, int, int], object], prompts: Iterable[str], sizes=WARMUP_SIZES) -> None:
    """Compile every graph variant before serving: each prompt (picked to hit each guard
    the model's graph has on caption length) at each warm-up size."""
    prompts = list(prompts)
    for w, h in sizes:
        for p in prompts:
            s = time.time()
            run(p, w, h)
            log.info("Warm-up %dx%d, %d-char prompt: %.1fs", w, h, len(p), time.time() - s)
