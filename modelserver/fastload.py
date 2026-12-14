"""Load diffusers pipelines straight onto the GPU.

diffusers and transformers memory-map each weight file and copy it to the GPU one
tensor at a time. On GB10 that runs at ~0.1 GB/s. Building the modules with empty
(meta) weights and reading the safetensors files directly onto the GPU runs at
~6 GB/s, so a 4.5 GB model loads in under a second instead of ~35 s.

load_pipeline() reads any diffusers-format directory (a Hugging Face snapshot or a
directory written by save_pretrained) and gives the same modules from_pretrained()
would give with the same torch_dtype and variant. scripts/verify_fastload.py checks
that tensor for tensor.
"""

import importlib
import inspect
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import torch
from accelerate import init_empty_weights
from safetensors import safe_open

log = logging.getLogger(__name__)

_WEIGHT_RE = re.compile(
    r"^(?P<base>model|diffusion_pytorch_model)"
    r"(?:\.(?P<variant>[a-z0-9_]+))?"
    r"(?:-\d{5}-of-\d{5})?"
    r"(?:\.(?P<variant2>[a-z0-9_]+))?"
    r"\.safetensors$"
)


def weight_files(folder: Path, variant: Optional[str]) -> list[Path]:
    """The safetensors files from_pretrained would pick for this variant."""
    by_variant: dict[Optional[str], list[Path]] = {}
    for f in sorted(folder.glob("*.safetensors")):
        m = _WEIGHT_RE.match(f.name)
        if not m:
            continue
        v = m.group("variant") or m.group("variant2")
        by_variant.setdefault(v, []).append(f)
    if variant is not None and variant in by_variant:
        return by_variant[variant]
    return by_variant.get(None, [])


def _keep_fp32_names(model: torch.nn.Module, dtype: torch.dtype) -> list[str]:
    keep = list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
    if dtype == torch.float16:
        keep += list(getattr(model, "_keep_in_fp32_modules", None) or [])
    return keep


def _build_empty(library: str, cls: type, folder: Path) -> torch.nn.Module:
    with init_empty_weights(include_buffers=False):
        if library == "diffusers":
            return cls.from_config(cls.load_config(folder))
        config = cls.config_class.from_pretrained(folder)
        return cls(config)


def load_module(
    library: str,
    cls: type,
    folder: Path,
    dtype: Optional[torch.dtype],
    variant: Optional[str],
    device: str = "cuda",
) -> torch.nn.Module:
    files = weight_files(folder, variant)
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {folder} (variant={variant})")

    # The slow part (reading files onto the GPU) runs in parallel across components.
    state: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(str(f), framework="pt", device=device) as fh:
            for key in fh.keys():
                state[key] = fh.get_tensor(key)

    # init_empty_weights patches torch.nn.Module globally, not per thread, so building
    # and assigning must not overlap with another thread doing the same.
    with _BUILD_LOCK:
        return _assemble(library, cls, folder, state, dtype, device)


_BUILD_LOCK = threading.Lock()


def _assemble(library, cls, folder, state, dtype, device) -> torch.nn.Module:
    model = _build_empty(library, cls, folder)
    keep_fp32 = _keep_fp32_names(model, dtype) if dtype is not None else []
    if dtype is not None:
        for key, t in state.items():
            if t.is_floating_point():
                target = torch.float32 if any(k in key.split(".") for k in keep_fp32) else dtype
                if t.dtype != target:
                    state[key] = t.to(target)

    own = model.state_dict(keep_vars=True)
    if library == "transformers":
        state = _transformers_rename(model, state, own)
    unexpected = [k for k in state if k not in own]
    for k in unexpected:
        state.pop(k)
    result = model.load_state_dict(state, strict=False, assign=True)

    if hasattr(model, "tie_weights"):
        model.tie_weights()

    still_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if still_meta:
        raise RuntimeError(
            f"{cls.__name__} in {folder}: weights missing from checkpoint: {still_meta[:10]}"
        )
    if unexpected:
        log.debug("%s: ignored %d checkpoint keys not in the model: %s", cls.__name__, len(unexpected), unexpected[:5])
    del result

    # Buffers were built on the CPU (they're computed, not stored); move them over.
    if dtype is not None:
        for name, buf in list(model.named_buffers()):
            if buf.is_floating_point() and buf.dtype != dtype and not any(
                k in name.split(".") for k in keep_fp32
            ):
                _set_buffer(model, name, buf.to(dtype))
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


class NeedsSlowLoad(Exception):
    """The checkpoint needs tensor conversion, not just renaming."""


def _transformers_rename(model: torch.nn.Module, state: dict, own: dict) -> dict:
    """Rename checkpoint keys the way transformers' own loader does (its per-model
    rename table plus adding/stripping base_model_prefix)."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    transforms = get_model_conversion_mapping(model)
    if any(isinstance(t, WeightConverter) for t in transforms):
        raise NeedsSlowLoad(type(model).__name__)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    prefix = getattr(model, "base_model_prefix", None) or None
    out = {}
    for k, v in state.items():
        new_key, _ = rename_source_key(k, renamings, [], prefix, own)
        out[new_key] = v
    return out


def _slow_load(library: str, cls: type, folder: Path, dtype, variant, device) -> torch.nn.Module:
    kw: dict[str, Any] = {"device_map": device}
    if dtype is not None:
        kw["torch_dtype"] = dtype
    if variant is not None and weight_files(folder, variant) != weight_files(folder, None):
        kw["variant"] = variant
    model = cls.from_pretrained(folder, **kw)
    model.eval()
    model.requires_grad_(False)
    return model


def _set_buffer(model: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    *path, leaf = name.split(".")
    mod = model
    for p in path:
        mod = getattr(mod, p)
    persistent = leaf not in getattr(mod, "_non_persistent_buffers_set", set())
    mod.register_buffer(leaf, value, persistent=persistent)


def load_components(
    folder: str | Path,
    dtype: Optional[torch.dtype] = None,
    variant: Optional[str] = None,
    device: str = "cuda",
    skip: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load every component listed in model_index.json; weights straight onto the GPU."""
    folder = Path(folder)
    index = json.loads((folder / "model_index.json").read_text())
    jobs = {}
    components: dict[str, Any] = {}
    for name, spec in index.items():
        if name.startswith("_") or not isinstance(spec, list) or name in skip:
            continue
        library, cls_name = spec
        if library is None or cls_name is None:
            components[name] = None
            continue
        jobs[name] = (library, cls_name)

    def load_one(name: str):
        library, cls_name = jobs[name]
        cls = getattr(importlib.import_module(library), cls_name)
        sub = folder / name
        if isinstance(cls, type) and issubclass(cls, torch.nn.Module):
            try:
                return load_module(library, cls, sub, dtype, variant, device)
            except NeedsSlowLoad:
                log.warning("%s/%s needs tensor conversion; using the slow loader", folder.name, name)
                return _slow_load(library, cls, sub, dtype, variant, device)
        return cls.from_pretrained(sub)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(load_one, name) for name in jobs}
        for name, fut in futures.items():
            components[name] = fut.result()
    return components


def pipeline_settings(pipeline_cls: type, folder: str | Path) -> dict[str, Any]:
    """Pipeline-level settings stored in model_index.json next to the components
    (e.g. requires_aesthetics_score, force_zeros_for_empty_prompt), which
    from_pretrained passes to the pipeline's constructor."""
    index = json.loads((Path(folder) / "model_index.json").read_text())
    accepted = inspect.signature(pipeline_cls.__init__).parameters
    return {
        k: v
        for k, v in index.items()
        if not k.startswith("_") and not isinstance(v, list) and k in accepted
    }


def load_pipeline(
    pipeline_cls: type,
    folder: str | Path,
    dtype: Optional[torch.dtype] = None,
    variant: Optional[str] = None,
    device: str = "cuda",
    **overrides: Any,
):
    s = time.time()
    components = load_components(folder, dtype, variant, device, skip=tuple(overrides))
    components.update(pipeline_settings(pipeline_cls, folder))
    components.update(overrides)
    pipe = pipeline_cls(**components)
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    log.info("Loaded %s from %s in %.1fs", pipeline_cls.__name__, folder, time.time() - s)
    return pipe


def snapshot_dir(repo_id: str) -> Path:
    """Local snapshot of a cached Hugging Face repo, without touching the network."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, local_files_only=True))


# --- verification helpers (used by prepare and scripts/verify_fastload.py) ---


def tensors(module: torch.nn.Module):
    out = {f"param:{n}": p for n, p in module.named_parameters(remove_duplicate=False)}
    out.update({f"buffer:{n}": b for n, b in module.named_buffers(remove_duplicate=False)})
    return out


def compare(name: str, ref: torch.nn.Module, fast: torch.nn.Module) -> int:
    problems = 0
    if type(ref) is not type(fast):
        print(f"  {name}: class {type(ref).__name__} != {type(fast).__name__}")
        return 1
    rt, ft = tensors(ref), tensors(fast)
    if set(rt) != set(ft):
        print(f"  {name}: tensor names differ: only ref {sorted(set(rt) - set(ft))[:5]}, only fast {sorted(set(ft) - set(rt))[:5]}")
        problems += 1
    for k in sorted(set(rt) & set(ft)):
        a, b = rt[k], ft[k]
        if a.dtype != b.dtype or a.shape != b.shape:
            print(f"  {name}.{k}: {a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}")
            problems += 1
        elif not torch.equal(a.detach().cpu(), b.detach().cpu()):
            print(f"  {name}.{k}: values differ")
            problems += 1
    ref_attn = getattr(getattr(ref, "config", None), "_attn_implementation", None)
    fast_attn = getattr(getattr(fast, "config", None), "_attn_implementation", None)
    if ref_attn != fast_attn:
        print(f"  {name}: attention implementation {ref_attn} != {fast_attn}")
        problems += 1
    print(f"  {name}: {len(ft)} tensors, {'OK' if problems == 0 else f'{problems} problems'}")
    return problems
