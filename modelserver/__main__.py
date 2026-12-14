"""python -m modelserver <key>-<slot>     e.g. flux-a

Loads one model straight onto the GPU, warms it up, then serves it on
$SC_RUN_DIR/<key>-<slot>.sock for the router."""

import logging
import os
import sys
import time

STARTED_AT = time.time()


def main() -> None:
    if len(sys.argv) != 2 or "-" not in sys.argv[1]:
        raise SystemExit("usage: python -m modelserver <key>-<slot>   (e.g. flux-a)")
    key, slot = sys.argv[1].rsplit("-", 1)

    from modelserver import logs

    logs.setup(f"{key}-{slot}")
    log = logging.getLogger("modelserver")

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.set_grad_enabled(False)

    from modelserver import config, models
    from modelserver.server import Server

    model = models.create(key)
    log.info("🟡 Loading %s (%s)", model.name, slot)
    s = time.time()
    model.load()
    torch.cuda.synchronize()
    load_s = time.time() - s
    s = time.time()
    model.warmup()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    warm_s = time.time() - s
    log.info(
        "✅ Loaded %s in %.1fs, warmed up in %.1fs (%.1f GB on GPU, process start to ready %.1fs)",
        model.name, load_s, warm_s, torch.cuda.memory_allocated() / 1e9, time.time() - STARTED_AT,
    )

    info = {
        "key": key,
        "slot": slot,
        "name": model.name,
        "pid": os.getpid(),
        "started_at": STARTED_AT,
        "ready_at": time.time(),
        "load_seconds": round(load_s, 2),
        "version": config.code_version(),
    }
    Server(model, slot, config.RUN_DIR, info).serve_forever()


if __name__ == "__main__":
    main()
