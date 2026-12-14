"""One model per process. A key names the process (sc-model@<key>-<slot>), a name is
what jobs ask for in input.model."""

import importlib

# key -> (module, class)
REGISTRY = {
    "flux": ("modelserver.models.flux", "Flux"),
    "sd3": ("modelserver.models.sd", "SD3"),
    "ssd1b": ("modelserver.models.sd", "SSD1B"),
    "kandinsky": ("modelserver.models.kandinsky", "Kandinsky22"),
    "upscaler": ("modelserver.models.upscaler", "AuraSRUpscaler"),
}


def create(key: str):
    if key not in REGISTRY:
        raise SystemExit(f"Unknown model key {key!r}; known: {', '.join(REGISTRY)}")
    module, cls = REGISTRY[key]
    return getattr(importlib.import_module(module), cls)()
