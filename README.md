# sc-worker (GB10 / DGX Spark, native)

Stablecog's image worker, running natively under systemd on a DGX Spark.

```
RabbitMQ ──> sc-router@a ──unix sockets──> sc-model@flux-a, sc-model@sd3-a, ...
              (Rust)                        (Python, one model each)
                └── S3 uploads, webhooks, Loki
```

- **Model processes** (`modelserver/`, `python -m modelserver <key>-<slot>`): one per model,
  loaded straight from safetensors onto the GPU (seconds, not minutes), serving
  `run/<key>-<slot>.sock`. The socket appears only when the model is ready and disappears
  the moment it starts stopping; a stopping process finishes its running job first.
- **Router** (`router/`): consumes the single job queue (small prefetch, priority order),
  runs one job at a time on the model processes, and uploads and sends webhooks in the
  background while the next job runs. Jobs for a model that is being swapped or restarted
  wait for it instead of failing. `GET 127.0.0.1:13339/status` (slot b: 13340).
- Every model and the router have two slots (a/b), so a fresh instance comes up before the
  old one goes away: swapping a model, adding one or deploying new code costs no downtime
  and loads only what changed.

## Running it

```
scctl status                 # units, router state, model memory, free memory
scctl deploy [--all]         # from a clean checkout: install this commit, swap only what changed
scctl swap <key>|router      # replace one model process (or the router) with a fresh one
scctl add <key> [name]       # start serving a model (and add it to models.conf)
scctl remove <key>
scctl up | down
scctl logs [<key>|router]
```

A swap starts the new instance next to the old one when memory allows, and otherwise
stops the old one first (that model's jobs wait meanwhile; nothing fails).

Layout under `/home/stablecog/sc-worker`: `.env` (secrets, see `.env.example`),
`models.conf` (`key=Name` per served model), `current -> releases/<sha>`
(`app/`, `bin/sc-router`, `venv -> venvs/<requirements hash>`, and `venv-<key>` for a model
with its own `requirements-<key>.txt`), `run/` (sockets), `cache/inductor` (torch.compile cache),
`hf/` (Hugging Face cache), `models/` (prepared models, e.g. `python -m modelserver.prepare sd3`).

## Models

| key | input.model | notes |
| --- | --- | --- |
| flux | FLUX.1 | FLUX.1-schnell, bf16, max 4 steps |
| sd3 | Stable Diffusion 3 | prepared once from the single-file checkpoint |
| ssd1b | SSD-1B | with the SDXL refiner |
| kandinsky | Kandinsky 2.2 | |
| nomos2 | Nomos2 | 4x upscaler, ~5 s for 1024 → 4096 |
| upscaler | AuraSR | 4x upscaler, ~50 s for 1024 → 4096 (being retired) |
| zimage | Z-Image Turbo | fp8 + torch.compile, 9 steps, ~6 s at 1024², ~17 GB (not enabled yet) |
| ernie | ERNIE-Image Turbo | fp8 + torch.compile, 8 steps, no prompt enhancer, ~9 s, ~18.5 GB (not enabled yet) |
| ming | Ming Image 0.2 | fp8 + torch.compile, 12 steps, renders ~1 MP and resizes, ~13 s, ~32 GB; own venv (`requirements-ming.txt`) (not enabled yet) |

The fp8 models (`modelserver/fp8.py`) compile their transformer during warm-up, before the
process reports ready: ~10 minutes with an empty compile cache, under 3 minutes with a warm one.

Upscale jobs (`process_type` upscale, generate_and_upscale) name their upscaler in
`input.upscale_model`, the `name_in_worker` of the upscale model in the database.
