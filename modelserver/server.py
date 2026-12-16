"""Serve one loaded model on a unix socket.

The socket only appears (atomic rename) once the model is loaded and warmed up, so
the router never sees a process that isn't ready. On SIGTERM the socket is removed
first (the router stops picking this instance), the current job finishes, then the
process exits.
"""

import logging
import os
import signal
import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from modelserver import images, protocol
from modelserver.inputs import PredictInput

log = logging.getLogger(__name__)


def sd_notify(state: str) -> None:
    """Tell systemd (Type=notify) we're ready / stopping; a no-op outside systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.sendto(state.encode(), addr)


class Server:
    def __init__(self, model, slot: str, run_dir: Path, info: dict):
        self.model = model
        self.slot = slot
        self.path = run_dir / f"{model.key}-{slot}.sock"
        self.info = info
        self.lock = threading.Lock()  # one GPU job at a time per process
        self.encoder = ThreadPoolExecutor(max_workers=8)
        self.stopping = False
        self.inflight = 0  # requests received and not yet answered
        self.idle = threading.Condition()

    # --- lifecycle ---

    def serve_forever(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        for p in (tmp, self.path):
            p.unlink(missing_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(tmp))
        os.chmod(tmp, 0o660)
        sock.listen(16)
        os.rename(tmp, self.path)
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=self.stop, daemon=True).start())
        signal.signal(signal.SIGINT, lambda *_: threading.Thread(target=self.stop, daemon=True).start())
        log.info("🟢 Ready: %s (%s) on %s", self.model.name, self.slot, self.path)
        sd_notify("READY=1")
        while True:
            conn, _ = sock.accept()
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()

    def stop(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        self.path.unlink(missing_ok=True)
        sd_notify("STOPPING=1")
        log.info("🟡 Stopping model %s (%s): finishing the current job", self.model.name, self.slot)
        with self.idle:
            self.idle.wait_for(lambda: self.inflight == 0)
        log.info("🔴 Stopped model %s (%s); the router and other models keep running", self.model.name, self.slot)
        logging.shutdown()
        os._exit(0)

    # --- requests ---

    def handle(self, conn: socket.socket) -> None:
        with conn:
            while True:
                try:
                    header, blobs = protocol.recv(conn)
                except (ConnectionError, OSError):
                    return
                with self.idle:
                    if self.stopping and header.get("op") != "hello":
                        refused = True
                    else:
                        refused = False
                        self.inflight += 1
                if refused:
                    resp, out_blobs = {"ok": False, "error": "stopping", "retry": True}, []
                else:
                    try:
                        resp, out_blobs = self.dispatch(header, blobs)
                    except Exception as e:  # report to the router; it fails the job
                        log.error("Request failed: %s", traceback.format_exc())
                        resp, out_blobs = {"ok": False, "error": str(e)}, []
                try:
                    protocol.send(conn, resp, out_blobs)
                except (ConnectionError, OSError):
                    return
                finally:
                    if not refused:
                        with self.idle:
                            self.inflight -= 1
                            self.idle.notify_all()

    def dispatch(self, header: dict, blobs: list[bytes]):
        op = header.get("op")
        if op == "hello":
            return {
                "ok": True,
                **self.info,
                "stopping": self.stopping,
                "gpu_bytes": torch.cuda.memory_reserved(),
            }, []
        if op not in ("generate", "upscale"):
            return {"ok": False, "error": f"unknown op {op!r}"}, []
        if not hasattr(self.model, op):
            return {"ok": False, "error": f"{self.model.name} does not {op}"}, []

        inp = PredictInput(**header["input"])
        output = header.get("output") or {}
        fmt = output.get("format", inp.output_image_extension)
        quality = int(output.get("quality", inp.output_image_quality))

        with self.lock:
            s = time.time()
            if op == "generate":
                if inp.model != self.model.name:
                    raise ValueError(f'"{inp.model}" is not served by this process ({self.model.name})')
                out_images = self.model.generate(inp)
            else:
                if blobs:
                    src = [images.from_raw(m, b) for m, b in zip(header["images"], blobs)]
                    out_images = self.model.upscale(src)
                else:
                    out_images = self.model.upscale_input(inp)
            torch.cuda.synchronize()
            infer_ms = round((time.time() - s) * 1000)
            # GPU memory is system RAM here and only one job runs at a time across all
            # model processes, so don't let each process keep its peak cached.
            torch.cuda.empty_cache()

        s = time.time()
        if fmt == "raw":
            encoded = [images.to_raw(img) for img in out_images]
        else:
            encoded = list(
                self.encoder.map(
                    lambda img: ({"format": fmt, "width": img.width, "height": img.height},
                                 images.encode(img, fmt, quality)),
                    out_images,
                )
            )
        encode_ms = round((time.time() - s) * 1000)
        log.info(
            "🔮 %s | %s | %d image(s) %dx%d | inference %dms | encode %dms",
            op, self.model.name, len(out_images), inp.width, inp.height, infer_ms, encode_ms,
        )
        return (
            {
                "ok": True,
                "nsfw_count": 0,
                "images": [m for m, _ in encoded],
                "timings": {"inference_ms": infer_ms, "encode_ms": encode_ms},
            },
            [b for _, b in encoded],
        )
