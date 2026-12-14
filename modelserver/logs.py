import copy
import logging
import logging.handlers
import os
import queue
import sys

from modelserver.config import WORKER_NAME


def _as_root(record: logging.LogRecord) -> logging.LogRecord:
    record = copy.copy(record)
    record.name = "root"
    return record


def setup(component: str) -> None:
    """stdout (journald) always; Loki too when LOKI_URL is set. Loki pushes go
    through a queue so a slow Loki never blocks inference."""
    fmt = logging.Formatter(f"%(asctime)s - {component} - %(levelname)s - %(message)s")
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(fmt)
    handlers: list[logging.Handler] = [stdout]

    url = os.environ.get("LOKI_URL")
    if url:
        import logging_loki

        loki = logging_loki.LokiHandler(
            url=f"{url}/loki/api/v1/push",
            tags={"worker_name": WORKER_NAME, "application": "sc-worker", "component": component},
            auth=(os.environ.get("LOKI_USERNAME", ""), os.environ.get("LOKI_PASSWORD", "")),
            version="1",
        )
        # logging_loki labels each line logger=<logger name>; every Stablecog app sends
        # logger="root" and the admin logs page filters on it
        loki.addFilter(_as_root)
        handlers.append(loki)

    q: queue.Queue = queue.Queue(-1)
    listener = logging.handlers.QueueListener(q, *handlers, respect_handler_level=True)
    listener.start()
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(logging.handlers.QueueHandler(q))
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # diffusers/transformers warn about deprecations and dtype casts on every load
    for noisy in ("diffusers", "transformers", "accelerate"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
