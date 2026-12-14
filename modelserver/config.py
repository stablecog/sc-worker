import os
import subprocess
from pathlib import Path

SC_HOME = Path(os.environ.get("SC_HOME", "/home/stablecog/sc-worker"))
RUN_DIR = Path(os.environ.get("SC_RUN_DIR", SC_HOME / "run"))
PREPARED_DIR = Path(os.environ.get("SC_PREPARED_DIR", SC_HOME / "models"))
WORKER_NAME = os.environ.get("WORKER_NAME", "spark")


def code_version() -> str:
    """The deployed app dir has a VERSION file (written by scctl deploy); a checkout has git."""
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    if version_file.exists():
        return version_file.read_text().strip()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return os.environ.get("SC_VERSION", "unknown")
