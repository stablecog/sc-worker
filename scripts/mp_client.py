"""Talk to a model process directly (testing / benchmarking).

    python scripts/mp_client.py <socket> hello
    python scripts/mp_client.py <socket> generate '<input json>' [out_dir] [format]
    python scripts/mp_client.py <socket> upscale '<input json>' [out_dir] [format] [image files...]
"""

import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modelserver import protocol  # noqa: E402


def call(path: str, header: dict, blobs=()):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(path)
        t = time.time()
        protocol.send(s, header, list(blobs))
        resp, out = protocol.recv(s)
        return resp, out, time.time() - t


def main():
    path, op = sys.argv[1], sys.argv[2]
    if op == "hello":
        print(json.dumps(call(path, {"op": "hello"})[0], indent=1))
        return
    inp = json.loads(sys.argv[3])
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    fmt = sys.argv[5] if len(sys.argv) > 5 else inp.get("output_image_extension", "jpeg")
    header = {"op": op, "input": inp, "output": {"format": fmt, "quality": inp.get("output_image_quality", 90)}}
    blobs = []
    if op == "upscale" and len(sys.argv) > 6:
        from PIL import Image
        from modelserver.images import to_raw

        metas = []
        for f in sys.argv[6:]:
            m, b = to_raw(Image.open(f))
            metas.append(m)
            blobs.append(b)
        header["images"] = metas
    resp, images, wall = call(path, header, blobs)
    print(json.dumps({**resp, "wall_ms": round(wall * 1000)}))
    if out_dir and resp.get("ok"):
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, (meta, data) in enumerate(zip(resp["images"], images)):
            ext = "rgb" if meta["format"] == "raw" else meta["format"]
            (out_dir / f"{i}.{ext}").write_bytes(data)


if __name__ == "__main__":
    main()
