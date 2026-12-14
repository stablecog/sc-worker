"""Wire format between the router and a model process (over a unix socket).

A message is: u32 big-endian header length, the header as UTF-8 JSON, then the
binary blobs listed in header["blobs"] (their lengths), back to back.

Requests:  {"op": "hello"}
           {"op": "generate", "input": {...job input...}, "output": {"format": "jpeg"|"png"|"webp"|"raw", "quality": 90}}
           {"op": "upscale",  "input": {...}, "output": {...}, "images": [{"format": "raw", "width": w, "height": h}, ...]}
              (images come as blobs; with no images, input.image_to_upscale is downloaded)
Responses: {"ok": true, ...} or {"ok": false, "error": "..."}; images as blobs, described in header["images"].
"""

import json
import socket
import struct

_LEN = struct.Struct(">I")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("connection closed")
        got += r
    return bytes(buf)


def recv(sock: socket.socket) -> tuple[dict, list[bytes]]:
    (n,) = _LEN.unpack(_recv_exact(sock, 4))
    header = json.loads(_recv_exact(sock, n))
    blobs = [_recv_exact(sock, size) for size in header.get("blobs", [])]
    return header, blobs


def send(sock: socket.socket, header: dict, blobs: list[bytes] = ()) -> None:
    header = dict(header)
    header["blobs"] = [len(b) for b in blobs]
    data = json.dumps(header).encode()
    sock.sendall(_LEN.pack(len(data)) + data)
    for b in blobs:
        sock.sendall(b)
