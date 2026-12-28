"""Bounded local attachments for a single action request."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import struct
import zlib

MAX_IMAGE_BYTES = 1024 * 1024
MAX_IMAGES = 2


@dataclass(frozen=True)
class Image:
    mime: str
    width: int
    height: int
    data: bytes = field(repr=False)


def _capture(root: Path, path: Path) -> bytes:
    # Pin every component so a link swap cannot redirect the read.
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe local image reads unavailable")
    if path.is_absolute():
        path = path.relative_to(root)
    if ".." in path.parts or not path.name:
        raise ValueError("use a path inside the workspace")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as stack:
        parent = None
        for component in (root, *path.parts[:-1]):
            parent = os.open(component, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(path.name, flags, dir_fd=parent)
        stack.callback(os.close, fd)
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= MAX_IMAGE_BYTES:
            raise ValueError("expected a regular file of 1 byte to 1 MiB")
        with open(fd, "rb", buffering=0, closefd=False) as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        if len(data) != meta.st_size:
            raise ValueError("file size changed during read")
        return data


def _dimensions(width: int, height: int) -> None:
    if not (0 < width <= 4096 and 0 < height <= 4096 and width * height <= 4194304):
        raise ValueError("image exceeds dimension limits or has zero area")


def _png(data: bytes) -> tuple[int, int]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG signature")
    pos = 8
    compressed = bytearray()
    palette = ended = False
    while pos + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + size
        if end + 4 > len(data) or zlib.crc32(data[pos+4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("invalid PNG chunk or checksum")
        if not kind.isalpha() or not kind[2:3].isupper():
            raise ValueError("invalid PNG chunk type")
        body = data[pos+8:end]
        if pos == 8:
            if kind != b"IHDR" or size != 13:
                raise ValueError("missing PNG header")
            w, h, depth, color, method, filtering, interlace = struct.unpack(">IIBBBBB", body)
            _dimensions(w, h)
            depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
            if depth not in depths.get(color, ()) or method or filtering or interlace:
                raise ValueError("unsupported PNG header")
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
            stride = 1 + (w * depth * channels + 7) // 8
        elif kind == b"PLTE":
            if palette or compressed or color in (0, 4) or not 0 < size <= 768 or size % 3:
                raise ValueError("invalid palette")
            if color == 3 and size > 3 * (1 << depth):
                raise ValueError("palette exceeds bit depth")
            palette = True
        elif kind == b"IDAT":
            if ended or (color == 3 and not palette):
                raise ValueError("invalid PNG chunk order")
            compressed.extend(body)
        elif kind == b"IEND":
            if size or end + 4 != len(data) or not compressed:
                break
            decoder = zlib.decompressobj()
            rows = decoder.decompress(compressed, stride * h + 1)
            if decoder.eof and not decoder.unused_data and len(rows) == stride * h and max(rows[::stride]) <= 4:
                return w, h
            break
        elif kind in (b"acTL", b"fcTL", b"fdAT") or not kind[:1].islower():
            raise ValueError("unsupported PNG chunk")
        elif compressed:
            ended = True
        pos = end + 4
    raise ValueError("invalid PNG data")


def _jpeg(data: bytes) -> tuple[int, int]:
    """Check baseline single-scan framing without decoding entropy-coded pixels."""
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("invalid JPEG signature or ending")
    pos = 2
    components = 0
    tables = set()
    while pos + 4 <= len(data) and data[pos] == 255:
        marker = data[pos + 1]
        size = int.from_bytes(data[pos+2:pos+4], "big")
        end = pos + 2 + size
        if size < 2 or end > len(data) - 2:
            break
        body = data[pos+4:end]
        if marker == 0xC0:
            if components or len(body) < 6 or body[0] != 8:
                break
            h, w, components = struct.unpack_from(">HHB", body, 1)
            _dimensions(w, h)
            if components not in (1, 3, 4) or size != 8 + 3 * components:
                break
        elif marker in (0xDB, 0xC4):
            if size < (67 if marker == 0xDB else 20):
                break
            tables.add(marker)
        elif marker == 0xDA:
            if not components or len(tables) != 2 or size != 6 + 2 * components or body[0] != components:
                break
            scan = data[end:-2]
            if not scan or body[-3:] != b"\x00\x3f\x00":
                break
            for i, byte in enumerate(scan):
                if byte == 255 and (i + 1 == len(scan) or (scan[i+1] and not 208 <= scan[i+1] <= 215)):
                    raise ValueError("invalid JPEG scan")
            return w, h
        elif marker not in (0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            break
        pos = end
    raise ValueError("invalid or unsupported JPEG scan")


def read_image(root: Path, path: Path) -> Image:
    suffix = path.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg"):
        raise ValueError("unsupported image type")
    data = _capture(root, path)
    if suffix == ".png":
        try:
            return Image("image/png", *_png(data), data)
        except zlib.error:
            raise ValueError("invalid PNG compression") from None
    return Image("image/jpeg", *_jpeg(data), data)
