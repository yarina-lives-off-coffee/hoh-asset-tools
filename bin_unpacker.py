import argparse
import hashlib
import json
import struct
from pathlib import Path, PurePosixPath

import lz4.block
import numpy as np
from PIL import Image

from texture_codec import (
    decode_packed_texture,
    decode_texture_payload,
    export_multichannel_tiff,
)


def unpack(source: Path, output: Path) -> None:
    blob = source.read_bytes()
    pos = 0

    def take(byte_count: int) -> bytes:
        nonlocal pos
        if byte_count < 0 or pos + byte_count > len(blob):
            raise ValueError(f"Truncated archive at {pos:#x}")
        chunk = blob[pos : pos + byte_count]
        pos += byte_count
        return chunk

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    if take(5) != b"HWRR\x03":
        raise ValueError("Only HWRR v3 is supported")
    unknown = take(4)
    metadata = take(u32())
    count = u32()
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / "_hwrr"
    raw_dir.mkdir()
    (raw_dir / "metadata.bin").write_bytes(metadata)
    entries = []
    seen = set()
    for i in range(count):
        offset = pos
        name = take(u32()).decode("utf-8")
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or not path.parts
            or path.parts[0].lower() == "_hwrr"
            or name.lower() in seen
        ):
            raise ValueError(f"Unsafe or duplicate path: {name}")
        seen.add(name.lower())
        kind, size, compressed = struct.unpack("<BII", take(9))
        if size > 256 * 1024**2:
            raise ValueError("Resource exceeds safety limit")
        stored = take(compressed or size)
        data = lz4.block.decompress(stored, uncompressed_size=size) if compressed else stored
        if len(data) != size:
            raise ValueError(f"Size mismatch: {name}")
        (raw_dir / f"{i:04d}.stored").write_bytes(stored)
        (raw_dir / f"{i:04d}.payload").write_bytes(data)
        dest = output.joinpath(*path.parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        status = "raw only"
        if kind == 1:
            dest.write_bytes(data)
            status = "extracted"
        elif kind == 3:
            if len(data) < 12:
                raise ValueError(f"Truncated texture header: {name}")
            w, h, fmt = struct.unpack_from("<IIi", data)
            if not (0 < w * h <= 16_777_216):
                raise ValueError(f"Invalid texture dimensions: {name}")
            if fmt == -1 and path.suffix.lower() == ".png":
                if len(data) < 16:
                    raise ValueError(f"Truncated PNG header: {name}")
                channels = struct.unpack_from("<I", data, 12)[0]
                if channels == 4:
                    pixels = lz4.block.decompress(data[16:], uncompressed_size=w * h * 4)
                    Image.frombytes("RGBA", (w, h), pixels).save(dest)
                    status = "decoded PNG"
            elif path.suffix.lower() in {".tif", ".tiff"}:
                packed, material_count = decode_texture_payload(data)
                np.save(raw_dir / f"{i:04d}.npy", packed)
                texture = decode_packed_texture(packed, material_count)
                export_multichannel_tiff(dest, texture)
                status = "candidate TIFF"
        entries.append(
            {
                "index": i,
                "path": name,
                "type": kind,
                "offset": offset,
                "size": size,
                "compressed_size": compressed,
                "status": status,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        print(f"{i + 1:3}/{count} {status:15} {name}")
    if pos != len(blob):
        raise ValueError(f"Unexpected trailing bytes: {len(blob) - pos}")
    manifest = {
        "version": 3,
        "unknown_header": unknown.hex(),
        "source_sha256": hashlib.sha256(blob).hexdigest(),
        "entries": entries,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"PASS: {count} resources, {pos} bytes consumed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    unpack(args.source, args.output)
