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
    encode_packed_texture,
    encode_texture_payload,
    load_multichannel_tiff,
)


def digest(data: bytes | bytearray) -> str:
    return hashlib.sha256(data).hexdigest()


def edited_payload(path: Path, status: str, original: bytes) -> bytes:
    if status == "raw only":
        return original
    if status == "extracted":
        return path.read_bytes()
    if status == "candidate TIFF":
        packed, count = decode_texture_payload(original)
        baseline = decode_packed_texture(packed, count)
        texture = load_multichannel_tiff(path)
        if texture.shape != baseline.shape:
            raise ValueError(f"Texture dimensions or material count changed: {path}")
        changed = np.any(texture != baseline, axis=2)
        if not np.any(changed):
            return original
        encoded = encode_packed_texture(texture)
        packed[changed] = encoded[changed]
        return encode_texture_payload(packed, count)
    if status == "decoded PNG":
        width, height, fmt, channels = struct.unpack_from("<IIiI", original)
        if fmt != -1 or channels != 4:
            raise ValueError(f"Unsupported PNG payload: {path}")
        baseline = lz4.block.decompress(original[16:], uncompressed_size=width * height * 4)
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"PNG dimensions changed: {path}")
            pixels = image.convert("RGBA").tobytes()
        if pixels == baseline:
            return original
        # noinspection PyArgumentList
        return original[:16] + lz4.block.compress(
            pixels,
            store_size=False,
        )
    raise ValueError(f"Unknown extraction status: {status}")


def repack(source: Path, output: Path, mode: str = "lossless") -> None:
    if mode not in {"lossless", "modified"}:
        raise ValueError(f"Unknown mode: {mode}")
    if output.exists():
        raise FileExistsError(output)
    raw = source / "_hwrr"
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    unknown = bytes.fromhex(manifest["unknown_header"])
    if manifest["version"] != 3 or len(unknown) != 4:
        raise ValueError("Invalid HWRR v3 manifest")
    metadata = (raw / "metadata.bin").read_bytes()
    entries = manifest["entries"]
    archive = bytearray(b"HWRR\x03" + unknown)
    archive.extend(struct.pack("<I", len(metadata)))
    archive.extend(metadata)
    archive.extend(struct.pack("<I", len(entries)))
    changed_count = 0
    seen = set()
    for index, entry in enumerate(entries):
        name = entry["path"]
        path = PurePosixPath(name)
        if (
            entry["index"] != index
            or path.is_absolute()
            or not path.parts
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or path.parts[0].lower() == "_hwrr"
            or name.lower() in seen
        ):
            raise ValueError(f"Invalid manifest entry: {name}")
        seen.add(name.lower())
        size = entry["size"]
        compressed = entry["compressed_size"]
        stored = (raw / f"{index:04d}.stored").read_bytes()
        original = (raw / f"{index:04d}.payload").read_bytes()
        if not 0 <= size <= 256 * 1024**2 or len(original) != size:
            raise ValueError(f"Invalid original size: {name}")
        if len(stored) != (compressed or size) or digest(original) != entry["sha256"]:
            raise ValueError(f"Original resource integrity failure: {name}")
        decoded = lz4.block.decompress(stored, uncompressed_size=size) if compressed else stored
        if decoded != original:
            raise ValueError(f"Stored resource mismatch: {name}")
        payload = original
        if mode == "modified":
            dest = source.joinpath(*path.parts)
            if not dest.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Unsafe resource path: {name}")
            payload = edited_payload(dest, entry["status"], original)
        if payload != original:
            changed_count += 1
            # noinspection PyArgumentList
            stored = (
                (lz4.block.compress(payload, store_size=False) if compressed else payload)
                if compressed
                else payload
            )
            compressed = len(stored) if compressed else 0
        encoded_name = name.encode("utf-8")
        archive.extend(struct.pack("<I", len(encoded_name)))
        archive.extend(encoded_name)
        archive.extend(struct.pack("<BII", entry["type"], len(payload), compressed))
        archive.extend(stored)
        status = "modified" if payload != original else "preserved"

        print(f"{index + 1:3}/{len(entries)} {status:9} {name}")
    result_hash = digest(archive)
    if changed_count == 0 and result_hash != manifest["source_sha256"]:
        raise ValueError("Unchanged archive SHA-256 mismatch; output not written")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(archive)
    print(f"PASS: {len(entries)} resources, {changed_count} modified, {len(archive)} bytes")
    print(f"SHA256: {result_hash}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted directory containing _hwrr")
    parser.add_argument("output", type=Path, help="New output archive")
    parser.add_argument("--mode", choices=("lossless", "modified"), default="lossless")
    args = parser.parse_args()
    try:
        repack(args.source, args.output, args.mode)
    except (OSError, ValueError, KeyError, TypeError, struct.error, lz4.block.LZ4BlockError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
