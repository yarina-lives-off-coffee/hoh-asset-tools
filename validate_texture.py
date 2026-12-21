from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from texture_codec import (
    decode_packed_texture,
    decode_texture_payload,
    encode_packed_texture,
    encode_texture_payload,
    load_multichannel_tiff,
)

"only a validator. does not change any files. checks if your character sprites meets criteria"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texture", type=Path, help="Multichannel TIFF file")
    parser.add_argument("--reference", type=Path, help="Reference TIFF for shape comparison")
    parser.add_argument("--strict", action="store_true", help="Fail on round-trip pixel changes")
    args = parser.parse_args()

    try:
        texture = load_multichannel_tiff(args.texture)
        height, width, channels = texture.shape
        count = channels - 4
        if args.reference is not None:
            reference = load_multichannel_tiff(args.reference)
            if texture.shape != reference.shape:
                raise ValueError(f"Shape {texture.shape} differs from reference {reference.shape}.")

        packed = encode_packed_texture(texture)
        payload = encode_texture_payload(packed, count)
        restored, restored_count = decode_texture_payload(payload)
        if restored_count != count or not np.array_equal(packed, restored):
            raise ValueError("Packed payload round-trip mismatch.")
        decoded = decode_packed_texture(restored, restored_count)
        changed = int(np.count_nonzero(np.any(decoded != texture, axis=2)))
        visible = texture[..., 3] > 0
        masks = texture[..., 4:] != 0
        material = np.any(masks, axis=2)
        print("HOH ASSET TOOLS - TEXTURE VALIDATOR")
        print(f"File: {args.texture}")
        print(f"Dimensions: {width} x {height}")
        print(f"Channels: {channels} (RGBA + {count} masks)")
        print(f"Visible pixels: {np.count_nonzero(visible)}")
        print(f"Visible material pixels: {np.count_nonzero(visible & material)}")
        for index in range(count):
            pixels = np.count_nonzero(masks[..., index])
            print(f"Material {index}: {pixels} pixels" + (" (empty)" if not pixels else ""))
        print(f"Payload bytes: {len(payload)}")
        print("Packed payload round-trip: PASS")
        print(f"Editable round-trip changed pixels: {changed}")
        if changed:
            print("WARNING: Codec conversion changes pixel values (including alpha quantization).")
            if args.strict:
                raise ValueError("Strict editable round-trip failed.")
        print("Validation: PASS (codec compatibility only; not in-game validation)")
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"Validation: FAIL - {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
