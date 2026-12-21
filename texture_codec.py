from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import tifffile

MAX_MATERIALS = 8  # 24 shader colors, three per material
MAX_PIXELS = 16_777_216
HEADER = struct.Struct("<IIi")


def _validate_array(texture: np.ndarray) -> None:
    if not isinstance(texture, np.ndarray) or texture.dtype != np.uint8:
        raise ValueError("Expected a uint8 NumPy array.")
    if texture.ndim != 3:
        raise ValueError("Expected an H x W x C array.")
    height, width = texture.shape[:2]
    if not 0 < height * width <= MAX_PIXELS:
        raise ValueError("Invalid texture dimensions.")


def _validate_count(material_count: int) -> None:
    if not 1 <= material_count <= MAX_MATERIALS:
        raise ValueError("Material count must be between 1 and 8.")


def validate_packed_texture(packed: np.ndarray, material_count: int = 5) -> None:
    _validate_count(material_count)
    _validate_array(packed)
    if packed.shape[2] != 4:
        raise ValueError("Packed textures require four channels.")
    material = packed[..., 3] >= 128
    if np.any(packed[..., 1][material] >= material_count):
        raise ValueError("Material index outside the configured range.")


def validate_multichannel_texture(texture: np.ndarray) -> None:
    _validate_array(texture)
    _validate_count(texture.shape[2] - 4)
    masks = texture[..., 4:]
    if np.any((masks != 0) & (masks != 255)):
        raise ValueError("Material masks must be binary (0 or 255).")
    if np.any(np.count_nonzero(masks, axis=2) > 1):
        raise ValueError("Overlapping material masks are unsupported.")
    material = np.any(masks != 0, axis=2)
    rgb = texture[..., :3][material]
    if np.any(rgb != rgb[:, :1]):
        raise ValueError("Material pixels must use grayscale RGB.")


def decode_packed_texture(packed: np.ndarray, material_count: int = 5) -> np.ndarray:
    """Reconstruct editable RGBA and binary masks; not original TIFF bytes."""
    validate_packed_texture(packed, material_count)
    texture = np.zeros((*packed.shape[:2], 4 + material_count), dtype=np.uint8)
    material = packed[..., 3] >= 128
    texture[..., :3] = packed[..., :3]
    texture[..., :3][material] = packed[..., 0][material, None]
    alpha = packed[..., 3].astype(np.int16)
    # Shader alpha is 2*a or 2*a-255. Map opaque direct pixels to 255.
    texture[..., 3] = np.where(material, 2 * alpha - 255, 2 * alpha)
    texture[..., 3][alpha == 127] = 255
    for index in range(material_count):
        texture[..., 4 + index] = (material & (packed[..., 1] == index)) * 255
    return texture


def encode_packed_texture(texture: np.ndarray) -> np.ndarray:
    """Experimental inverse; alpha is quantized and unused B is canonicalized."""
    validate_multichannel_texture(texture)
    masks = texture[..., 4:]
    material = np.any(masks != 0, axis=2)
    packed = np.zeros((*texture.shape[:2], 4), dtype=np.uint8)
    packed[..., :3] = texture[..., :3]
    packed[..., 1][material] = np.argmax(masks, axis=2)[material]
    packed[..., 2][material] = 0
    alpha = texture[..., 3].astype(np.uint16)
    packed[..., 3] = np.where(material, 128 + alpha // 2, alpha // 2)
    return packed


def decode_texture_payload(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode the observed 12-byte multicolor header, not PNG payloads."""
    if len(payload) < HEADER.size:
        raise ValueError("Truncated texture header.")
    width, height, material_count = HEADER.unpack_from(payload)
    _validate_count(material_count)
    if not 0 < width * height <= MAX_PIXELS:
        raise ValueError("Invalid payload dimensions.")
    if len(payload) != HEADER.size + width * height * 4:
        raise ValueError("Unexpected texture payload length.")
    packed = np.frombuffer(payload, dtype=np.uint8, offset=HEADER.size)
    packed = packed.reshape(height, width, 4).copy()
    validate_packed_texture(packed, material_count)
    return packed, material_count


def encode_texture_payload(packed: np.ndarray, material_count: int = 5) -> bytes:
    """Serialize the observed multicolor payload; no outer LZ4 compression."""
    validate_packed_texture(packed, material_count)
    height, width = packed.shape[:2]
    return HEADER.pack(width, height, material_count) + packed.tobytes()


def load_multichannel_tiff(path: str | Path) -> np.ndarray:
    texture = tifffile.imread(path)
    validate_multichannel_texture(texture)
    return texture


def export_multichannel_tiff(path: str | Path, texture: np.ndarray) -> None:
    validate_multichannel_texture(texture)
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        destination,
        texture,
        photometric="rgb",
        planarconfig="contig",
        extrasamples=[2] + [0] * (texture.shape[2] - 4),
        metadata=None,
    )
    if not np.array_equal(tifffile.imread(destination), texture):
        raise ValueError("TIFF read-back mismatch.")


def analyze_packed_texture(packed: np.ndarray, material_count: int = 5) -> dict:
    validate_packed_texture(packed, material_count)
    material = packed[..., 3] >= 128
    height, width = packed.shape[:2]
    return {
        "width": width,
        "height": height,
        "material_count": material_count,
        "transparent_pixels": int(np.count_nonzero(packed[..., 3] == 0)),
        "direct_visible_pixels": int(np.count_nonzero(~material & (packed[..., 3] > 0))),
        "material_pixels": int(np.count_nonzero(material)),
        "material_pixel_counts": [
            int(np.count_nonzero(material & (packed[..., 1] == index)))
            for index in range(material_count)
        ],
    }
