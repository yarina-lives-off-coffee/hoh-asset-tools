from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inspect_texture import (
    RGBA_CHANNELS,
    analyze_alpha,
    analyze_channels,
    analyze_material_masks,
    get_material_mapping,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "builds"

CHANNEL_PATTERN = re.compile(
    r"^channel_(\d+)\.png$",
    re.IGNORECASE,
)

EXPECTED_DTYPE = np.dtype(np.uint8)


def validate_source_directory(
    directory: Path,
) -> Path:
    directory = directory.expanduser().resolve()

    if not directory.is_dir():
        raise ValueError(
            f"Source directory does not exist: {directory}"
        )

    return directory


def validate_source_file(
    source: Path,
    extension: str,
) -> Path:
    source = source.expanduser().resolve()

    if not source.is_file():
        raise ValueError(
            f"Source file does not exist: {source}"
        )

    if source.suffix.lower() != extension.lower():
        raise ValueError(
            f"Expected a {extension} file: {source}"
        )

    return source


def discover_channels(
    directory: Path,
) -> dict[int, Path]:
    directory = validate_source_directory(directory)

    channels: dict[int, Path] = {}

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue

        match = CHANNEL_PATTERN.fullmatch(path.name)

        if match is None:
            continue

        index = int(match.group(1))

        if index in channels:
            raise ValueError(
                f"Duplicate channel index {index}: "
                f"{channels[index].name} and {path.name}"
            )

        channels[index] = path

    if not channels:
        raise ValueError(
            f"No channel PNG files found in: {directory}"
        )

    return dict(sorted(channels.items()))


def validate_channel_sequence(
    channels: dict[int, Path],
    start_index: int = 0,
    expected_count: int | None = None,
) -> None:
    if not channels:
        raise ValueError(
            "Channel collection cannot be empty."
        )

    actual_indices = sorted(channels)

    if expected_count is not None:
        if expected_count <= 0:
            raise ValueError(
                "Expected channel count must be positive."
            )

        expected_indices = list(
            range(
                start_index,
                start_index + expected_count,
            )
        )

    else:
        expected_indices = list(
            range(
                start_index,
                start_index + len(actual_indices),
            )
        )

    missing = sorted(
        set(expected_indices) - set(actual_indices)
    )

    unexpected = sorted(
        set(actual_indices) - set(expected_indices)
    )

    if missing or unexpected:
        raise ValueError(
            "Invalid channel sequence. "
            f"Missing: {missing}. "
            f"Unexpected: {unexpected}."
        )


def validate_channel_dtype(
    channel: np.ndarray,
    name: str,
) -> None:
    if channel.dtype != EXPECTED_DTYPE:
        raise ValueError(
            f"{name} has unsupported data type "
            f"{channel.dtype}; expected uint8."
        )


def validate_channel_dimensions(
    channels: list[np.ndarray],
) -> tuple[int, int]:
    if not channels:
        raise ValueError(
            "No channels available for validation."
        )

    reference = channels[0]

    if reference.ndim != 2:
        raise ValueError(
            "Expected two-dimensional channel arrays."
        )

    height, width = reference.shape

    if height <= 0 or width <= 0:
        raise ValueError(
            "Channel dimensions must be positive."
        )

    for index, channel in enumerate(channels):
        if channel.ndim != 2:
            raise ValueError(
                f"Channel {index} is not two-dimensional."
            )

        if channel.shape != (height, width):
            raise ValueError(
                f"Channel {index} has dimensions "
                f"{channel.shape}; "
                f"expected {(height, width)}."
            )

        validate_channel_dtype(
            channel,
            f"Channel {index}",
        )

    return height, width


def load_channel(
    source: Path,
) -> np.ndarray:
    source = validate_source_file(
        source,
        ".png",
    )

    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError(
                f"Invalid PNG file: {source}"
            )

        if image.mode != "L":
            raise ValueError(
                f"{source.name} uses mode {image.mode}; "
                "expected 8-bit grayscale mode L."
            )

        channel = np.array(
            image,
            copy=True,
        )

    if channel.ndim != 2:
        raise ValueError(
            f"Invalid channel shape: {channel.shape}"
        )

    validate_channel_dtype(
        channel,
        source.name,
    )

    return channel


def load_rgba_texture(
    source: Path,
) -> np.ndarray:
    source = validate_source_file(
        source,
        ".png",
    )

    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError(
                f"Invalid PNG file: {source}"
            )

        if image.mode != "RGBA":
            raise ValueError(
                f"{source.name} uses mode {image.mode}; "
                "expected RGBA."
            )

        texture = np.array(
            image,
            copy=True,
        )

    if texture.ndim != 3:
        raise ValueError(
            f"Invalid RGBA texture shape: {texture.shape}"
        )

    if texture.shape[2] != RGBA_CHANNELS:
        raise ValueError(
            "RGBA texture must contain four channels."
        )

    validate_channel_dtype(
        texture,
        source.name,
    )

    return texture


def load_material_masks(
    directory: Path,
    expected_count: int | None = None,
) -> list[np.ndarray]:
    channels = discover_channels(directory)

    validate_channel_sequence(
        channels,
        start_index=RGBA_CHANNELS,
        expected_count=expected_count,
    )

    masks = [
        load_channel(path)
        for path in channels.values()
    ]

    validate_channel_dimensions(masks)

    return masks


def validate_texture_array(
    texture: np.ndarray,
) -> None:
    if texture.ndim != 3:
        raise ValueError(
            f"Invalid texture shape: {texture.shape}. "
            "Expected YXS layout."
        )

    height, width, channels = texture.shape

    if height <= 0 or width <= 0:
        raise ValueError(
            "Texture dimensions must be positive."
        )

    if channels < RGBA_CHANNELS:
        raise ValueError(
            "Texture must contain at least four channels."
        )

    validate_channel_dtype(
        texture,
        "Texture",
    )


def load_numpy_texture(
    source: Path,
) -> np.ndarray:
    source = validate_source_file(
        source,
        ".npy",
    )

    texture = np.load(
        source,
        allow_pickle=False,
    )

    validate_texture_array(texture)

    return np.ascontiguousarray(texture)


def stack_channels(
    channels: list[np.ndarray],
) -> np.ndarray:
    if len(channels) < RGBA_CHANNELS:
        raise ValueError(
            "At least four channels are required."
        )

    validate_channel_dimensions(channels)

    texture = np.stack(
        channels,
        axis=-1,
    )

    validate_texture_array(texture)

    return np.ascontiguousarray(texture)


def build_from_channels(
    directory: Path,
    expected_count: int | None = None,
) -> np.ndarray:
    channels = discover_channels(directory)

    validate_channel_sequence(
        channels,
        start_index=0,
        expected_count=expected_count,
    )

    arrays = [
        load_channel(path)
        for path in channels.values()
    ]

    return stack_channels(arrays)


def build_from_rgba(
    rgba_source: Path,
    masks_directory: Path,
    expected_material_count: int | None = None,
) -> np.ndarray:
    rgba = load_rgba_texture(rgba_source)

    masks = load_material_masks(
        masks_directory,
        expected_count=expected_material_count,
    )

    channels = [
        rgba[:, :, index]
        for index in range(RGBA_CHANNELS)
    ]

    channels.extend(masks)

    return stack_channels(channels)


def build_from_numpy(
    source: Path,
) -> np.ndarray:
    return load_numpy_texture(source)


def validate_build_texture(
    texture: np.ndarray,
    class_name: str,
) -> dict[str, Any]:
    validate_texture_array(texture)

    class_name = class_name.strip().lower()

    mapping = get_material_mapping(
        class_name,
        texture.shape[2],
    )

    if (
        mapping["known_class"]
        and not mapping["channel_count_matches"]
    ):
        raise ValueError(
            f"Invalid channel count for {class_name}. "
            f"Expected {mapping['expected_channel_count']}, "
            f"received {texture.shape[2]}."
        )

    channels = analyze_channels(
        texture,
        mapping,
    )

    alpha = analyze_alpha(texture)

    masks = analyze_material_masks(
        texture,
        mapping,
    )

    errors: list[str] = []
    warnings: list[str] = []

    if not mapping["known_class"]:
        warnings.append(
            f"No reference material mapping for {class_name}."
        )

    if alpha["visible_pixels"] == 0:
        errors.append(
            "Texture is completely transparent."
        )

    if not alpha["is_binary"]:
        warnings.append(
            "Texture contains semi-transparent pixels."
        )

    if masks["non_binary_mask_channels"]:
        warnings.append(
            "Non-binary material masks detected: "
            f"{masks['non_binary_mask_channels']}."
        )

    if masks["overlapping_pixels"] > 0:
        warnings.append(
            "Overlapping material masks detected: "
            f"{masks['overlapping_pixels']} pixels."
        )

    if masks["outside_alpha_pixels"] > 0:
        warnings.append(
            "Material masks outside visible pixels: "
            f"{masks['outside_alpha_pixels']} pixels."
        )

    if masks["non_grayscale_pixels"] > 0:
        warnings.append(
            "Masked pixels with non-grayscale RGB values: "
            f"{masks['non_grayscale_pixels']} pixels."
        )

    if texture.shape[:2] != (256, 256):
        warnings.append(
            "Texture dimensions differ from "
            "the vanilla 256x256 reference."
        )

    overall_status = (
        "FAIL"
        if errors
        else "WARNING"
        if warnings
        else "PASS"
    )

    return {
        "class_name": class_name,
        "shape": list(texture.shape),
        "dtype": str(texture.dtype),
        "raw_size_bytes": int(texture.nbytes),
        "material_mapping": mapping,
        "channels": channels,
        "alpha_analysis": alpha,
        "material_mask_analysis": masks,
        "validation": {
            "overall_status": overall_status,
            "errors": errors,
            "warnings": warnings,
        },
    }


def print_build_summary(
    report: dict[str, Any],
) -> None:
    validation = report["validation"]
    mapping = report["material_mapping"]
    alpha = report["alpha_analysis"]
    masks = report["material_mask_analysis"]

    print("\n" + "=" * 72)
    print("HOH ASSET TOOLS - BUILD SUMMARY")
    print("=" * 72)

    print(f"Class:              {report['class_name']}")
    print(f"Shape:              {report['shape']}")
    print(f"Data type:          {report['dtype']}")
    print(f"Raw size:           {report['raw_size_bytes']} bytes")
    print(
        f"Material masks:     "
        f"{mapping['actual_material_count']}"
    )
    print(
        f"Visible pixels:     "
        f"{alpha['visible_pixels']}"
    )
    print(
        f"Masked pixels:      "
        f"{masks['covered_visible_pixels']}"
    )
    print(
        f"Material coverage:  "
        f"{masks['visible_coverage_percentage']:.4f}%"
    )
    print(
        f"Empty masks:        "
        f"{masks['empty_mask_channels']}"
    )

    print("\nVALIDATION")

    for error in validation["errors"]:
        print(f"[FAIL] {error}")

    for warning in validation["warnings"]:
        print(f"[WARNING] {warning}")

    print(
        f"\nOverall status: "
        f"{validation['overall_status']}"
    )


def main() -> None:
    print("=" * 72)
    print("HOH ASSET TOOLS - TEXTURE BUILDER")
    print("=" * 72)

    print("\n1. Build from individual PNG channels")
    print("2. Build from RGBA and material masks")
    print("3. Build from NumPy array")
    print("0. Exit")

    choice = input("\nSelect build mode: ").strip()

    if choice == "0":
        return

    if choice not in {"1", "2", "3"}:
        print("[ERROR] Invalid build mode.")
        return

    class_name = (
        input("Enter character class: ")
        .strip()
        .lower()
    )

    if not class_name:
        print("[ERROR] Character class cannot be empty.")
        return

    reference_mapping = get_material_mapping(
        class_name,
        RGBA_CHANNELS,
    )

    expected_count = reference_mapping[
        "expected_channel_count"
    ]

    expected_material_count = reference_mapping[
        "expected_material_count"
    ]

    try:
        if choice == "1":
            directory = Path(
                input("Enter channel directory: ")
                .strip()
                .strip('"')
                .strip("'")
            )

            texture = build_from_channels(
                directory,
                expected_count=expected_count,
            )

        elif choice == "2":
            rgba_source = Path(
                input("Enter RGBA PNG path: ")
                .strip()
                .strip('"')
                .strip("'")
            )

            masks_directory = Path(
                input("Enter material masks directory: ")
                .strip()
                .strip('"')
                .strip("'")
            )

            texture = build_from_rgba(
                rgba_source,
                masks_directory,
                expected_material_count=expected_material_count,
            )

        else:
            source = Path(
                input("Enter NumPy source file path: ")
                .strip()
                .strip('"')
                .strip("'")
            )

            texture = build_from_numpy(source)

        report = validate_build_texture(
            texture,
            class_name,
        )

        print_build_summary(report)

        if report["validation"]["overall_status"] == "FAIL":
            print("\n[ERROR] Texture validation failed.")
            return

        print("\nTexture array successfully reconstructed.")
        print("TIFF export will be implemented in stage 2.")

    except (OSError, ValueError, TypeError) as error:
        print(f"\n[ERROR] Build failed: {error}")


if __name__ == "__main__":
    main()