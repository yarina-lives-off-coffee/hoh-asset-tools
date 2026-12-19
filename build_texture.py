from __future__ import annotations

import hashlib
import io
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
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

SUPPORTED_TIFF_EXTENSIONS = {".tif", ".tiff"}

TIFF_BYTE_ORDER = "<"
TIFF_PHOTOMETRIC = "RGB"
TIFF_PLANAR_CONFIGURATION = "CONTIG"
TIFF_COMPRESSION = "NONE"

TIFF_ALPHA_SAMPLE = 2
TIFF_MATERIAL_SAMPLE = 0

MAX_MATERIAL_CHANNELS = 8
MAX_TEXTURE_CHANNELS = RGBA_CHANNELS + MAX_MATERIAL_CHANNELS

TIFF_HEADER_SIZE = 8
TIFF_MAGIC_NUMBER = 42
BIGTIFF_MAGIC_NUMBER = 43

TIFF_IFD_ENTRY_SIZE = 12

TIFF_LITTLE_ENDIAN = b"II"
TIFF_BIG_ENDIAN = b"MM"

TIFF_COMPRESSION_NONE = 1
TIFF_PHOTOMETRIC_RGB = 2
TIFF_PLANAR_CONTIG = 1
TIFF_SAMPLE_FORMAT_UINT = 1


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


def validate_output_file(
            destination: Path,
            overwrite: bool = False,
    ) -> Path:
        destination = destination.expanduser().resolve()

        if destination.suffix.lower() not in SUPPORTED_TIFF_EXTENSIONS:
            raise ValueError(
                "Output file must use a .tif or .tiff extension."
            )

        if destination.exists():
            if not destination.is_file():
                raise ValueError(
                    f"Output path is not a file: {destination}"
                )

            if not overwrite:
                raise FileExistsError(
                    f"Output file already exists: {destination}"
                )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        return destination


def get_output_file(
            class_name: str,
    ) -> Path:
        if re.fullmatch(r"[a-z0-9_-]+", class_name) is None:
            raise ValueError(
                "Character class contains invalid filename characters."
            )

        default_destination = (
                OUTPUT_DIR / f"{class_name}_rebuilt.tif"
        )

        print("\nOUTPUT CONFIGURATION")
        print(f"Default output: {default_destination}")

        user_input = (
            input("Enter output TIFF path [Enter for default]: ")
            .strip()
            .strip('"')
            .strip("'")
        )

        if user_input:
            return Path(user_input).expanduser().resolve()

        return default_destination


def get_extra_samples(
            channel_count: int,
    ) -> tuple[int, ...]:
        if channel_count < RGBA_CHANNELS:
            raise ValueError(
                "TIFF texture must contain at least four channels."
            )

        if channel_count > MAX_TEXTURE_CHANNELS:
            raise ValueError(
                f"Texture contains {channel_count} channels; "
                f"maximum supported is {MAX_TEXTURE_CHANNELS}."
            )

        material_count = channel_count - RGBA_CHANNELS

        return (
            TIFF_ALPHA_SAMPLE,
            *([TIFF_MATERIAL_SAMPLE] * material_count),
        )


def create_tiff_metadata(
            texture: np.ndarray,
    ) -> dict[str, Any]:
        validate_texture_array(texture)

        height, _, channel_count = texture.shape

        return {
            "photometric": TIFF_PHOTOMETRIC,
            "planarconfig": TIFF_PLANAR_CONFIGURATION,
            "compression": TIFF_COMPRESSION,
            "extrasamples": get_extra_samples(channel_count),
            "bitspersample": 8,
            "byteorder": TIFF_BYTE_ORDER,
            "rowsperstrip": height,
            "bigtiff": False,
            "metadata": None,
            "resolution": (1, 1),
            "resolutionunit": "NONE",
            "software": "HOH Asset Tools",
        }


def verify_written_texture(
            destination: Path,
            original_texture: np.ndarray,
    ) -> dict[str, Any]:
        validate_texture_array(original_texture)

        with tifffile.TiffFile(destination) as tif:
            page = tif.pages[0]

            if not isinstance(page, tifffile.TiffPage):
                raise TypeError(
                    "Expected a TIFF page during export verification."
                )

            reconstructed = page.asarray()

            expected_extra_samples = get_extra_samples(
                original_texture.shape[2]
            )

            actual_extra_samples = tuple(
                int(sample)
                for sample in page.extrasamples
            )

            metadata_checks = {
                "width_matches": (
                        page.imagewidth == original_texture.shape[1]
                ),
                "height_matches": (
                        page.imagelength == original_texture.shape[0]
                ),
                "samples_per_pixel_matches": (
                        page.samplesperpixel == original_texture.shape[2]
                ),
                "bits_per_sample_matches": (
                        page.bitspersample == 8
                ),
                "photometric_matches": (
                        int(page.photometric) == 2
                ),
                "planar_configuration_matches": (
                        int(page.planarconfig) == 1
                ),
                "compression_matches": (
                        int(page.compression) == 1
                ),
                "extra_samples_match": (
                        actual_extra_samples == expected_extra_samples
                ),
                "byte_order_matches": (
                        tif.byteorder == TIFF_BYTE_ORDER
                ),
                "rows_per_strip_matches": (
                        page.rowsperstrip == original_texture.shape[0]
                ),
                "classic_tiff": not tif.is_bigtiff,
                "axes_match": page.axes == "YXS",
            }

        shape_matches = (
                reconstructed.shape == original_texture.shape
        )

        dtype_matches = (
                reconstructed.dtype == original_texture.dtype
        )

        pixels_match = bool(
            np.array_equal(
                original_texture,
                reconstructed,
            )
        )

        differing_samples: int | None = None
        differing_pixels: int | None = None

        if shape_matches:
            differences = (
                    original_texture != reconstructed
            )

            differing_samples = int(
                np.count_nonzero(differences)
            )

            differing_pixels = int(
                np.count_nonzero(
                    np.any(differences, axis=-1)
                )
            )

        metadata_matches = all(
            metadata_checks.values()
        )

        verified = (
                shape_matches
                and dtype_matches
                and pixels_match
                and metadata_matches
        )

        return {
            "destination": str(destination),
            "file_size_bytes": destination.stat().st_size,
            "original_shape": list(original_texture.shape),
            "reconstructed_shape": list(reconstructed.shape),
            "original_dtype": str(original_texture.dtype),
            "reconstructed_dtype": str(reconstructed.dtype),
            "shape_matches": shape_matches,
            "dtype_matches": dtype_matches,
            "pixels_match": pixels_match,
            "differing_samples": differing_samples,
            "differing_pixels": differing_pixels,
            "metadata_matches": metadata_matches,
            "metadata_checks": metadata_checks,
            "verified": verified,
        }


def write_texture(
            texture: np.ndarray,
            destination: Path,
            overwrite: bool = False,
    ) -> dict[str, Any]:
        validate_texture_array(texture)

        texture = np.ascontiguousarray(texture)

        metadata = create_tiff_metadata(texture)

        destination = validate_output_file(
            destination,
            overwrite=overwrite,
        )

        file_mode = "wb" if overwrite else "xb"

        with destination.open(file_mode) as output_file:
            try:
                tifffile.imwrite(
                    output_file,
                    texture,
                    **metadata,
                )

            except (OSError, ValueError, TypeError):
                output_file.close()
                destination.unlink(missing_ok=True)
                raise

        verification = verify_written_texture(
            destination,
            texture,
        )

        if not verification["verified"]:
            raise ValueError(
                "TIFF was written but failed export verification. "
                f"Inspect the generated file: {destination}"
            )

        return verification


def print_export_summary(
            verification: dict[str, Any],
    ) -> None:
        print("\n" + "=" * 72)
        print("HOH ASSET TOOLS - TIFF EXPORT")
        print("=" * 72)

        print(
            f"Output file:        "
            f"{verification['destination']}"
        )
        print(
            f"File size:          "
            f"{verification['file_size_bytes']} bytes"
        )
        print(
            f"Original shape:     "
            f"{verification['original_shape']}"
        )
        print(
            f"Exported shape:     "
            f"{verification['reconstructed_shape']}"
        )
        print(
            f"Original dtype:     "
            f"{verification['original_dtype']}"
        )
        print(
            f"Exported dtype:     "
            f"{verification['reconstructed_dtype']}"
        )

        print("\nPIXEL VERIFICATION")

        print(
            f"Shape matches:      "
            f"{verification['shape_matches']}"
        )
        print(
            f"Data type matches:  "
            f"{verification['dtype_matches']}"
        )
        print(
            f"Pixels match:       "
            f"{verification['pixels_match']}"
        )
        print(
            f"Differing samples:  "
            f"{verification['differing_samples']}"
        )
        print(
            f"Differing pixels:   "
            f"{verification['differing_pixels']}"
        )

        print("\nTIFF METADATA VERIFICATION")

        for name, passed in verification["metadata_checks"].items():
            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

        status = (
            "PASS"
            if verification["verified"]
            else "FAIL"
        )

        print(f"\nOverall export status: {status}")


def get_reference_file() -> Path:
    user_input = (
        input("\nEnter reference TIFF path: ")
        .strip()
        .strip('"')
        .strip("'")
    )

    if not user_input:
        raise ValueError(
            "Reference TIFF path cannot be empty."
        )

    source = Path(user_input).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Reference TIFF does not exist: {source}"
        )

    if source.suffix.lower() not in SUPPORTED_TIFF_EXTENSIONS:
        raise ValueError(
            "Reference file must use a TIFF extension."
        )

    return source


def read_reference_bytes(
    source: Path,
) -> bytes:
    source = source.expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Reference file does not exist: {source}"
        )

    data = source.read_bytes()

    if len(data) < TIFF_HEADER_SIZE:
        raise ValueError(
            "Reference file is too small to contain "
            "a valid TIFF header."
        )

    return data


def detect_byte_order(
    data: bytes,
) -> str:
    signature = data[:2]

    if signature == TIFF_LITTLE_ENDIAN:
        return "<"

    if signature == TIFF_BIG_ENDIAN:
        return ">"

    raise ValueError(
        f"Invalid TIFF byte-order signature: {signature!r}"
    )


def parse_tiff_header(
    data: bytes,
) -> dict[str, Any]:
    if len(data) < TIFF_HEADER_SIZE:
        raise ValueError(
            "Incomplete TIFF header."
        )

    byte_order = detect_byte_order(data)

    magic_number = struct.unpack_from(
        f"{byte_order}H",
        data,
        2,
    )[0]

    if magic_number == BIGTIFF_MAGIC_NUMBER:
        raise ValueError(
            "BigTIFF templates are not supported."
        )

    if magic_number != TIFF_MAGIC_NUMBER:
        raise ValueError(
            f"Invalid TIFF magic number: {magic_number}"
        )

    first_ifd_offset = struct.unpack_from(
        f"{byte_order}I",
        data,
        4,
    )[0]

    if not (
        TIFF_HEADER_SIZE
        <= first_ifd_offset
        <= len(data) - 2
    ):
        raise ValueError(
            f"Invalid first IFD offset: {first_ifd_offset}"
        )

    return {
        "byte_order": byte_order,
        "magic_number": magic_number,
        "first_ifd_offset": first_ifd_offset,
        "header_size": TIFF_HEADER_SIZE,
        "is_bigtiff": False,
    }


def analyze_ifd(
    data: bytes,
    header: dict[str, Any],
) -> dict[str, Any]:
    byte_order = header["byte_order"]
    ifd_offset = header["first_ifd_offset"]

    entry_count = struct.unpack_from(
        f"{byte_order}H",
        data,
        ifd_offset,
    )[0]

    entries_offset = ifd_offset + 2

    next_ifd_position = (
        entries_offset
        + entry_count * TIFF_IFD_ENTRY_SIZE
    )

    if next_ifd_position + 4 > len(data):
        raise ValueError(
            "IFD structure extends beyond the file boundary."
        )

    entries: list[dict[str, Any]] = []

    for index in range(entry_count):
        entry_offset = (
            entries_offset
            + index * TIFF_IFD_ENTRY_SIZE
        )

        tag, field_type, count, value_or_offset = (
            struct.unpack_from(
                f"{byte_order}HHII",
                data,
                entry_offset,
            )
        )

        entries.append({
            "index": index,
            "tag": tag,
            "field_type": field_type,
            "count": count,
            "value_or_offset": value_or_offset,
            "entry_offset": entry_offset,
        })

    next_ifd_offset = struct.unpack_from(
        f"{byte_order}I",
        data,
        next_ifd_position,
    )[0]

    if next_ifd_offset == 0:
        next_ifd_status = "END_OF_CHAIN"

    elif next_ifd_offset == len(data):
        next_ifd_status = "EOF_POINTER"

    elif (
        TIFF_HEADER_SIZE
        <= next_ifd_offset
        <= len(data) - 2
    ):
        next_ifd_status = "ADDITIONAL_IFD"

    else:
        next_ifd_status = "INVALID_OFFSET"

    return {
        "ifd_offset": ifd_offset,
        "entry_count": entry_count,
        "entries": entries,
        "next_ifd_offset": next_ifd_offset,
        "next_ifd_position": next_ifd_position,
        "next_ifd_status": next_ifd_status,
        "ifd_end_offset": next_ifd_position + 4,
    }


def read_reference_metadata(
    data: bytes,
) -> dict[str, Any]:
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]

        if not isinstance(page, tifffile.TiffPage):
            raise TypeError(
                "Expected a TIFF page in reference texture."
            )

        return {
            "width": int(page.imagewidth),
            "height": int(page.imagelength),
            "shape": list(page.shape),
            "axes": page.axes,
            "dtype": str(page.dtype),
            "samples_per_pixel": int(
                page.samplesperpixel
            ),
            "bits_per_sample": page.bitspersample,
            "compression": int(page.compression),
            "photometric": int(page.photometric),
            "planar_configuration": int(
                page.planarconfig
            ),
            "sample_format": int(page.sampleformat),
            "extra_samples": [
                int(sample)
                for sample in page.extrasamples
            ],
            "rows_per_strip": page.rowsperstrip,
            "data_offsets": [
                int(offset)
                for offset in page.dataoffsets
            ],
            "data_byte_counts": [
                int(count)
                for count in page.databytecounts
            ],
            "is_tiled": bool(page.is_tiled),
            "byte_order": tif.byteorder,
            "is_bigtiff": tif.is_bigtiff,
            "description": page.description,
        }


def get_strip_layout(
    metadata: dict[str, Any],
) -> list[dict[str, int]]:
    offsets = metadata["data_offsets"]
    byte_counts = metadata["data_byte_counts"]

    if len(offsets) != len(byte_counts):
        raise ValueError(
            "Strip offset and byte-count collections "
            "have different lengths."
        )

    if not offsets:
        raise ValueError(
            "Reference texture contains no pixel strips."
        )

    return [
        {
            "index": index,
            "offset": offset,
            "byte_count": byte_count,
            "end_offset": offset + byte_count,
        }
        for index, (offset, byte_count) in enumerate(
            zip(offsets, byte_counts, strict=True)
        )
    ]


def validate_strip_layout(
    strips: list[dict[str, int]],
    file_size: int,
    expected_payload_size: int,
) -> None:
    if len(strips) != 1:
        raise ValueError(
            "Template reconstruction currently supports "
            "exactly one pixel strip."
        )

    strip = strips[0]

    if strip["offset"] < TIFF_HEADER_SIZE:
        raise ValueError(
            "Pixel strip overlaps the TIFF header."
        )

    if strip["byte_count"] <= 0:
        raise ValueError(
            "Pixel strip has an invalid byte count."
        )

    if strip["end_offset"] > file_size:
        raise ValueError(
            "Pixel strip extends beyond the file boundary."
        )

    if strip["byte_count"] != expected_payload_size:
        raise ValueError(
            "Pixel strip byte count does not match "
            "the expected raw texture size."
        )


def analyze_binary_layout(
    data: bytes,
    header: dict[str, Any],
    ifd: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    strips = get_strip_layout(metadata)

    expected_payload_size = (
        metadata["width"]
        * metadata["height"]
        * metadata["samples_per_pixel"]
    )

    validate_strip_layout(
        strips,
        len(data),
        expected_payload_size,
    )

    strip = strips[0]

    pixel_offset = strip["offset"]
    pixel_end_offset = strip["end_offset"]

    if (
        header["first_ifd_offset"] < pixel_end_offset
        and ifd["ifd_end_offset"] > pixel_offset
    ):
        raise ValueError(
            "Pixel payload overlaps the IFD structure."
        )

    return {
        "file_size_bytes": len(data),
        "header_size": header["header_size"],
        "ifd_offset": header["first_ifd_offset"],
        "strip_count": len(strips),
        "strips": strips,
        "pixel_offset": pixel_offset,
        "pixel_end_offset": pixel_end_offset,
        "pixel_byte_count": strip["byte_count"],
        "prefix_size": pixel_offset,
        "suffix_size": len(data) - pixel_end_offset,
        "structural_bytes": (
            len(data) - strip["byte_count"]
        ),
    }


def validate_reference_texture(
    metadata: dict[str, Any],
    ifd: dict[str, Any],
) -> None:
    if metadata["is_bigtiff"]:
        raise ValueError(
            "BigTIFF templates are not supported."
        )

    if metadata["is_tiled"]:
        raise ValueError(
            "Tiled TIFF templates are not supported."
        )

    if metadata["dtype"] != "uint8":
        raise ValueError(
            "Reference texture must use uint8 data."
        )

    if metadata["bits_per_sample"] != 8:
        raise ValueError(
            "Reference texture must use 8-bit samples."
        )

    if metadata["sample_format"] != TIFF_SAMPLE_FORMAT_UINT:
        raise ValueError(
            "Reference texture must use unsigned integer samples."
        )

    if metadata["compression"] != TIFF_COMPRESSION_NONE:
        raise ValueError(
            "Compressed TIFF templates are not supported."
        )

    if metadata["photometric"] != TIFF_PHOTOMETRIC_RGB:
        raise ValueError(
            "Reference texture must use RGB photometric interpretation."
        )

    if (
        metadata["planar_configuration"]
        != TIFF_PLANAR_CONTIG
    ):
        raise ValueError(
            "Reference texture must use contiguous channel storage."
        )

    if metadata["axes"] != "YXS":
        raise ValueError(
            "Reference texture must use YXS layout."
        )

    if metadata["rows_per_strip"] != metadata["height"]:
        raise ValueError(
            "Reference texture must store the entire image "
            "in one strip."
        )

    expected_extra_samples = get_extra_samples(
        metadata["samples_per_pixel"]
    )

    if tuple(metadata["extra_samples"]) != expected_extra_samples:
        raise ValueError(
            "Reference texture has incompatible extra samples."
        )

    if ifd["next_ifd_status"] not in {
        "END_OF_CHAIN",
        "EOF_POINTER",
    }:
        raise ValueError(
            "Reference texture contains an unsupported "
            "next IFD pointer."
        )


def validate_template_compatibility(
    texture: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    validate_texture_array(texture)

    expected_shape = (
        metadata["height"],
        metadata["width"],
        metadata["samples_per_pixel"],
    )

    if texture.shape != expected_shape:
        raise ValueError(
            "Texture is incompatible with reference template. "
            f"Expected {expected_shape}, "
            f"received {texture.shape}."
        )

    if str(texture.dtype) != metadata["dtype"]:
        raise ValueError(
            "Texture and reference data types do not match."
        )


def validate_payload_size(
    payload: bytes,
    layout: dict[str, Any],
) -> None:
    expected_size = layout["pixel_byte_count"]

    if len(payload) != expected_size:
        raise ValueError(
            "Invalid pixel payload size. "
            f"Expected {expected_size} bytes, "
            f"received {len(payload)} bytes."
        )


def validate_source_destination(
    source: Path,
    destination: Path,
) -> None:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()

    if source == destination:
        raise ValueError(
            "Destination cannot overwrite the original template."
        )

    if destination.exists() and source.samefile(destination):
        raise ValueError(
            "Destination refers to the original template file."
        )


def serialize_pixel_data(
    texture: np.ndarray,
) -> bytes:
    validate_texture_array(texture)

    contiguous = np.ascontiguousarray(texture)

    return contiguous.tobytes(order="C")


def extract_pixel_payload(
    data: bytes,
    layout: dict[str, Any],
) -> bytes:
    start = layout["pixel_offset"]
    end = layout["pixel_end_offset"]

    if not 0 <= start <= end <= len(data):
        raise ValueError(
            "Invalid pixel payload boundaries."
        )

    payload = data[start:end]

    validate_payload_size(payload, layout)

    return payload


def replace_pixel_payload(
    reference_data: bytes,
    payload: bytes,
    layout: dict[str, Any],
) -> bytes:
    validate_payload_size(payload, layout)

    start = layout["pixel_offset"]
    end = layout["pixel_end_offset"]

    if not 0 <= start <= end <= len(reference_data):
        raise ValueError(
            "Invalid pixel replacement boundaries."
        )

    rebuilt = (
        reference_data[:start]
        + payload
        + reference_data[end:]
    )

    if len(rebuilt) != len(reference_data):
        raise ValueError(
            "Reconstructed file size differs from reference."
        )

    return rebuilt


def rebuild_binary_texture(
    reference_data: bytes,
    texture: np.ndarray,
    layout: dict[str, Any],
) -> bytes:
    payload = serialize_pixel_data(texture)

    return replace_pixel_payload(
        reference_data,
        payload,
        layout,
    )



def atomic_write_bytes(
    destination: Path,
    data: bytes,
    overwrite: bool = False,
) -> Path:
    destination = validate_output_file(
        destination,
        overwrite=overwrite,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            temporary_file.write(data)
            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        if temporary_path is None:
            raise OSError(
                "Temporary output file was not created."
            )

        if overwrite:
            os.replace(
                temporary_path,
                destination,
            )

        else:
            os.link(
                temporary_path,
                destination,
            )

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return destination



def calculate_sha256(
    data: bytes,
) -> str:
    return hashlib.sha256(data).hexdigest()


def calculate_file_checksum(
    source: Path,
) -> str:
    checksum = hashlib.sha256()

    with source.open("rb") as file:
        while chunk := file.read(65536):
            checksum.update(chunk)

    return checksum.hexdigest()


def calculate_pixel_checksum(
    texture: np.ndarray,
) -> str:
    return calculate_sha256(
        serialize_pixel_data(texture)
    )


def compare_binary_files(
    original: bytes,
    reconstructed: bytes,
) -> dict[str, Any]:
    original_checksum = calculate_sha256(original)
    rebuilt_checksum = calculate_sha256(reconstructed)

    size_matches = len(original) == len(reconstructed)

    differing_bytes = sum(
        first != second
        for first, second in zip(
            original,
            reconstructed,
            strict=False,
        )
    )

    differing_bytes += abs(
        len(original) - len(reconstructed)
    )

    return {
        "original_size": len(original),
        "reconstructed_size": len(reconstructed),
        "size_matches": size_matches,
        "original_sha256": original_checksum,
        "reconstructed_sha256": rebuilt_checksum,
        "checksum_matches": (
            original_checksum == rebuilt_checksum
        ),
        "binary_identical": original == reconstructed,
        "differing_bytes": differing_bytes,
    }


def compare_pixel_payloads(
    original: bytes,
    reconstructed: bytes,
    layout: dict[str, Any],
) -> dict[str, Any]:
    original_payload = extract_pixel_payload(
        original,
        layout,
    )

    reconstructed_payload = extract_pixel_payload(
        reconstructed,
        layout,
    )

    return compare_binary_files(
        original_payload,
        reconstructed_payload,
    )


def verify_structure_preservation(
    original: bytes,
    reconstructed: bytes,
    layout: dict[str, Any],
) -> dict[str, Any]:
    start = layout["pixel_offset"]
    end = layout["pixel_end_offset"]

    original_prefix = original[:start]
    rebuilt_prefix = reconstructed[:start]

    original_suffix = original[end:]
    rebuilt_suffix = reconstructed[end:]

    prefix_matches = original_prefix == rebuilt_prefix
    suffix_matches = original_suffix == rebuilt_suffix

    size_matches = len(original) == len(reconstructed)

    return {
        "prefix_matches": prefix_matches,
        "suffix_matches": suffix_matches,
        "size_matches": size_matches,
        "prefix_size": len(original_prefix),
        "suffix_size": len(original_suffix),
        "structural_bytes": (
            len(original_prefix) + len(original_suffix)
        ),
        "structure_preserved": (
            prefix_matches
            and suffix_matches
            and size_matches
        ),
    }


def verify_template_texture(
    reference_data: bytes,
    reconstructed_data: bytes,
    texture: np.ndarray,
    layout: dict[str, Any],
) -> dict[str, Any]:
    binary_comparison = compare_binary_files(
        reference_data,
        reconstructed_data,
    )

    payload_comparison = compare_pixel_payloads(
        reference_data,
        reconstructed_data,
        layout,
    )

    structure = verify_structure_preservation(
        reference_data,
        reconstructed_data,
        layout,
    )

    expected_payload = serialize_pixel_data(texture)

    actual_payload = extract_pixel_payload(
        reconstructed_data,
        layout,
    )

    payload_matches_input = (
        expected_payload == actual_payload
    )

    with tifffile.TiffFile(
        io.BytesIO(reconstructed_data)
    ) as tif:
        page = tif.pages[0]
        exported_texture = page.asarray()

    shape_matches = (
        texture.shape == exported_texture.shape
    )

    dtype_matches = (
        texture.dtype == exported_texture.dtype
    )

    pixels_match = bool(
        np.array_equal(
            texture,
            exported_texture,
        )
    )

    differing_samples: int | None = None
    differing_pixels: int | None = None

    if shape_matches:
        differences = texture != exported_texture

        differing_samples = int(
            np.count_nonzero(differences)
        )

        differing_pixels = int(
            np.count_nonzero(
                np.any(differences, axis=-1)
            )
        )

    original_metadata = read_reference_metadata(
        reference_data
    )

    rebuilt_metadata = read_reference_metadata(
        reconstructed_data
    )

    metadata_matches = (
        original_metadata == rebuilt_metadata
    )

    verified = (
        structure["structure_preserved"]
        and payload_matches_input
        and shape_matches
        and dtype_matches
        and pixels_match
        and metadata_matches
    )

    return {
        "binary_comparison": binary_comparison,
        "payload_comparison": payload_comparison,
        "structure_verification": structure,
        "payload_matches_input": payload_matches_input,
        "shape_matches": shape_matches,
        "dtype_matches": dtype_matches,
        "pixels_match": pixels_match,
        "differing_samples": differing_samples,
        "differing_pixels": differing_pixels,
        "metadata_matches": metadata_matches,
        "input_pixel_sha256": calculate_pixel_checksum(
            texture
        ),
        "exported_pixel_sha256": calculate_sha256(
            actual_payload
        ),
        "verified": verified,
    }


def write_template_texture(
    texture: np.ndarray,
    reference: Path,
    destination: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    reference = reference.expanduser().resolve()
    destination = destination.expanduser().resolve()

    validate_source_destination(
        reference,
        destination,
    )

    reference_data = read_reference_bytes(reference)

    reference_checksum_before = calculate_sha256(
        reference_data
    )

    header = parse_tiff_header(reference_data)

    ifd = analyze_ifd(
        reference_data,
        header,
    )

    metadata = read_reference_metadata(
        reference_data
    )

    validate_reference_texture(
        metadata,
        ifd,
    )

    validate_template_compatibility(
        texture,
        metadata,
    )

    layout = analyze_binary_layout(
        reference_data,
        header,
        ifd,
        metadata,
    )

    original_payload = extract_pixel_payload(
        reference_data,
        layout,
    )

    with tifffile.TiffFile(
        io.BytesIO(reference_data)
    ) as tif:
        reference_texture = tif.pages[0].asarray()

    if original_payload != serialize_pixel_data(
        reference_texture
    ):
        raise ValueError(
            "Reference raw payload does not match "
            "the decoded TIFF pixel data."
        )

    reconstructed_data = rebuild_binary_texture(
        reference_data,
        texture,
        layout,
    )

    verification = verify_template_texture(
        reference_data,
        reconstructed_data,
        texture,
        layout,
    )

    if not verification["verified"]:
        raise ValueError(
            "Binary reconstruction failed verification."
        )

    destination = atomic_write_bytes(
        destination,
        reconstructed_data,
        overwrite=overwrite,
    )

    written_data = destination.read_bytes()

    if written_data != reconstructed_data:
        raise ValueError(
            "Written file differs from verified binary data."
        )

    reference_checksum_after = calculate_file_checksum(
        reference
    )

    reference_unchanged = (
        reference_checksum_before
        == reference_checksum_after
    )

    if not reference_unchanged:
        raise ValueError(
            "Reference file changed during reconstruction."
        )

    return {
        "reference": str(reference),
        "destination": str(destination),
        "reference_header": header,
        "reference_ifd": ifd,
        "reference_metadata": metadata,
        "binary_layout": layout,
        "reference_sha256_before": (
            reference_checksum_before
        ),
        "reference_sha256_after": (
            reference_checksum_after
        ),
        "reference_unchanged": reference_unchanged,
        "output_sha256": calculate_sha256(written_data),
        "verification": verification,
        "verified": True,
    }


def get_export_mode() -> str:
    print("\n" + "=" * 72)
    print("EXPORT MODE")
    print("=" * 72)

    print("\n1. Standard multichannel TIFF")
    print("2. Original TIFF binary template")
    print("0. Cancel export")

    while True:
        choice = input(
            "\nSelect export mode: "
        ).strip()

        if choice in {"0", "1", "2"}:
            return choice

        print("[ERROR] Invalid export mode.")


def print_reference_summary(
    report: dict[str, Any],
) -> None:
    header = report["reference_header"]
    metadata = report["reference_metadata"]
    ifd = report["reference_ifd"]

    print("\n" + "=" * 72)
    print("HOH ASSET TOOLS - REFERENCE TIFF")
    print("=" * 72)

    print(f"Reference:          {report['reference']}")
    print(f"Shape:              {metadata['shape']}")
    print(f"Data type:          {metadata['dtype']}")
    print(f"Channels:           {metadata['samples_per_pixel']}")
    print(f"Byte order:         {header['byte_order']}")
    print(f"Magic number:       {header['magic_number']}")
    print(f"First IFD offset:   {header['first_ifd_offset']}")
    print(f"IFD entries:        {ifd['entry_count']}")
    print(f"Next IFD offset:    {ifd['next_ifd_offset']}")
    print(f"Next IFD status:    {ifd['next_ifd_status']}")
    print(f"Description:        {metadata['description']}")


def print_binary_layout(
    layout: dict[str, Any],
) -> None:
    print("\nBINARY LAYOUT")

    print(f"File size:          {layout['file_size_bytes']} bytes")
    print(f"Header size:        {layout['header_size']} bytes")
    print(f"Strip count:        {layout['strip_count']}")
    print(f"Pixel offset:       {layout['pixel_offset']}")
    print(f"Pixel end offset:   {layout['pixel_end_offset']}")
    print(f"Pixel byte count:   {layout['pixel_byte_count']}")
    print(f"Prefix size:        {layout['prefix_size']}")
    print(f"Suffix size:        {layout['suffix_size']}")
    print(f"Structural bytes:   {layout['structural_bytes']}")


def print_template_export_summary(
    report: dict[str, Any],
) -> None:
    verification = report["verification"]

    binary = verification["binary_comparison"]
    payload = verification["payload_comparison"]
    structure = verification["structure_verification"]

    print_reference_summary(report)

    print_binary_layout(
        report["binary_layout"]
    )

    print("\n" + "=" * 72)
    print("HOH ASSET TOOLS - BINARY TEMPLATE EXPORT")
    print("=" * 72)

    print(f"Output file:        {report['destination']}")
    print(f"Output size:        {binary['reconstructed_size']} bytes")

    print("\nSTRUCTURE VERIFICATION")

    print(f"Prefix preserved:   {structure['prefix_matches']}")
    print(f"Suffix preserved:   {structure['suffix_matches']}")
    print(f"File size matches:  {structure['size_matches']}")
    print(f"Metadata matches:   {verification['metadata_matches']}")
    print(f"Structure preserved:{structure['structure_preserved']}")
    print(f"Reference unchanged:{report['reference_unchanged']}")

    print("\nPIXEL VERIFICATION")

    print(f"Shape matches:      {verification['shape_matches']}")
    print(f"Data type matches:  {verification['dtype_matches']}")
    print(f"Pixels match input: {verification['pixels_match']}")
    print(f"Payload matches:    {verification['payload_matches_input']}")
    print(f"Differing samples:  {verification['differing_samples']}")
    print(f"Differing pixels:   {verification['differing_pixels']}")

    print("\nBINARY COMPARISON WITH REFERENCE")

    print(f"Binary identical:   {binary['binary_identical']}")
    print(f"Differing bytes:    {binary['differing_bytes']}")
    print(f"Original payload:   {payload['binary_identical']}")

    print("\nSHA-256 VERIFICATION")

    print(
        f"Reference file:     "
        f"{binary['original_sha256']}"
    )

    print(
        f"Reconstructed file: "
        f"{binary['reconstructed_sha256']}"
    )

    print(
        f"Input pixels:       "
        f"{verification['input_pixel_sha256']}"
    )

    print(
        f"Exported pixels:    "
        f"{verification['exported_pixel_sha256']}"
    )

    print(
        f"File hash matches:  "
        f"{binary['checksum_matches']}"
    )

    status = "PASS" if report["verified"] else "FAIL"

    print(f"\nOverall template export status: {status}")



def main() -> None:
    print("=" * 72)
    print("HOH ASSET TOOLS - TEXTURE BUILDER")
    print("=" * 72)

    print("\n1. Build from individual PNG channels")
    print("2. Build from RGBA and material masks")
    print("3. Build from NumPy array")
    print("0. Exit")

    choice = input(
        "\nSelect build mode: "
    ).strip()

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

        validation_status = report["validation"][
            "overall_status"
        ]

        if validation_status == "FAIL":
            print("\n[ERROR] Texture validation failed.")
            return

        print("\nTexture array successfully reconstructed.")

        if validation_status == "WARNING":
            proceed = input(
                "\nContinue export despite warnings? [y/n]: "
            ).strip().lower()

            if proceed not in {"y", "yes"}:
                print("\nExport cancelled.")
                return

        export_mode = get_export_mode()

        if export_mode == "0":
            print("\nExport cancelled.")
            return

        reference: Path | None = None

        if export_mode == "2":
            reference = get_reference_file()

        destination = get_output_file(class_name)

        if reference is not None:
            validate_source_destination(
                reference,
                destination,
            )

        overwrite = False

        if destination.exists():
            overwrite_choice = input(
                "\nOutput file already exists. Overwrite? [y/n]: "
            ).strip().lower()

            if overwrite_choice not in {"y", "yes"}:
                print("\nExport cancelled.")
                return

            overwrite = True

        if reference is None:
            verification = write_texture(
                texture,
                destination,
                overwrite=overwrite,
            )

            print_export_summary(verification)

        else:
            template_report = write_template_texture(
                texture,
                reference,
                destination,
                overwrite=overwrite,
            )

            print_template_export_summary(
                template_report
            )

        print("\nTIFF texture successfully exported.")

    except (
        OSError,
        ValueError,
        TypeError,
        struct.error,
    ) as error:
        print(f"\n[ERROR] Build failed: {error}")


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()