from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "reports"

SUPPORTED_EXTENSIONS = {".tif", ".tiff"}

RGBA_CHANNELS = 4

EXPECTED_WIDTH = 256
EXPECTED_HEIGHT = 256

CLASS_MATERIALS: dict[str, tuple[str, ...]] = {
    "gladiator": (
        "skin", "hair", "leather", "metal", "cloth", "metal"
    ),
    "paladin": (
        "skin", "hair", "metal", "metal", "metal", "metal"
    ),
    "priest": (
        "skin", "hair", "cloth", "cloth", "cloth", "wood"
    ),
    "ranger": (
        "skin", "hair", "cloth", "cloth", "leather", "wood"
    ),
    "sorcerer": (
        "skin", "hair", "cloth", "cloth", "cloth"
    ),
    "thief": (
        "skin", "hair", "cloth", "cloth", "leather", "leather"
    ),
    "warlock": (
        "skin", "hair", "metal", "cloth", "wood"
    ),
    "witch_hunter": (
        "skin", "hair", "leather", "leather", "metal", "metal"
    ),
    "wizard": (
        "skin", "hair", "cloth", "cloth", "wood"
    ),
    "fae": (
        "skin", "hair", "cloth", "cloth", "metal", "wood"
    ),
}

RGBA_NAMES = ("red", "green", "blue", "alpha")


def get_source_file() -> Path:
    source: Path | None = None

    while source is None:
        user_input = (
            input("\nEnter TIFF source file path: ")
            .strip()
            .strip('"')
            .strip("'")
        )

        if not user_input:
            print("[ERROR] File path cannot be empty.")
            continue

        candidate = Path(user_input).expanduser()

        if not candidate.is_file():
            print("[ERROR] File does not exist.")
            continue

        if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print("[ERROR] Unsupported file extension.")
            continue

        source = candidate.resolve()

    return source


def calculate_percentage(
    numerator: int,
    denominator: int,
) -> float:
    if denominator == 0:
        return 0.0

    return round(numerator / denominator * 100, 4)


def normalize_texture(
    texture: np.ndarray,
    axes: str,
) -> np.ndarray:
    normalized: np.ndarray

    if axes == "YXS":
        normalized = texture

    elif axes == "SYX":
        normalized = np.moveaxis(texture, 0, -1)

    elif axes == "YX":
        normalized = texture[:, :, np.newaxis]

    else:
        raise ValueError(f"Unsupported TIFF axes: {axes}")

    if normalized.ndim != 3:
        raise ValueError(
            f"Unsupported texture shape: {normalized.shape}"
        )

    if normalized.dtype != np.uint8:
        raise ValueError(
            f"Unsupported texture data type: {normalized.dtype}"
        )

    if normalized.shape[2] < RGBA_CHANNELS:
        raise ValueError(
            "Expected at least four RGBA channels."
        )

    return normalized



def read_texture(
    source: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    with tifffile.TiffFile(source) as tif:
        page = tif.pages[0]

        if not isinstance(page, tifffile.TiffPage):
            raise TypeError(
                "Expected a TIFF page, received a TIFF frame."
            )

        raw_texture = page.asarray()

        metadata: dict[str, Any] = {
            "filename": source.name,
            "source": str(source),
            "file_size_bytes": source.stat().st_size,
            "width": int(page.imagewidth),
            "height": int(page.imagelength),
            "original_shape": list(page.shape),
            "original_axes": page.axes,
            "dtype": str(page.dtype),
            "samples_per_pixel": int(page.samplesperpixel),
            "bits_per_sample": page.bitspersample,
            "compression": tifffile.COMPRESSION(
                page.compression
            ).name,
            "photometric_interpretation": tifffile.PHOTOMETRIC(
                page.photometric
            ).name,
            "planar_configuration": tifffile.PLANARCONFIG(
                page.planarconfig
            ).name,
            "extra_samples": [
                tifffile.EXTRASAMPLE(sample).name
                for sample in page.extrasamples
            ],
            "rows_per_strip": page.rowsperstrip,
            "data_offsets": list(page.dataoffsets),
            "data_byte_counts": list(page.databytecounts),
            "byte_order": tif.byteorder,
            "is_bigtiff": tif.is_bigtiff,
            "description": page.description,
        }

        texture = normalize_texture(
            raw_texture,
            page.axes,
        )

    metadata["normalized_shape"] = list(texture.shape)
    metadata["normalized_axes"] = "YXS"
    metadata["raw_size_bytes"] = int(texture.nbytes)
    metadata["channel_count"] = int(texture.shape[2])
    metadata["material_mask_count"] = int(
        texture.shape[2] - RGBA_CHANNELS
    )

    return texture, metadata



def get_material_mapping(
    class_name: str,
    channel_count: int,
) -> dict[str, Any]:
    materials = CLASS_MATERIALS.get(class_name)

    actual_count = channel_count - RGBA_CHANNELS

    expected_count = (
        len(materials) if materials is not None else None
    )

    mapping = []

    for index in range(actual_count):
        category = (
            materials[index]
            if materials is not None and index < len(materials)
            else "unknown"
        )

        mapping.append({
            "channel": index + RGBA_CHANNELS,
            "material_slot": index,
            "category": category,
        })

    return {
        "class_name": class_name,
        "known_class": materials is not None,
        "mapping_source": (
            "proposed"
            if class_name == "fae"
            else "vanilla_reference"
            if materials is not None
            else "unknown"
        ),
        "expected_material_count": expected_count,
        "actual_material_count": actual_count,
        "expected_channel_count": (
            RGBA_CHANNELS + expected_count
            if expected_count is not None
            else None
        ),
        "channel_count_matches": (
            expected_count == actual_count
            if expected_count is not None
            else None
        ),
        "materials": mapping,
    }


def analyze_channel(
    channel: np.ndarray,
    index: int,
    name: str,
) -> dict[str, Any]:
    values, counts = np.unique(
        channel,
        return_counts=True,
    )

    nonzero_pixels = int(np.count_nonzero(channel))

    return {
        "index": index,
        "name": name,
        "minimum": int(channel.min()),
        "maximum": int(channel.max()),
        "mean": round(float(channel.mean()), 4),
        "standard_deviation": round(float(channel.std()), 4),
        "unique_value_count": int(values.size),
        "unique_values": values.tolist(),
        "value_distribution": {
            str(int(value)): int(count)
            for value, count in zip(
                values,
                counts,
                strict=True,
            )
        },
        "nonzero_pixels": nonzero_pixels,
        "zero_pixels": int(channel.size - nonzero_pixels),
        "nonzero_percentage": calculate_percentage(
            nonzero_pixels,
            int(channel.size),
        ),
        "is_empty": nonzero_pixels == 0,
        "is_binary": bool(
            np.all((values == 0) | (values == 255))
        ),
    }


def analyze_channels(
    texture: np.ndarray,
    material_mapping: dict[str, Any],
) -> list[dict[str, Any]]:
    material_names = {
        material["channel"]: (
            f"material_{material['material_slot']}"
            f"_{material['category']}"
        )
        for material in material_mapping["materials"]
    }

    results = []

    for index in range(texture.shape[2]):
        name = (
            RGBA_NAMES[index]
            if index < RGBA_CHANNELS
            else material_names.get(
                index,
                f"material_{index - RGBA_CHANNELS}",
            )
        )

        results.append(
            analyze_channel(
                texture[:, :, index],
                index,
                name,
            )
        )

    return results


def analyze_alpha(
    texture: np.ndarray,
) -> dict[str, Any]:
    alpha = texture[:, :, 3]

    total_pixels = int(alpha.size)

    transparent = int(np.count_nonzero(alpha == 0))

    opaque = int(np.count_nonzero(alpha == 255))

    semi_transparent = int(
        np.count_nonzero((alpha > 0) & (alpha < 255))
    )

    visible = opaque + semi_transparent

    return {
        "total_pixels": total_pixels,
        "transparent_pixels": transparent,
        "opaque_pixels": opaque,
        "semi_transparent_pixels": semi_transparent,
        "visible_pixels": visible,
        "transparent_percentage": calculate_percentage(
            transparent,
            total_pixels,
        ),
        "opaque_percentage": calculate_percentage(
            opaque,
            total_pixels,
        ),
        "semi_transparent_percentage": calculate_percentage(
            semi_transparent,
            total_pixels,
        ),
        "visible_percentage": calculate_percentage(
            visible,
            total_pixels,
        ),
        "is_binary": semi_transparent == 0,
    }


def analyze_material_masks(
    texture: np.ndarray,
    material_mapping: dict[str, Any],
) -> dict[str, Any]:
    alpha = texture[:, :, 3]

    rgb = texture[:, :, :3]

    masks = texture[:, :, RGBA_CHANNELS:]

    active_masks = masks > 0

    visible = alpha > 0

    transparent = alpha == 0

    grayscale = (
        (rgb[:, :, 0] == rgb[:, :, 1])
        & (rgb[:, :, 1] == rgb[:, :, 2])
    )

    mask_count = np.count_nonzero(
        active_masks,
        axis=2,
    )

    combined_mask = mask_count > 0

    overlap_mask = mask_count > 1

    visible_mask = combined_mask & visible

    outside_alpha = combined_mask & transparent

    non_grayscale_mask = combined_mask & ~grayscale

    visible_pixels = int(np.count_nonzero(visible))

    covered_visible_pixels = int(
        np.count_nonzero(visible_mask)
    )

    total_masked_pixels = int(
        np.count_nonzero(combined_mask)
    )

    unmasked_visible_pixels = int(
        np.count_nonzero(visible & ~combined_mask)
    )

    material_results = []

    for material in material_mapping["materials"]:
        channel_index = material["channel"]

        slot = material["material_slot"]

        channel = masks[:, :, slot]

        active = active_masks[:, :, slot]

        active_pixels = int(np.count_nonzero(active))

        covered_pixels = int(
            np.count_nonzero(active & visible)
        )

        outside_pixels = int(
            np.count_nonzero(active & transparent)
        )

        non_grayscale_pixels = int(
            np.count_nonzero(active & ~grayscale)
        )

        overlapping_pixels = int(
            np.count_nonzero(active & overlap_mask)
        )

        non_binary_pixels = int(
            np.count_nonzero(
                (channel != 0) & (channel != 255)
            )
        )

        shade_values, shade_counts = np.unique(
            rgb[:, :, 0][active & grayscale & visible],
            return_counts=True,
        )

        material_results.append({
            "channel": channel_index,
            "material_slot": slot,
            "category": material["category"],
            "active_pixels": active_pixels,
            "covered_visible_pixels": covered_pixels,
            "outside_alpha_pixels": outside_pixels,
            "non_grayscale_pixels": non_grayscale_pixels,
            "overlapping_pixels": overlapping_pixels,
            "non_binary_pixels": non_binary_pixels,
            "is_empty": active_pixels == 0,
            "is_binary": non_binary_pixels == 0,
            "visible_coverage_percentage": calculate_percentage(
                covered_pixels,
                visible_pixels,
            ),
            "grayscale_distribution": {
                str(int(value)): int(count)
                for value, count in zip(
                    shade_values,
                    shade_counts,
                    strict=True,
                )
            },
        })

    overlap_pairs = []

    for first in range(masks.shape[2]):
        for second in range(first + 1, masks.shape[2]):
            shared_pixels = int(
                np.count_nonzero(
                    active_masks[:, :, first]
                    & active_masks[:, :, second]
                )
            )

            if shared_pixels > 0:
                overlap_pairs.append({
                    "first_channel": first + RGBA_CHANNELS,
                    "second_channel": second + RGBA_CHANNELS,
                    "overlapping_pixels": shared_pixels,
                })

    return {
        "material_mask_count": int(masks.shape[2]),
        "total_masked_pixels": total_masked_pixels,
        "covered_visible_pixels": covered_visible_pixels,
        "unmasked_visible_pixels": unmasked_visible_pixels,
        "overlapping_pixels": int(
            np.count_nonzero(overlap_mask)
        ),
        "outside_alpha_pixels": int(
            np.count_nonzero(outside_alpha)
        ),
        "non_grayscale_pixels": int(
            np.count_nonzero(non_grayscale_mask)
        ),
        "maximum_masks_per_pixel": int(mask_count.max()),
        "visible_coverage_percentage": calculate_percentage(
            covered_visible_pixels,
            visible_pixels,
        ),
        "texture_coverage_percentage": calculate_percentage(
            total_masked_pixels,
            int(alpha.size),
        ),
        "empty_mask_channels": [
            material["channel"]
            for material in material_results
            if material["is_empty"]
        ],
        "non_binary_mask_channels": [
            material["channel"]
            for material in material_results
            if not material["is_binary"]
        ],
        "overlap_pairs": overlap_pairs,
        "materials": material_results,
    }


def create_diagnostic(
    name: str,
    status: str,
    message: str,
) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "message": message,
    }


def validate_texture(
    metadata: dict[str, Any],
    alpha: dict[str, Any],
    mapping: dict[str, Any],
    masks: dict[str, Any],
) -> dict[str, Any]:
    diagnostics = []

    dimensions_match = (
        metadata["width"] == EXPECTED_WIDTH
        and metadata["height"] == EXPECTED_HEIGHT
    )

    diagnostics.append(
        create_diagnostic(
            "texture_dimensions",
            "PASS" if dimensions_match else "WARNING",
            (
                "Texture dimensions match vanilla player textures."
                if dimensions_match
                else "Texture dimensions differ from 256x256."
            ),
        )
    )

    diagnostics.append(
        create_diagnostic(
            "data_type",
            "PASS",
            "Texture uses unsigned 8-bit channel data.",
        )
    )

    rgb_format = (
        metadata["photometric_interpretation"] == "RGB"
    )

    diagnostics.append(
        create_diagnostic(
            "photometric_interpretation",
            "PASS" if rgb_format else "FAIL",
            (
                "RGB photometric interpretation detected."
                if rgb_format
                else "Expected RGB photometric interpretation."
            ),
        )
    )

    unassociated_alpha = (
        bool(metadata["extra_samples"])
        and metadata["extra_samples"][0] == "UNASSALPHA"
    )

    diagnostics.append(
        create_diagnostic(
            "alpha_metadata",
            "PASS" if unassociated_alpha else "WARNING",
            (
                "Unassociated alpha metadata detected."
                if unassociated_alpha
                else "Expected unassociated alpha metadata."
            ),
        )
    )

    uncompressed = metadata["compression"] == "NONE"

    diagnostics.append(
        create_diagnostic(
            "compression",
            "PASS" if uncompressed else "WARNING",
            (
                "Texture is uncompressed."
                if uncompressed
                else "Texture differs from vanilla compression."
            ),
        )
    )

    contiguous = (
        metadata["planar_configuration"] == "CONTIG"
    )

    diagnostics.append(
        create_diagnostic(
            "planar_configuration",
            "PASS" if contiguous else "WARNING",
            (
                "Contiguous channel storage detected."
                if contiguous
                else "Texture uses a different channel layout."
            ),
        )
    )

    if not mapping["known_class"]:
        diagnostics.append(
            create_diagnostic(
                "material_mapping",
                "WARNING",
                "No reference mapping exists for this class.",
            )
        )

    elif mapping["channel_count_matches"]:
        diagnostics.append(
            create_diagnostic(
                "material_mapping",
                "PASS",
                "Channel count matches the reference mapping.",
            )
        )

    else:
        diagnostics.append(
            create_diagnostic(
                "material_mapping",
                "FAIL",
                "Channel count differs from the reference mapping.",
            )
        )

    diagnostics.append(
        create_diagnostic(
            "alpha_channel",
            "PASS" if alpha["is_binary"] else "WARNING",
            (
                "Alpha channel is binary."
                if alpha["is_binary"]
                else "Semi-transparent pixels detected."
            ),
        )
    )

    diagnostics.append(
        create_diagnostic(
            "visible_pixels",
            "PASS" if alpha["visible_pixels"] > 0 else "FAIL",
            (
                "Texture contains visible pixels."
                if alpha["visible_pixels"] > 0
                else "Texture is completely transparent."
            ),
        )
    )

    non_binary = masks["non_binary_mask_channels"]

    diagnostics.append(
        create_diagnostic(
            "binary_material_masks",
            "PASS" if not non_binary else "WARNING",
            (
                "All material masks are binary."
                if not non_binary
                else f"Non-binary masks detected: {non_binary}."
            ),
        )
    )

    empty_masks = masks["empty_mask_channels"]

    diagnostics.append(
        create_diagnostic(
            "empty_material_masks",
            "PASS",
            (
                f"Unused material channels: {empty_masks}."
                if empty_masks
                else "All material masks contain active pixels."
            ),
        )
    )

    overlaps = masks["overlapping_pixels"]

    diagnostics.append(
        create_diagnostic(
            "material_mask_overlap",
            "PASS" if overlaps == 0 else "WARNING",
            (
                "No overlapping material masks detected."
                if overlaps == 0
                else f"{overlaps} pixels use multiple masks."
            ),
        )
    )

    outside_alpha = masks["outside_alpha_pixels"]

    diagnostics.append(
        create_diagnostic(
            "material_mask_transparency",
            "PASS" if outside_alpha == 0 else "WARNING",
            (
                "All material masks are inside visible pixels."
                if outside_alpha == 0
                else f"{outside_alpha} masked pixels are transparent."
            ),
        )
    )

    non_grayscale = masks["non_grayscale_pixels"]

    diagnostics.append(
        create_diagnostic(
            "material_mask_grayscale",
            "PASS" if non_grayscale == 0 else "WARNING",
            (
                "All masked pixels use grayscale RGB values."
                if non_grayscale == 0
                else f"{non_grayscale} masked pixels are not grayscale."
            ),
        )
    )

    summary = {
        status: sum(
            diagnostic["status"] == status
            for diagnostic in diagnostics
        )
        for status in ("PASS", "WARNING", "FAIL")
    }

    overall_status = (
        "FAIL"
        if summary["FAIL"] > 0
        else "WARNING"
        if summary["WARNING"] > 0
        else "PASS"
    )

    return {
        "overall_status": overall_status,
        "summary": summary,
        "diagnostics": diagnostics,
    }


def inspect_texture(
    source: Path,
) -> dict[str, Any]:
    texture, metadata = read_texture(source)

    class_name = source.stem.lower()

    mapping = get_material_mapping(
        class_name,
        texture.shape[2],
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

    validation = validate_texture(
        metadata,
        alpha,
        mapping,
        masks,
    )

    return {
        "report_version": "1.0",
        "metadata": metadata,
        "material_mapping": mapping,
        "channels": channels,
        "alpha_analysis": alpha,
        "material_mask_analysis": masks,
        "validation": validation,
    }


def save_report(
    report: dict[str, Any],
    source: Path,
) -> Path:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        OUTPUT_DIR / f"{source.stem}_inspection.json"
    )

    with destination.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    return destination


def print_section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def print_report(report: dict[str, Any]) -> None:
    metadata = report["metadata"]
    mapping = report["material_mapping"]
    alpha = report["alpha_analysis"]
    masks = report["material_mask_analysis"]
    validation = report["validation"]

    print_section("TIFF METADATA")

    for key, value in metadata.items():
        print(f"{key:30}: {value}")

    print_section("MATERIAL MAPPING")

    print(f"Class: {mapping['class_name']}")
    print(f"Mapping source: {mapping['mapping_source']}")
    print(
        f"Expected materials: "
        f"{mapping['expected_material_count']}"
    )
    print(
        f"Actual materials: "
        f"{mapping['actual_material_count']}"
    )

    for material in mapping["materials"]:
        print(
            f"Channel {material['channel']:2} | "
            f"Slot {material['material_slot']:2} | "
            f"{material['category']}"
        )

    print_section("CHANNEL STATISTICS")

    for channel in report["channels"]:
        print(
            f"\nChannel {channel['index']} "
            f"- {channel['name']}"
        )

        print(f"  Minimum:       {channel['minimum']}")
        print(f"  Maximum:       {channel['maximum']}")
        print(f"  Mean:          {channel['mean']}")
        print(
            f"  Std deviation: "
            f"{channel['standard_deviation']}"
        )
        print(
            f"  Unique values: "
            f"{channel['unique_value_count']}"
        )
        print(
            f"  Nonzero pixels: "
            f"{channel['nonzero_pixels']}"
        )
        print(
            f"  Nonzero coverage: "
            f"{channel['nonzero_percentage']:.2f}%"
        )
        print(f"  Binary:        {channel['is_binary']}")
        print(f"  Empty:         {channel['is_empty']}")

        if channel["unique_value_count"] <= 32:
            print(f"  Values:        {channel['unique_values']}")

    print_section("ALPHA ANALYSIS")

    for key, value in alpha.items():
        print(f"{key:30}: {value}")

    print_section("MATERIAL MASK ANALYSIS")

    for key, value in masks.items():
        if key not in {"materials", "overlap_pairs"}:
            print(f"{key:30}: {value}")

    print_section("INDIVIDUAL MATERIAL MASKS")

    for material in masks["materials"]:
        print(
            f"\nChannel {material['channel']} "
            f"- {material['category']}"
        )

        for key, value in material.items():
            if key not in {"channel", "category"}:
                print(f"  {key:30}: {value}")

    print_section("MASK OVERLAP ANALYSIS")

    if masks["overlap_pairs"]:
        for pair in masks["overlap_pairs"]:
            print(
                f"Channels {pair['first_channel']} "
                f"and {pair['second_channel']}: "
                f"{pair['overlapping_pixels']} shared pixels"
            )

    else:
        print("No overlapping material mask pairs detected.")

    print_section("VALIDATION RESULTS")

    for diagnostic in validation["diagnostics"]:
        print(
            f"[{diagnostic['status']}] "
            f"{diagnostic['name']}: "
            f"{diagnostic['message']}"
        )

    print_section("VALIDATION SUMMARY")

    for status, count in validation["summary"].items():
        print(f"{status:10}: {count}")

    print(
        f"\nOverall status: "
        f"{validation['overall_status']}"
    )


def main() -> None:
    print_section("HOH ASSET TOOLS - TEXTURE INSPECTOR")

    while True:
        source = get_source_file()

        try:
            report = inspect_texture(source)

            print_report(report)

            destination = save_report(
                report,
                source,
            )

            print_section("INSPECTION COMPLETED")

            print(f"Report saved to: {destination}")

        except (OSError, ValueError, TypeError) as error:
            print(f"\n[ERROR] Inspection failed: {error}")

        choice = (
            input("\nInspect another TIFF file? [y/n]: ")
            .strip()
            .lower()
        )

        if choice not in {"y", "yes"}:
            break

    print("\nExiting HOH Asset Tools.")


if __name__ == "__main__":
    main()