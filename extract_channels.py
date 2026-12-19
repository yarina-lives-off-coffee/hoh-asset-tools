from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


def get_source_file() -> Path:
    source: Path | None = None

    while source is None:
        user_input = input(
            "\nEnter TIFF source file path: "
        ).strip().strip('"').strip("'")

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


def extract_channels(source: Path) -> None:
    output = OUTPUT_DIR / source.stem
    output.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffFile(source) as tif:
        page = tif.pages[0]
        raw_texture = page.asarray()
        axes = page.axes

    texture: np.ndarray

    if axes == "SYX":
        texture = np.moveaxis(raw_texture, 0, -1)

    elif axes == "YX":
        texture = raw_texture[:, :, np.newaxis]

    elif axes == "YXS":
        texture = raw_texture

    else:
        raise ValueError(f"Unsupported TIFF axes: {axes}")

    if texture.ndim != 3:
        raise ValueError(
            f"Unsupported texture shape: {texture.shape}"
        )

    if texture.dtype != np.uint8:
        raise ValueError(
            f"Unsupported data type: {texture.dtype}"
        )

    height, width, channels = texture.shape

    print("\n" + "=" * 60)
    print("TIFF TEXTURE ANALYSIS")
    print("=" * 60)

    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Width: {width} px")
    print(f"Height: {height} px")
    print(f"Channels: {channels}")
    print(f"Data type: {texture.dtype}")
    print(f"Original axes: {axes}")
    print(f"Raw data size: {texture.nbytes:,} bytes")

    for index in range(channels):
        channel = texture[:, :, index]
        filename = output / f"channel_{index}.png"

        Image.fromarray(channel).save(filename)

        unique_values = np.unique(channel)

        print("\n" + "-" * 60)
        print(f"CHANNEL {index}")
        print("-" * 60)

        print(f"Min: {channel.min()}")
        print(f"Max: {channel.max()}")
        print(f"Mean: {channel.mean():.2f}")
        print(f"Unique values: {len(unique_values)}")
        print(f"Non-zero pixels: {np.count_nonzero(channel)}")

        if len(unique_values) <= 32:
            print(f"Values: {unique_values.tolist()}")

        print(f"Saved: {filename.name}")

    if channels >= 3:
        Image.fromarray(
            texture[:, :, :3].copy()
        ).save(output / f"{source.stem}_rgb.png")

    if channels >= 4:
        Image.fromarray(
            texture[:, :, :4].copy()
        ).save(output / f"{source.stem}_rgba.png")

    np.save(
        output / f"{source.stem}_raw.npy",
        texture,
    )

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Results saved to: {output}")


def main() -> None:
    print("=" * 60)
    print("HOH ASSET TOOLS | TEXTURE CHANNEL EXTRACTOR")
    print("=" * 60)

    while True:
        source: Path = get_source_file()

        try:
            extract_channels(source)

        except (OSError, ValueError, tifffile.TiffFileError) as error:
            print(f"\n[ERROR] Extraction failed: {error}")

        choice = input(
            "\nInspect another TIFF file? [y/n]: "
        ).strip().lower()

        if choice not in {"y", "yes"}:
            break

    print("\nExiting HOH Asset Tools.")


if __name__ == "__main__":
    main()