from __future__ import annotations

import argparse
import hashlib
import re
import struct
from pathlib import Path

HWRR_MAGIC = b"HWRR"
DEFAULT_HEADER_SIZE = 128
DEFAULT_MAX_MATCHES = 20
DEFAULT_CONTEXT_SIZE = 48

DEFAULT_SEARCH_PATTERNS = (
    ".tif",
    ".tiff",
    ".png",
    ".dds",
    ".unit",
    ".sval",
    ".as",
    ".lang",
    ".mats",
    ".wav",
    ".ogg",
)

FILE_SIGNATURES = {
    "HWRR": b"HWRR",
    "TIFF little-endian": b"II\x2a\x00",
    "TIFF big-endian": b"MM\x00\x2a",
    "PNG": b"\x89PNG\r\n\x1a\n",
    "DDS": b"DDS ",
    "RIFF": b"RIFF",
    "ZIP": b"PK\x03\x04",
    "Zstandard": b"\x28\xb5\x2f\xfd",
    "LZ4 frame": b"\x04\x22\x4d\x18",
    "GZIP": b"\x1f\x8b\x08",
}


def print_section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def to_ascii(data: bytes) -> str:
    return "".join(chr(byte) if 32 <= byte <= 126 else "." for byte in data)


def calculate_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_archive(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Archive not found: {path}")

    data = path.read_bytes()

    if not data:
        raise ValueError("Archive is empty.")

    return data


def inspect_file_info(path: Path, data: bytes) -> None:
    print_section("FILE INFORMATION")

    print(f"File:       {path.name}")
    print(f"Path:       {path.resolve()}")
    print(f"Size:       {len(data):,} bytes")
    print(f"SHA256:     {calculate_sha256(data)}")
    print(f"Signature:  {to_ascii(data[:4])}")


def inspect_hwrr_header(data: bytes) -> None:
    print_section("HWRR HEADER")

    if data[:4] != HWRR_MAGIC:
        print("HWRR signature not detected.")
        return

    if len(data) < 5:
        print("Incomplete HWRR header.")
        return

    version = data[4]

    print("Magic:      HWRR")
    print(f"Version:    {version}")

    if version != 3:
        print("Detailed header parsing is supported for v3 only.")
        return

    if len(data) < 13:
        print("Incomplete HWRR v3 header.")
        return

    unknown_header = data[5:9]
    metadata_size = struct.unpack_from("<I", data, 9)[0]

    metadata_offset = 13
    metadata_end = metadata_offset + metadata_size

    print(f"Unknown:    {unknown_header.hex(' ').upper()}")
    print(f"Metadata:   {metadata_size:,} bytes")
    print(f"Meta start: 0x{metadata_offset:08X}")
    print(f"Meta end:   0x{metadata_end:08X}")

    if metadata_end + 4 > len(data):
        print("Invalid metadata boundary.")
        return

    resource_count = struct.unpack_from(
        "<I",
        data,
        metadata_end,
    )[0]

    print(f"Resources:  {resource_count}")
    print(f"Data start: 0x{metadata_end + 4:08X}")


def inspect_hex_header(
    data: bytes,
    header_size: int,
) -> None:
    actual_size = min(header_size, len(data))

    print_section(f"HEX HEADER ({actual_size} bytes)")

    for offset in range(0, actual_size, 16):
        chunk = data[offset : min(offset + 16, actual_size)]

        hex_view = " ".join(f"{byte:02X}" for byte in chunk)

        ascii_view = to_ascii(chunk)

        print(f"{offset:08X}  {hex_view:<47}  {ascii_view}")


def inspect_resource_references(
    data: bytes,
    patterns: tuple[str, ...],
    max_matches: int,
    context_size: int,
) -> None:
    print_section("RESOURCE REFERENCES")

    for pattern in patterns:
        encoded_pattern = re.escape(pattern.encode("utf-8"))

        matches = list(
            re.finditer(
                encoded_pattern,
                data,
                re.IGNORECASE,
            )
        )

        print(f"\n{pattern}: {len(matches)} matches")

        for match in matches[:max_matches]:
            start = max(
                0,
                match.start() - context_size,
            )

            end = min(
                len(data),
                match.end() + context_size,
            )

            context = to_ascii(data[start:end])

            print(f"  0x{match.start():08X}: {context}")

        remaining = len(matches) - max_matches

        if remaining > 0:
            print(f"  ... {remaining} additional matches")


def inspect_file_signatures(
    data: bytes,
    max_matches: int,
) -> None:
    print_section("FILE SIGNATURES")

    for name, signature in FILE_SIGNATURES.items():
        matches = list(
            re.finditer(
                re.escape(signature),
                data,
            )
        )

        print(f"\n{name}: {len(matches)} candidates")

        for match in matches[:max_matches]:
            print(f"  Offset: 0x{match.start():08X}")

        remaining = len(matches) - max_matches

        if remaining > 0:
            print(f"  ... {remaining} additional matches")


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected an integer.") from exc

    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be greater than zero.")

    return number


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect HWRR archives and binary game assets.")

    parser.add_argument(
        "archive",
        type=Path,
        help="Path to the archive or binary file.",
    )

    parser.add_argument(
        "--header-size",
        type=positive_int,
        default=DEFAULT_HEADER_SIZE,
        help="Number of header bytes to display.",
    )

    parser.add_argument(
        "--max-matches",
        type=positive_int,
        default=DEFAULT_MAX_MATCHES,
        help="Maximum displayed matches per pattern.",
    )

    parser.add_argument(
        "--context-size",
        type=positive_int,
        default=DEFAULT_CONTEXT_SIZE,
        help="Context bytes around resource references.",
    )

    parser.add_argument(
        "--search",
        action="append",
        help="Custom literal search pattern. Repeatable.",
    )

    parser.add_argument(
        "--no-hex",
        action="store_true",
        help="Skip hexadecimal header inspection.",
    )

    parser.add_argument(
        "--no-references",
        action="store_true",
        help="Skip resource reference inspection.",
    )

    parser.add_argument(
        "--no-signatures",
        action="store_true",
        help="Skip file signature inspection.",
    )

    return parser


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()

    try:
        data = read_archive(args.archive)

        print_section("HOH ASSET TOOLS - BIN INSPECTOR")

        inspect_file_info(args.archive, data)
        inspect_hwrr_header(data)

        if not args.no_hex:
            inspect_hex_header(
                data,
                args.header_size,
            )

        if not args.no_references:
            patterns = tuple(args.search) if args.search else DEFAULT_SEARCH_PATTERNS

            inspect_resource_references(
                data,
                patterns,
                args.max_matches,
                args.context_size,
            )

        if not args.no_signatures:
            inspect_file_signatures(
                data,
                args.max_matches,
            )

        print_section("INSPECTION COMPLETE")

        return 0

    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
