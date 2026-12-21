# HoH asset tools

a python-based game asset reverse engineering, binary archive reconstruction, and texture processing toolkit developed for heroes of hammerwatch, an action roguelite developed by crackshell.

the project focuses on reverse engineering proprietary game asset structures, analyzing multichannel tiff textures, extracting graphical and material data, and developing a custom asset processing pipeline for game modding and character sprite creation.

## overview

heroes of hammerwatch uses multichannel tiff textures containing additional pixel data beyond standard rgba channels, including material masks used by the game's rendering system.

these textures cannot always be fully processed or reconstructed using conventional image editing software without losing game-specific data or altering the original binary structure.

this toolkit bridges the gap between standard graphics applications and the game's asset format by providing programmatic access to texture channels, material masks, raw pixel data, and binary texture structures.

the project supports both texture extraction and reconstruction, enabling the development of a complete asset modification pipeline.

the toolkit also implements an independent reader and writer for the reverse-engineered crackshell HWRR v3 archive format, including resources omitted by the official packager during extraction.

## current features

### binary archive inspection and reconstruction

- HWRR v3 header inspection, hexadecimal dumps, resource reference and signature searches
- binary resource parsing and raw LZ4 block decompression
- extraction of ordinary resources, packed PNG textures and multichannel TIFF textures
- preservation of original metadata, resource order, compressed blocks and decoded payloads
- JSON manifest generation with SHA-256 integrity information
- lossless archive reconstruction and selective repacking of existing edited resources
- reuse of original compressed blocks for unchanged resources
- output overwrite protection

### packed texture codec and validation

- conversion between packed four-byte pixels and RGBA with material masks
- packed texture payload serialization and deserialization
- validation of uint8 data, material indices, binary masks, mask overlap and grayscale material pixels
- TIFF import, export and pixel-level round-trip checks
- standalone read-only texture validator with strict and reference comparison modes


### texture extraction and analysis

- interactive tiff file selection and path validation
- support for `.tif` and `.tiff` files
- automatic texture dimension and channel detection
- interleaved and planar channel normalization
- individual channel extraction as png images
- pixel-level statistical analysis
- rgb and rgba preview generation
- raw texture data preservation using numpy arrays
- automated output directory management
- consecutive file processing within a single session

### material mask processing

- separation of rgba channels and additional material masks
- material mask extraction and preservation
- visible and masked pixel analysis
- material coverage calculation
- empty material mask detection
- support for multichannel character texture structures

### texture reconstruction

- reconstruction from individual png channels
- reconstruction from rgba images and material masks
- reconstruction from numpy arrays
- automatic texture dimension and channel validation
- raw pixel data reconstruction
- pixel-perfect texture reconstruction
- structured reconstruction and validation reports

### tiff export and binary reconstruction

- standard multichannel tiff export
- original tiff binary template reconstruction
- preservation of original tiff metadata and binary structures through template-based export
- texture payload replacement
- structural and pixel data verification
- byte-for-byte reconstruction of validated original textures
- sha-256 integrity verification
- atomic file writing
- overwrite protection
- structured error handling

## archive processing pipeline

```text
original HWRR v3 archive (.bin)
        |
        v
bin_unpacker.py -- parse and decompress
        |
        +-- editable resources (.tif, .png, .unit, .sval, ...)
        +-- _hwrr/ (manifest, metadata, stored blocks, payloads)
        |
        v
optional asset modification and texture validation
        |
        v
bin_repacker.py -- lossless or modified mode
        |
        v
reconstructed HWRR archive (.bin)
```

`texture_codec.py` provides shared packed texture conversion and validation for the archive tools.

## texture processing pipeline

```text
original game texture
        |
        v
texture extraction
        |
        v
channel normalization
        |
        +-- rgba channels
        +-- material masks
        +-- individual png channels
        +-- raw numpy arrays
        |
        v
asset analysis and modification
        |
        v
texture reconstruction
        |
        v
structural and pixel validation
        |
        +-- standard tiff export
        |
        +-- original binary template export
        |
        v
reconstructed game texture
```

## reconstruction validation

the texture reconstruction pipeline has been successfully validated using the original wizard character texture.

| property | value |
|---|---|
| character class | wizard |
| texture dimensions | 256 x 256 |
| total channels | 9 |
| rgba channels | 4 |
| material masks | 5 |
| data type | uint8 |
| raw texture size | 589,824 bytes |
| reconstruction modes tested | 3 |
| pixel-perfect reconstruction | passed |
| binary template reconstruction | passed |
| sha-256 integrity verification | passed |
| byte-for-byte comparison | passed |

all three reconstruction modes successfully reproduced the original texture data without pixel loss or channel corruption.

original binary template reconstruction also produced files identical to the original wizard texture at the binary level.

### HWRR archive validation

lossless reconstruction and modified mode without edits were validated locally using modded sprites.

| property | result |
|---|---|
| archive version | HWRR v3 |
| resources | 97 |
| original archive size | 364,331 bytes |
| reconstructed archive size | 364,331 bytes |
| lossless mode | SHA-256 match |
| modified mode without edits | SHA-256 match |
| packed multichannel texture round-trip | 7/7 tested payloads identical |

modified TIFF, PNG and language resources were also tested through a repack/unpack round-trip during development. these checks establish data reconstruction, not acceptance of edited archives by the game engine.

## technologies

- python 3.11+
- LZ4
- struct and argparse
- setuptools / pyproject.toml
- numpy
- pillow
- tifffile
- hashlib
- ruff
- git

## technical concepts

- reverse engineering
- digital image processing
- multichannel texture analysis
- binary file structure analysis
- binary payload manipulation
- binary serialization and deserialization
- block compression and decompression
- manifest-based resource reconstruction
- lossless texture reconstruction
- material mask processing
- multidimensional array manipulation
- cryptographic hash verification
- data integrity validation
- atomic file operations
- computer graphics
- sprite sheet processing
- game asset pipeline automation
- game modding

## installation

clone the repository:

```bash
git clone https://github.com/yarina-lives-off-coffee/hoh-asset-tools.git
cd hoh-asset-tools
```

create a virtual environment:

```bash
python -m venv .venv
```

activate the virtual environment on windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

install the required dependencies:

```bash
python -m pip install .
```

for development, install the optional development dependencies in editable mode:

```bash
python -m pip install -e ".[dev]"
```

all dependencies are managed through `pyproject.toml`.

## project components

| module | responsibility |
|---|---|
| `bin_inspector.py` | binary inspection and resource reference discovery |
| `bin_unpacker.py` | HWRR archive parsing and extraction |
| `bin_repacker.py` | HWRR archive reconstruction and selective repacking |
| `texture_codec.py` | shared packed texture encoding, decoding and validation |
| `extract_channels.py` | interactive TIFF channel extraction and analysis |
| `build_texture.py` | interactive multichannel texture reconstruction |
| `validate_texture.py` | standalone texture compatibility checks |

## usage

### archive inspection

```bash
python bin_inspector.py "path/to/mod.bin"
python bin_inspector.py "path/to/mod.bin" --search ".tif" --header-size 256
```

### archive extraction

```bash
python bin_unpacker.py "path/to/mod.bin" "output/mod_extracted"
```

use a new destination directory. keep the generated `_hwrr/` directory intact: its manifest, metadata and original resource blocks are required for repacking.

### archive reconstruction

```bash
python bin_repacker.py "output/mod_extracted" "output/mod_lossless.bin" --mode lossless
```

lossless mode reconstructs the original archive without applying edits. to apply changes to supported existing extracted resources, use:

```bash
python bin_repacker.py "output/mod_extracted" "output/mod_modified.bin" --mode modified
```

use a new output filename for each run. unchanged resources retain their original stored bytes. do not edit the preserved `_hwrr/` data.

### texture validation

```bash
python validate_texture.py "output/mod_extracted/players/necromancer.tif" --strict
python validate_texture.py "path/to/custom.tif" --reference "path/to/reference.tif"
```

strict mode rejects pixel differences after an editable texture round-trip. reference mode compares texture dimensions and channel count. validation is read-only and does not guarantee in-game compatibility.


### texture extraction

launch the texture channel extractor:

```bash
python extract_channels.py
```

enter the path to a tiff texture when prompted.

the application extracts individual image channels, generates image previews, preserves raw pixel data, and displays statistical information about the texture.

### texture reconstruction

launch the texture builder:

```bash
python build_texture.py
```

select one of the available reconstruction modes:

```text
1. build from individual png channels
2. build from rgba and material masks
3. build from numpy array
0. exit
```

provide the character class and the corresponding source files.

the application reconstructs the multichannel texture array, analyzes material coverage, and validates the resulting texture data.

### texture export

after successful reconstruction, select an export mode:

```text
1. standard multichannel tiff
2. original tiff binary template
0. cancel export
```

standard tiff export generates a multichannel tiff file from the reconstructed texture array.

original binary template export uses an existing game texture as a reference to preserve its binary structure while replacing the corresponding pixel payload.

the exported texture undergoes structural verification, pixel data validation, and integrity checks.

## code quality

static code analysis is performed using ruff.

```bash
python -m ruff check .
python -m ruff format --check .
```

texture reconstruction is additionally evaluated through pixel-level comparisons, structural validation, binary comparisons, and sha-256 integrity verification.

## current limitations

- archive support is currently limited to the investigated HWRR v3 layout
- adding or removing archive resources, editing archive metadata and building archives from scratch are not implemented
- modified archive textures must retain their original dimensions and material count
- packed texture encoding may quantize alpha or normalize unused channel data; arbitrary textures are not guaranteed lossless
- unknown header fields are preserved rather than regenerated
- only the first page of a tiff file is processed
- only 8-bit unsigned integer textures are currently supported
- the rendering semantics of individual material masks are still under investigation
- binary template reconstruction depends on compatibility with the reference texture structure
- byte-for-byte reconstruction has been validated for the wizard character texture
- compatibility with additional character texture layouts requires further testing
- modified texture compatibility with the game engine has not yet been fully validated

## development roadmap

- [x] multichannel tiff analysis
- [x] individual channel extraction
- [x] rgb and rgba preview generation
- [x] raw texture data preservation
- [x] material mask extraction and analysis
- [x] multichannel texture reconstruction
- [x] standard tiff export
- [x] original binary template reconstruction
- [x] pixel-perfect reconstruction validation
- [x] byte-for-byte reconstruction validation
- [x] sha-256 integrity verification
- [x] HWRR v3 binary inspection and extraction
- [x] raw LZ4 block compression and decompression
- [x] lossless archive reconstruction with SHA-256 verification
- [x] packed texture codec and standalone validation
- [x] selective resource repacking and development round-trip checks
- [ ] local and in-game validation of edited archives
- [ ] resource addition, removal and metadata serialization
- [ ] archive creation from scratch
- [ ] additional character texture layout validation
- [ ] automated regression testing
- [ ] material mask rendering behavior analysis
- [ ] in-game texture compatibility testing
- [ ] sprite sheet layout and animation analysis
- [ ] custom sprite sheet generation
- [ ] custom weapon and skill asset creation
- [ ] custom mod integration and multiplayer validation
- [ ] custom character class development

## long-term objectives

the long-term objective is to develop a complete game asset processing pipeline capable of analyzing, modifying, reconstructing, and integrating custom graphical assets into heroes of hammerwatch.

the toolkit will serve as the technical foundation for developing modded playable character classes, including custom sprites, animations, weapons, abilities, visual effects, and material configurations.

## disclaimer

this is an independent reverse engineering and game modding project.

it is not affiliated with, endorsed by, or maintained by crackshell.

heroes of hammerwatch and its original game assets belong to their respective copyright holders.