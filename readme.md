# HoH asset tools

a python-based game asset reverse engineering, analysis, and texture reconstruction toolkit developed for heroes of hammerwatch, an action roguelite developed by crackshell.

the project focuses on reverse engineering proprietary game asset structures, analyzing multichannel tiff textures, extracting graphical and material data, and developing a custom asset processing pipeline for game modding and character sprite creation.

## overview

heroes of hammerwatch uses multichannel tiff textures containing additional pixel data beyond standard rgba channels, including material masks used by the game's rendering system.

these textures cannot always be fully processed or reconstructed using conventional image editing software without losing game-specific data or altering the original binary structure.

this toolkit bridges the gap between standard graphics applications and the game's asset format by providing programmatic access to texture channels, material masks, raw pixel data, and binary texture structures.

the project supports both texture extraction and reconstruction, enabling the development of a complete asset modification pipeline.

## current features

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

## technologies

- python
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
python -m pip install -r requirements.txt
```

## usage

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
python -m pip install ruff
python -m ruff check .
```

texture reconstruction is additionally evaluated through pixel-level comparisons, structural validation, binary comparisons, and sha-256 integrity verification.

## current limitations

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
- [ ] modified texture payload validation
- [ ] additional character texture layout validation
- [ ] automated regression testing
- [ ] material mask rendering behavior analysis
- [ ] in-game texture compatibility testing
- [ ] sprite sheet layout and animation analysis
- [ ] custom sprite sheet generation
- [ ] custom weapon and skill asset creation
- [ ] game asset packaging and mod integration
- [ ] custom character class development

## long-term objectives

the long-term objective is to develop a complete game asset processing pipeline capable of analyzing, modifying, reconstructing, and integrating custom graphical assets into heroes of hammerwatch.

the toolkit will serve as the technical foundation for developing modded playable character classes, including custom sprites, animations, weapons, abilities, visual effects, and material configurations.

## disclaimer

this is an independent reverse engineering and game modding project.

it is not affiliated with, endorsed by, or maintained by crackshell.

heroes of hammerwatch and its original game assets belong to their respective copyright holders.