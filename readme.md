# hoh asset tools

a python-based game asset analysis and processing toolkit developed for heroes of hammerwatch, an action roguelite developed by crackshell.

the project focuses on reverse engineering game texture structures, analyzing multichannel tiff files, extracting graphical data, and developing a custom asset processing pipeline for game modding and custom character sprite creation afterwards.

## overview

heroes of hammerwatch uses multichannel tiff textures that may contain additional pixel data beyond standard rgba channels. these textures cannot always be fully processed or reconstructed using conventional image editing software.

this toolkit aims to bridge the gap between standard graphics applications and the game's asset format by providing programmatic access to texture data and individual image channels.

## current features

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
- structured error handling

## technologies

- python
- numpy
- pillow
- tifffile
- ruff
- git

## technical concepts

- reverse engineering
- digital image processing
- multichannel texture analysis
- binary data processing
- multidimensional array manipulation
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

launch the texture channel extractor:

```bash
python extract_channels.py
```

enter the path to a tiff texture when prompted.

the application extracts individual image channels, generates image previews, preserves raw pixel data, and displays statistical information about the texture.

## code quality

static code analysis is performed using ruff.

```bash
python -m pip install ruff
python -m ruff check .
```

## current limitations

- only the first page of a tiff file is processed
- only 8-bit unsigned integer textures are currently supported
- additional game-specific texture channels are still under investigation
- custom texture reconstruction and in-game compatibility have not yet been validated