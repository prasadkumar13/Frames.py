# Frames.py — Smart Video Frame Extraction

A Windows Python CLI tool for extracting clean, searchable keyframes from local videos or YouTube URLs. Detects scene changes, filters out blurry, very dark, and near-duplicate frames, builds labeled `5x5` contact sheets, extracts embedded or sidecar subtitles, and writes a structured `index.csv`.

---

## Features

- **Local & YouTube input:** Works with `.mp4`, `.mkv`, `.mov`, `.webm`, and YouTube URLs (downloads into `output/<video-name>/video.mp4` via `yt-dlp`).
- **Three extraction modes:**
  - `smart` *(default)* — extracts frames at scene cuts using HSV histogram + pixel difference detection, plus clean intra-scene visual shifts respecting `--min-gap`.
  - `every` — extracts frames at a fixed interval (`--seconds N`, default `5`).
  - `best` — evaluates each detected scene and saves its sharpest frame (Laplacian variance).
- **Quality filtering (`smart` and `best`):**
  - Removes near-duplicate frames using 64-bit dHash Hamming distance and histogram correlation.
  - Removes blurry frames (low Laplacian variance) and very dark frames (low mean + 95th-percentile luma).
  - Always drops pure black (`mean luma < 5`) or pure white flash (`mean luma > 250`) frames, even at scene boundaries, while preserving the first visible frame of each scene.
- **Optional CLIP AI mode (`--ai`):**
  - Runs OpenCLIP `ViT-B-32` (`openai` weights, `~577 MB` cached on first `--ai` run inside `models/`).
  - Semantically deduplicates consecutive candidate frames (drops if cosine similarity `> 0.92`, configurable via `--ai-threshold`, while never dropping the first frame).
  - Generates up to 5 zero-shot scene tags per frame (`tags` column) and saves normalized embeddings (`embeddings.npy`).
  - Automatically uses CUDA GPU (`fp16`) when available and falls back to CPU otherwise; if torch/CLIP fails to load, warns clearly and finishes with math-only extraction (`exit 0`).
- **Natural-language frame search (`--search`):** Query any `--ai`-extracted output folder (`--in`) by text description using CLIP embeddings.
- **Contact sheets:** Renders `5x5` JPEG grids (`sheets/sheet_001.jpg`, ...) with `MM:SS` timestamps and scene numbers.
- **Subtitle matching:** Automatically extracts embedded text subtitles (e.g. `.mkv`) or sidecar `.srt` files and populates the `dialogue` column in `index.csv`.
- **Stream duration validation:** Uses `ffprobe` video stream metadata and actual scanned frames rather than trusting potentially inaccurate container durations.

---

## Requirements & Installation

- Python 3.10+
- FFmpeg & FFprobe (available on `PATH`)
- Python packages:

```bash
pip install -r requirements.txt
```

(`opencv-python`, `yt-dlp`, `Pillow`, `numpy`, and optional `torch`, `torchvision`, `open_clip_torch` for `--ai` / `--search`)

---

## Usage Examples

```bash
# Smart scene-based extraction from a YouTube URL
python Frames.py "https://youtu.be/U0EI7XFkkV4" --mode smart

# Smart extraction from a local MKV (also extracts embedded subtitles if present)
python Frames.py episode.mkv --mode smart

# Fixed interval extraction every 5 seconds
python Frames.py video.mp4 --mode every --seconds 5

# Sharpest frame per detected scene
python Frames.py video.mp4 --mode best

# CLIP AI semantic deduplication + auto-tags + embeddings
python Frames.py "https://youtu.be/U0EI7XFkkV4" --mode smart --ai

# Natural-language search across extracted AI frames
python Frames.py --search "motorcycle night" --in output\Farak-Taare-Official-Music-Video
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--mode` | `smart` | Extraction mode: `smart`, `every`, or `best` |
| `--seconds` | `5.0` | Interval in seconds for `--mode every` |
| `--min-gap` | `1.0` | Minimum gap in seconds between scene detections |
| `--threshold` | `0.32` | Scene-change sensitivity (`0.01`–`1.0`, lower = more sensitive) |
| `--ai` | `False` | Enable OpenCLIP `ViT-B-32` semantic deduplication, auto-tagging, and embeddings |
| `--ai-threshold` | `0.92` | Cosine similarity cutoff for `--ai` duplicate removal |
| `--search` | `None` | Search an `--ai`-indexed output folder by text query |
| `--in` | `None` | Extracted output directory for `--search` |
| `--top` | `10` | Number of matches to show in `--search` |
| `--out` | `output/<video-name>` | Custom output directory |
| `--force` | `False` | Overwrite existing extracted output without prompting |

---

## Output Structure

By default, results are saved inside the project folder under `output/<video-name>/`:

```text
output/<video-name>/
├── video.mp4          # Present when source is a URL
├── index.csv          # Searchable frame metadata, dialogue, AI tags & similarity
├── embeddings.npy     # Normalized CLIP image embeddings (created with --ai)
├── frames/
│   ├── frame_0001.jpg
│   └── ...
└── sheets/
    ├── sheet_001.jpg  # 5x5 contact sheets with MM:SS labels
    └── ...
```

### `index.csv` Columns

`frame_file, timestamp_sec, timestamp_mmss, scene_number, sharpness, dialogue, tags, ai_similarity_to_prev`

*(In math-only mode without `--ai`, `tags` and `ai_similarity_to_prev` remain empty for full compatibility.)*

---

## Author

**Prasad Kumar Pradhan** — CSE (AI & ML), GITA Autonomous College, Bhubaneswar  
GitHub: [@prasadkumar13](https://github.com/prasadkumar13)  
LinkedIn: [linkedin.com/in/prasad-kumar-b47bb7378](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
