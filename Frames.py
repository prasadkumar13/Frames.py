"""Frames.py — Smart video frame extraction, quality filtering, contact sheets & subtitle indexing."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output"

FFMPEG_CANDIDATES = [
    Path(r"E:\GameDev\FFmpeg\bin\ffmpeg.exe"),
]
FFPROBE_CANDIDATES = [
    Path(r"E:\GameDev\FFmpeg\bin\ffprobe.exe"),
]
SEARCH_ROOTS = [Path(r"E:\GameDev"), Path(r"E:\apps")]

# Quality & scene detection defaults
DEFAULT_THRESHOLD = 0.32
DEFAULT_MIN_GAP_SEC = 1.0
DEFAULT_EVERY_SEC = 5.0

DARK_MEAN_LUMA = 15.0
DARK_P95_LUMA = 40.0
BLUR_LAPLACIAN_MIN = 35.0
DHASH_DUPLICATE_MAX_DIST = 5
HIST_CORR_DUPLICATE_MIN = 0.985

SHEET_COLS = 5
SHEET_ROWS = 5
SHEET_PER_PAGE = SHEET_COLS * SHEET_ROWS
TILE_WIDTH = 320
TILE_HEIGHT = 180
TILE_LABEL_HEIGHT = 34
TILE_GAP = 14
SHEET_PADDING = 24
SHEET_HEADER_HEIGHT = 48

SUBTITLE_TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


@dataclass
class VideoInfo:
    """Validated metadata for a video file."""

    path: Path
    title: str
    width: int
    height: int
    fps: float
    stream_duration_sec: float
    container_duration_sec: float
    nb_frames_reported: int


@dataclass
class SubtitleCue:
    """A single subtitle cue with start/end timestamps in seconds."""

    start_sec: float
    end_sec: float
    text: str


@dataclass
class ExtractedFrame:
    """Metadata for a kept frame."""

    frame_file: str
    timestamp_sec: float
    timestamp_mmss: str
    scene_number: int
    sharpness: float
    dialogue: str
    image_path: Path


@dataclass
class ExtractionStats:
    """Counters and output summary for a run."""

    scenes_detected: int = 0
    frames_kept: int = 0
    duplicates_removed: int = 0
    blurry_removed: int = 0
    dark_removed: int = 0
    sheets_created: int = 0
    actual_duration_sec: float = 0.0
    total_frames_scanned: int = 0


def find_binary(name: str, preferred: list[Path]) -> Optional[Path]:
    """Locate ffmpeg/ffprobe without touching C: installs."""
    for candidate in preferred:
        if candidate.is_file():
            return candidate
    for root in SEARCH_ROOTS:
        if root.exists():
            matches = list(root.rglob(name))
            if matches:
                return matches[0]
    found = shutil.which(name)
    return Path(found) if found else None


def is_url(value: str) -> bool:
    """Return True if the input looks like a URL (e.g. YouTube)."""
    lowered = value.strip().lower()
    return lowered.startswith(("http://", "https://")) or "youtube.com/" in lowered or "youtu.be/" in lowered


def slugify_name(name: str) -> str:
    """Convert a video title or filename stem into a safe Windows folder name."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    cleaned = re.sub(r"[\s_]+", "-", cleaned).strip(".- ")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned[:80] or "video"


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS (or H:MM:SS if >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_rate(rate_str: Optional[str]) -> float:
    """Parse an ffprobe rational frame rate like '30000/1001'."""
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def parse_duration_tag(raw: Optional[str]) -> float:
    """Parse MKV tag duration strings like '00:00:30.000000000' or float seconds."""
    if not raw or raw == "N/A":
        return 0.0
    raw = raw.strip()
    if ":" in raw:
        parts = raw.split(":")
        try:
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            if len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def probe_video(video_path: Path, ffprobe_path: Optional[Path], title_override: Optional[str] = None) -> VideoInfo:
    """Validate video stream metadata with ffprobe (preferred) + OpenCV cross-check."""
    stream_dur = 0.0
    container_dur = 0.0
    width = 0
    height = 0
    fps = 0.0
    nb_frames = 0

    if ffprobe_path is not None:
        cmd = [
            str(ffprobe_path),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration,nb_frames:stream_tags=DURATION:format=duration",
            "-of",
            "json",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                data = json.loads(proc.stdout)
                streams = data.get("streams") or []
                if not streams:
                    raise ValueError(f"No video stream found in '{video_path}'.")
                st = streams[0]
                width = int(st.get("width") or 0)
                height = int(st.get("height") or 0)
                fps = parse_rate(st.get("avg_frame_rate")) or parse_rate(st.get("r_frame_rate"))
                stream_dur = parse_duration_tag(st.get("duration"))
                if stream_dur <= 0:
                    tags = st.get("tags") or {}
                    stream_dur = parse_duration_tag(tags.get("DURATION") or tags.get("duration"))
                if st.get("nb_frames") and str(st.get("nb_frames")).isdigit():
                    nb_frames = int(st["nb_frames"])
                fmt = data.get("format") or {}
                container_dur = parse_duration_tag(fmt.get("duration"))
            except json.JSONDecodeError:
                pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file '{video_path}'.")
    try:
        cv_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        cv_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    if width <= 0:
        width = cv_w
    if height <= 0:
        height = cv_h
    if fps <= 0:
        fps = cv_fps if cv_fps > 0 else 30.0
    if nb_frames <= 0:
        nb_frames = cv_frames
    if stream_dur <= 0:
        if nb_frames > 0 and fps > 0:
            stream_dur = nb_frames / fps
        elif container_dur > 0:
            stream_dur = container_dur
    if container_dur <= 0:
        container_dur = stream_dur

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions in '{video_path}'.")

    return VideoInfo(
        path=video_path,
        title=title_override or video_path.stem,
        width=width,
        height=height,
        fps=fps,
        stream_duration_sec=stream_dur,
        container_duration_sec=container_dur,
        nb_frames_reported=nb_frames,
    )


def prepare_output_dir(out_dir: Path, force: bool, keep_existing_video: bool = False) -> None:
    """Protect against silently mixing old frames when output folder exists."""
    if out_dir.exists():
        existing_items = [p for p in out_dir.iterdir() if not (keep_existing_video and p.name == "video.mp4")]
        has_previous_run = (out_dir / "frames").exists() or (out_dir / "sheets").exists() or (out_dir / "index.csv").exists() or bool(existing_items)
        if has_previous_run and not force:
            if sys.stdin.isatty():
                answer = input(f"Output folder already exists ({out_dir}). Overwrite extracted files? [y/N]: ").strip().lower()
                if answer not in {"y", "yes"}:
                    raise SystemExit("Aborted by user. Pass --force or --out <new_folder> to proceed.")
            else:
                raise RuntimeError(
                    f"Output folder '{out_dir}' already exists. Pass --force to overwrite or --out <folder>."
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("frames", "sheets"):
        sub_path = out_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)
        sub_path.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "index.csv"
    if idx_path.exists():
        idx_path.unlink()


def download_youtube(
    url: str,
    custom_out: Optional[Path],
    ffmpeg_path: Optional[Path],
    force: bool,
) -> tuple[Path, Path, str]:
    """Download a YouTube video with yt-dlp into output/<slug>/video.mp4."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is required for URL downloads. Install it in the project venv.") from exc

    ffmpeg_dir = str(ffmpeg_path.parent) if ffmpeg_path else None
    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if ffmpeg_dir:
        probe_opts["ffmpeg_location"] = ffmpeg_dir

    print(f"Fetching video metadata: {url}")
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch YouTube URL '{url}': {exc}") from exc

    if not info:
        raise RuntimeError(f"Could not retrieve metadata for URL '{url}'.")

    title = str(info.get("title") or "youtube-video")
    slug = slugify_name(title)
    out_dir = custom_out if custom_out is not None else (DEFAULT_OUTPUT_ROOT / slug)

    prepare_output_dir(out_dir, force=force, keep_existing_video=True)
    target_mp4 = out_dir / "video.mp4"

    if target_mp4.exists() and target_mp4.stat().st_size > 0:
        print(f"Using cached downloaded video: {target_mp4}")
        return target_mp4, out_dir, title

    base_opts = {
        "format": (
            "bv*[height<=1080][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/"
            "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/"
            "b[height<=1080][ext=mp4]/"
            "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
    }
    if ffmpeg_dir:
        base_opts["ffmpeg_location"] = ffmpeg_dir

    print(f"Downloading '{title}' -> {target_mp4}")
    attempts = [
        dict(base_opts),
        {**base_opts, "extractor_args": {"youtube": {"player_client": ["android_vr", "web"]}}},
        {**base_opts, "format": "b[height<=1080][ext=mp4]/bv*[protocol*=m3u8][height<=1080]+ba[protocol*=m3u8]/b"},
    ]
    last_exc: Optional[Exception] = None
    for idx, dl_opts in enumerate(attempts):
        try:
            for part_file in out_dir.glob("video.*.part*"):
                part_file.unlink(missing_ok=True)
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([url])
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if idx < len(attempts) - 1:
                print(f"  Download attempt {idx + 1} failed ({exc}); retrying with fallback stream...")
    if last_exc is not None:
        raise RuntimeError(f"Download failed for '{url}': {last_exc}") from last_exc

    if not target_mp4.exists():
        # Fallback if yt-dlp saved another extension
        candidates = sorted(out_dir.glob("video.*"))
        media_files = [p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
        if not media_files:
            raise RuntimeError("yt-dlp finished but no video file was created.")
        if media_files[0] != target_mp4 and ffmpeg_path:
            subprocess.run(
                [str(ffmpeg_path), "-v", "error", "-y", "-i", str(media_files[0]), "-c", "copy", str(target_mp4)],
                check=False,
            )
            if target_mp4.exists():
                media_files[0].unlink(missing_ok=True)
            else:
                target_mp4 = media_files[0]
        else:
            target_mp4 = media_files[0]

    return target_mp4, out_dir, title


def parse_srt_timestamp(ts: str) -> float:
    """Convert SRT timestamp 'HH:MM:SS,mmm' to seconds."""
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) != 3:
        return 0.0
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def parse_srt_text(content: str) -> list[SubtitleCue]:
    """Parse raw .srt text into clean SubtitleCue entries."""
    cues: list[SubtitleCue] = []
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    time_re = re.compile(r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})")
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = None
        text_start = 0
        for idx, line in enumerate(lines[:3]):
            match = time_re.search(line)
            if match:
                text_start = idx + 1
                break
        if not match:
            continue
        start_sec = parse_srt_timestamp(match.group(1))
        end_sec = parse_srt_timestamp(match.group(2))
        raw_text = " ".join(lines[text_start:])
        clean_text = re.sub(r"<[^>]+>", "", raw_text)
        clean_text = re.sub(r"\{\\[^}]+\}", "", clean_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if clean_text:
            cues.append(SubtitleCue(start_sec=start_sec, end_sec=end_sec, text=clean_text))
    return cues


def load_subtitles(
    video_path: Path,
    ffmpeg_path: Optional[Path],
    ffprobe_path: Optional[Path],
) -> list[SubtitleCue]:
    """Load sidecar .srt or extract embedded text subtitles (e.g., from MKV)."""
    direct_srt = video_path.with_suffix(".srt")
    if direct_srt.is_file():
        try:
            return parse_srt_text(direct_srt.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass

    lang_srts = sorted(video_path.parent.glob(f"{video_path.stem}.*.srt"))
    if lang_srts:
        try:
            return parse_srt_text(lang_srts[0].read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass

    if ffmpeg_path is None or ffprobe_path is None:
        return []

    probe_cmd = [
        str(ffprobe_path),
        "-v",
        "error",
        "-select_streams",
        "s",
        "-show_entries",
        "stream=index,codec_name:stream_tags=language",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        streams = (json.loads(proc.stdout)).get("streams") or []
    except json.JSONDecodeError:
        return []

    text_streams = [
        (i, st) for i, st in enumerate(streams)
        if str(st.get("codec_name", "")).lower() in SUBTITLE_TEXT_CODECS
    ]
    if not text_streams:
        return []

    # Prefer English track if tagged, otherwise first text subtitle stream.
    chosen_sub_idx = text_streams[0][0]
    for sub_idx, st in text_streams:
        lang = str((st.get("tags") or {}).get("language", "")).lower()
        if lang in {"en", "eng"}:
            chosen_sub_idx = sub_idx
            break

    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        tmp_srt = Path(tmp.name)
    try:
        extract_cmd = [
            str(ffmpeg_path),
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-map",
            f"0:s:{chosen_sub_idx}",
            "-f",
            "srt",
            str(tmp_srt),
        ]
        res = subprocess.run(extract_cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and tmp_srt.is_file() and tmp_srt.stat().st_size > 0:
            return parse_srt_text(tmp_srt.read_text(encoding="utf-8", errors="replace"))
    finally:
        tmp_srt.unlink(missing_ok=True)
    return []


def match_dialogue(cues: list[SubtitleCue], timestamp_sec: float, max_gap_sec: float = 2.0) -> str:
    """Match dialogue cue active at or nearest to the given timestamp."""
    if not cues:
        return ""
    active = [c.text for c in cues if c.start_sec <= timestamp_sec <= c.end_sec]
    if active:
        return " | ".join(active)

    best_cue: Optional[SubtitleCue] = None
    best_dist = max_gap_sec + 1e-6
    for cue in cues:
        if timestamp_sec < cue.start_sec:
            dist = cue.start_sec - timestamp_sec
        else:
            dist = timestamp_sec - cue.end_sec
        if dist < best_dist:
            best_dist = dist
            best_cue = cue
    return best_cue.text if best_cue is not None else ""


def compute_signatures(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Compute compact visual descriptors for fast scene/quality/duplicate checks."""
    h, w = frame_bgr.shape[:2]
    # Normalize size for consistent sharpness and very fast histogram math.
    target_w = 640
    scale = target_w / max(w, 1)
    norm_bgr = cv2.resize(frame_bgr, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    gray_norm = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)

    sharpness = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray_norm))
    p95_luma = float(np.percentile(gray_norm, 95))

    tiny_bgr = cv2.resize(norm_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    tiny_gray = cv2.cvtColor(tiny_bgr, cv2.COLOR_BGR2GRAY)
    tiny_hsv = cv2.cvtColor(tiny_bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([tiny_hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    hist_flat = hist.flatten().astype(np.float32)

    dhash_img = cv2.resize(gray_norm, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = (dhash_img[:, 1:] > dhash_img[:, :-1]).flatten()

    return hist_flat, tiny_gray, dhash, sharpness, mean_luma, p95_luma, float(w)


def scene_difference(
    prev_hist: np.ndarray,
    prev_gray: np.ndarray,
    cur_hist: np.ndarray,
    cur_gray: np.ndarray,
) -> float:
    """Normalized [0, 1] difference combining HSV histogram Bhattacharyya + pixel diff."""
    hist_dist = float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_BHATTACHARYYA))
    pixel_dist = float(np.mean(cv2.absdiff(prev_gray, cur_gray))) / 255.0
    return 0.75 * hist_dist + 0.25 * pixel_dist


def is_near_duplicate(
    hist: np.ndarray,
    dhash: np.ndarray,
    recent_kept: Iterable[tuple[np.ndarray, np.ndarray]],
) -> bool:
    """Detect visually near-identical frames against recently kept frames."""
    for prev_hist, prev_dhash in recent_kept:
        hamming = int(np.count_nonzero(dhash != prev_dhash))
        if hamming <= DHASH_DUPLICATE_MAX_DIST:
            return True
        corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
        if corr >= HIST_CORR_DUPLICATE_MIN:
            return True
    return False


def check_quality_rejection(
    hist: np.ndarray,
    dhash: np.ndarray,
    sharpness: float,
    mean_luma: float,
    p95_luma: float,
    recent_kept: Iterable[tuple[np.ndarray, np.ndarray]],
) -> Optional[str]:
    """Return rejection reason ('dark', 'blurry', 'duplicate') or None if clean."""
    if mean_luma < DARK_MEAN_LUMA and p95_luma < DARK_P95_LUMA:
        return "dark"
    if sharpness < BLUR_LAPLACIAN_MIN:
        return "blurry"
    if is_near_duplicate(hist, dhash, recent_kept):
        return "duplicate"
    return None


def save_jpeg(frame_bgr: np.ndarray, path: Path, quality: int = 92) -> None:
    """Save BGR OpenCV frame as JPEG reliably even on Unicode Windows paths."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode frame JPEG: {path}")
    path.write_bytes(buf.tobytes())


def load_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp Windows TTF font for contact sheet labels."""
    candidates = [
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
    ]
    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_contact_sheets(
    frames: list[ExtractedFrame],
    sheets_dir: Path,
    title: str,
    mode: str,
) -> int:
    """Render 5x5 contact sheets with MM:SS timestamps into sheets/sheet_001.jpg..."""
    if not frames:
        return 0

    header_font = load_ui_font(22)
    label_font = load_ui_font(19)
    total_sheets = math.ceil(len(frames) / SHEET_PER_PAGE)

    canvas_w = SHEET_PADDING * 2 + SHEET_COLS * TILE_WIDTH + (SHEET_COLS - 1) * TILE_GAP
    cell_h = TILE_HEIGHT + TILE_LABEL_HEIGHT
    canvas_h = SHEET_PADDING * 2 + SHEET_HEADER_HEIGHT + SHEET_ROWS * cell_h + (SHEET_ROWS - 1) * TILE_GAP

    for page_idx in range(total_sheets):
        chunk = frames[page_idx * SHEET_PER_PAGE : (page_idx + 1) * SHEET_PER_PAGE]
        sheet = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)

        header_text = f"{title}   |   mode: {mode}   |   sheet {page_idx + 1}/{total_sheets}   |   frames {page_idx * SHEET_PER_PAGE + 1}-{page_idx * SHEET_PER_PAGE + len(chunk)}"
        draw.text((SHEET_PADDING, SHEET_PADDING + 4), header_text[:115], fill=(230, 236, 245), font=header_font)
        draw.line(
            [(SHEET_PADDING, SHEET_PADDING + SHEET_HEADER_HEIGHT - 8), (canvas_w - SHEET_PADDING, SHEET_PADDING + SHEET_HEADER_HEIGHT - 8)],
            fill=(52, 58, 72),
            width=2,
        )

        for idx, item in enumerate(chunk):
            row = idx // SHEET_COLS
            col = idx % SHEET_COLS
            x = SHEET_PADDING + col * (TILE_WIDTH + TILE_GAP)
            y = SHEET_PADDING + SHEET_HEADER_HEIGHT + row * (cell_h + TILE_GAP)

            draw.rectangle([x - 1, y - 1, x + TILE_WIDTH, y + cell_h], fill=(28, 32, 42), outline=(62, 68, 84), width=1)
            with Image.open(item.image_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((TILE_WIDTH, TILE_HEIGHT), Image.Resampling.LANCZOS)
                paste_x = x + (TILE_WIDTH - rgb.width) // 2
                paste_y = y + (TILE_HEIGHT - rgb.height) // 2
                sheet.paste(rgb, (paste_x, paste_y))

            label_y = y + TILE_HEIGHT
            draw.rectangle([x, label_y, x + TILE_WIDTH, y + cell_h], fill=(22, 25, 34))
            label = f"{item.timestamp_mmss}   |   Scene {item.scene_number}"
            draw.text((x + 10, label_y + 6), label, fill=(242, 246, 252), font=label_font)

        sheet_path = sheets_dir / f"sheet_{page_idx + 1:03d}.jpg"
        sheet.save(sheet_path, quality=92)

    return total_sheets


def extract_frames(
    video_info: VideoInfo,
    out_dir: Path,
    mode: str,
    threshold: float,
    min_gap: float,
    every_seconds: float,
    cues: list[SubtitleCue],
) -> tuple[list[ExtractedFrame], ExtractionStats]:
    """Stream frames from video and execute smart / every / best extraction."""
    frames_dir = out_dir / "frames"
    stats = ExtractionStats()
    kept_frames: list[ExtractedFrame] = []
    recent_kept: list[tuple[np.ndarray, np.ndarray]] = []

    cap = cv2.VideoCapture(str(video_info.path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open '{video_info.path}' with OpenCV.")

    fps = video_info.fps if video_info.fps > 0 else 30.0
    stream_limit_sec = video_info.stream_duration_sec if video_info.stream_duration_sec > 0 else None

    def record_frame(
        frame_bgr: np.ndarray,
        ts_sec: float,
        scene_num: int,
        sharpness: float,
        hist: np.ndarray,
        dhash: np.ndarray,
    ) -> None:
        idx = len(kept_frames) + 1
        fname = f"frame_{idx:04d}.jpg"
        save_jpeg(frame_bgr, frames_dir / fname)
        kept_frames.append(
            ExtractedFrame(
                frame_file=fname,
                timestamp_sec=round(ts_sec, 3),
                timestamp_mmss=format_mmss(ts_sec),
                scene_number=scene_num,
                sharpness=round(sharpness, 2),
                dialogue=match_dialogue(cues, ts_sec),
                image_path=frames_dir / fname,
            )
        )
        recent_kept.append((hist, dhash))
        if len(recent_kept) > 8:
            recent_kept.pop(0)

    def apply_rejection_count(reason: str) -> None:
        if reason == "duplicate":
            stats.duplicates_removed += 1
        elif reason == "dark":
            stats.dark_removed += 1
        elif reason == "blurry":
            stats.blurry_removed += 1

    prev_hist: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    last_kept_hist: Optional[np.ndarray] = None
    last_kept_gray: Optional[np.ndarray] = None
    last_scene_ts = -1e9
    last_kept_ts = -1e9
    last_eval_ts = -1e9
    next_every_ts = 0.0

    # State for 'best' mode (one active scene buffer at a time)
    best_sample_step = max(1, int(round(fps / 6.0)))
    scene_first_candidate: Optional[tuple[np.ndarray, float, int, float, np.ndarray, np.ndarray]] = None
    scene_best_candidate: Optional[tuple[np.ndarray, float, int, float, np.ndarray, np.ndarray]] = None
    scene_best_sharpness = -1.0

    def flush_best_scene() -> None:
        nonlocal scene_first_candidate, scene_best_candidate, scene_best_sharpness
        chosen = scene_best_candidate if scene_best_candidate is not None else scene_first_candidate
        if chosen is not None:
            record_frame(*chosen)
        scene_first_candidate = None
        scene_best_candidate = None
        scene_best_sharpness = -1.0

    est_total = max(
        video_info.nb_frames_reported,
        int(round(video_info.stream_duration_sec * fps)) if video_info.stream_duration_sec > 0 else 0,
    )
    last_progress_pct = -10
    frame_idx = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            ts_sec = frame_idx / fps
            # Guard against rogue container end frames beyond validated stream duration
            if stream_limit_sec is not None and ts_sec > stream_limit_sec + (1.5 / fps):
                break

            stats.total_frames_scanned += 1
            stats.actual_duration_sec = max(stats.actual_duration_sec, (frame_idx + 1) / fps)

            if est_total > 0:
                pct = int((frame_idx * 100) / est_total)
                if pct >= last_progress_pct + 10:
                    last_progress_pct = (pct // 10) * 10
                    print(f"  Scanning frames... {min(last_progress_pct, 100)}% ({frame_idx}/{est_total})", flush=True)
            elif frame_idx > 0 and frame_idx % 500 == 0:
                print(f"  Scanned {frame_idx} frames ({format_mmss(ts_sec)})...", flush=True)

            if mode == "every":
                hist, tiny_gray, dhash, sharpness, _, _, _ = compute_signatures(frame_bgr)
                if prev_hist is None or (
                    (ts_sec - last_scene_ts) >= min_gap
                    and scene_difference(prev_hist, prev_gray, hist, tiny_gray) >= threshold
                ):
                    stats.scenes_detected += 1
                    last_scene_ts = ts_sec
                if ts_sec + (0.5 / fps) >= next_every_ts:
                    record_frame(frame_bgr, ts_sec, max(1, stats.scenes_detected), sharpness, hist, dhash)
                    while next_every_ts <= ts_sec + (0.5 / fps):
                        next_every_ts += every_seconds
                prev_hist = hist
                prev_gray = tiny_gray
                frame_idx += 1
                continue

            # For smart & best modes: compute compact visual descriptors
            hist, tiny_gray, dhash, sharpness, mean_luma, p95_luma, _ = compute_signatures(frame_bgr)
            is_first_overall = prev_hist is None
            diff = 1.0 if is_first_overall else scene_difference(prev_hist, prev_gray, hist, tiny_gray)
            is_scene_cut = is_first_overall or (diff >= threshold and (ts_sec - last_scene_ts) >= min_gap)

            if mode == "smart":
                if is_scene_cut:
                    stats.scenes_detected += 1
                    last_scene_ts = ts_sec
                    last_kept_ts = ts_sec
                    last_eval_ts = ts_sec
                    last_kept_hist = hist
                    last_kept_gray = tiny_gray
                    # First frame of every detected scene is always preserved.
                    record_frame(frame_bgr, ts_sec, stats.scenes_detected, sharpness, hist, dhash)
                elif (
                    (ts_sec - last_kept_ts) >= min_gap
                    and (ts_sec - last_eval_ts) >= min_gap
                    and last_kept_hist is not None
                    and last_kept_gray is not None
                ):
                    shift_from_kept = scene_difference(last_kept_hist, last_kept_gray, hist, tiny_gray)
                    if shift_from_kept >= (threshold * 0.50):
                        last_eval_ts = ts_sec
                        # Intra-scene visual shift candidate passes quality + near-duplicate checks.
                        rejection = check_quality_rejection(hist, dhash, sharpness, mean_luma, p95_luma, recent_kept)
                        if rejection is None:
                            last_kept_ts = ts_sec
                            last_kept_hist = hist
                            last_kept_gray = tiny_gray
                            record_frame(frame_bgr, ts_sec, stats.scenes_detected, sharpness, hist, dhash)
                        else:
                            apply_rejection_count(rejection)

            elif mode == "best":
                if is_scene_cut:
                    flush_best_scene()
                    stats.scenes_detected += 1
                    last_scene_ts = ts_sec
                    scene_first_candidate = (frame_bgr.copy(), ts_sec, stats.scenes_detected, sharpness, hist, dhash)
                    rejection = check_quality_rejection(hist, dhash, sharpness, mean_luma, p95_luma, recent_kept)
                    if rejection is None:
                        scene_best_candidate = scene_first_candidate
                        scene_best_sharpness = sharpness
                elif frame_idx % best_sample_step == 0:
                    rejection = check_quality_rejection(hist, dhash, sharpness, mean_luma, p95_luma, recent_kept)
                    if rejection is None:
                        if sharpness > scene_best_sharpness:
                            scene_best_candidate = (frame_bgr.copy(), ts_sec, stats.scenes_detected, sharpness, hist, dhash)
                            scene_best_sharpness = sharpness
                    else:
                        apply_rejection_count(rejection)

            prev_hist = hist
            prev_gray = tiny_gray
            frame_idx += 1

        if mode == "best":
            flush_best_scene()
    finally:
        cap.release()

    # Validate frame count against actual scanned video stream duration (not lying container duration).
    if video_info.stream_duration_sec > 0 and stats.actual_duration_sec > 0:
        if abs(video_info.container_duration_sec - stats.actual_duration_sec) > 2.0:
            print(
                f"  Note: container duration ({video_info.container_duration_sec:.2f}s) differed from "
                f"actual stream duration ({stats.actual_duration_sec:.2f}s); validated against stream."
            )

    stats.frames_kept = len(kept_frames)
    return kept_frames, stats


def write_index_csv(frames: list[ExtractedFrame], csv_path: Path) -> None:
    """Write index.csv with exact schema."""
    fieldnames = ["frame_file", "timestamp_sec", "timestamp_mmss", "scene_number", "sharpness", "dialogue"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in frames:
            writer.writerow(
                {
                    "frame_file": item.frame_file,
                    "timestamp_sec": f"{item.timestamp_sec:.3f}",
                    "timestamp_mmss": item.timestamp_mmss,
                    "scene_number": item.scene_number,
                    "sharpness": f"{item.sharpness:.2f}",
                    "dialogue": item.dialogue,
                }
            )


def folder_size_mb(path: Path, exclude_names: set[str] | None = None) -> float:
    """Calculate recursive folder size in megabytes."""
    total_bytes = 0
    for item in path.rglob("*"):
        if item.is_file():
            if exclude_names and item.name in exclude_names:
                continue
            total_bytes += item.stat().st_size
    return total_bytes / (1024 * 1024)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="Frames.py",
        description="Smart video frame extraction with scene detection, quality filtering, contact sheets, and subtitle matching.",
    )
    parser.add_argument("source", help="Local video file path or YouTube URL")
    parser.add_argument(
        "--mode",
        choices=["smart", "every", "best"],
        default="smart",
        help="Extraction mode: smart (default), every (fixed interval), best (sharpest per scene)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_EVERY_SEC,
        help=f"Interval in seconds for --mode every (default: {DEFAULT_EVERY_SEC})",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=DEFAULT_MIN_GAP_SEC,
        help=f"Minimum gap in seconds between scene detections (default: {DEFAULT_MIN_GAP_SEC})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Scene-change sensitivity threshold in [0.05, 0.95] (default: {DEFAULT_THRESHOLD}; lower = more sensitive)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Custom output directory (default: output/<video-name> inside project folder)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing extracted frames/sheets/index without prompting",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.seconds <= 0:
        print("Error: --seconds must be greater than 0.", file=sys.stderr)
        return 1
    if args.min_gap < 0:
        print("Error: --min-gap cannot be negative.", file=sys.stderr)
        return 1
    if not (0.01 <= args.threshold <= 1.0):
        print("Error: --threshold must be between 0.01 and 1.0.", file=sys.stderr)
        return 1

    start_time = time.perf_counter()
    ffmpeg_path = find_binary("ffmpeg.exe", FFMPEG_CANDIDATES)
    ffprobe_path = find_binary("ffprobe.exe", FFPROBE_CANDIDATES)

    try:
        if is_url(args.source):
            video_path, out_dir, display_title = download_youtube(
                args.source, args.out, ffmpeg_path, force=args.force
            )
            title_slug = display_title
        else:
            video_path = Path(args.source)
            if not video_path.is_file():
                print(f"Error: video file not found: {video_path}", file=sys.stderr)
                return 1
            display_title = video_path.stem
            title_slug = slugify_name(video_path.stem)
            out_dir = args.out if args.out is not None else (DEFAULT_OUTPUT_ROOT / title_slug)
            prepare_output_dir(out_dir, force=args.force, keep_existing_video=False)

        video_info = probe_video(video_path, ffprobe_path, title_override=display_title)
        print("\n=== VIDEO INFO ===")
        print(f"Title      : {video_info.title}")
        print(f"Duration   : {format_mmss(video_info.stream_duration_sec)} ({video_info.stream_duration_sec:.2f}s)")
        print(f"Resolution : {video_info.width}x{video_info.height} @ {video_info.fps:.2f} fps")
        print(f"Mode       : {args.mode}")

        cues = load_subtitles(video_path, ffmpeg_path, ffprobe_path)
        if cues:
            print(f"Subtitles  : loaded {len(cues)} dialogue cues")
        else:
            print("Subtitles  : none found (dialogue column will be empty)")

        print("\nExtracting frames...")
        frames, stats = extract_frames(
            video_info=video_info,
            out_dir=out_dir,
            mode=args.mode,
            threshold=args.threshold,
            min_gap=args.min_gap,
            every_seconds=args.seconds,
            cues=cues,
        )

        stats.sheets_created = build_contact_sheets(
            frames=frames,
            sheets_dir=out_dir / "sheets",
            title=video_info.title,
            mode=args.mode,
        )
        write_index_csv(frames, out_dir / "index.csv")

        elapsed = time.perf_counter() - start_time
        extracted_mb = folder_size_mb(out_dir, exclude_names={"video.mp4"})
        total_mb = folder_size_mb(out_dir)

        print("\n=== SUMMARY ===")
        print(f"Video name       : {video_info.title}")
        print(f"Duration         : {format_mmss(stats.actual_duration_sec)} ({stats.actual_duration_sec:.2f}s)")
        print(f"Resolution       : {video_info.width}x{video_info.height}")
        print(f"Mode             : {args.mode}")
        print(f"Scenes detected  : {stats.scenes_detected}")
        print(f"Frames kept      : {stats.frames_kept}")
        print(f"Duplicates rem.  : {stats.duplicates_removed}")
        print(
            f"Blurry/dark rem. : {stats.blurry_removed + stats.dark_removed} "
            f"(blurry={stats.blurry_removed}, dark={stats.dark_removed})"
        )
        print(f"Sheets created   : {stats.sheets_created}")
        print(f"Output folder    : {out_dir}")
        print(f"Time taken       : {elapsed:.2f}s")
        if (out_dir / "video.mp4").exists():
            print(f"Output size      : {extracted_mb:.2f} MB extracted ({total_mb:.2f} MB total incl. video.mp4)")
        else:
            print(f"Output size      : {total_mb:.2f} MB")
        return 0
    except SystemExit as exc:
        if exc.code and isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return 1
        return int(exc.code or 0)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
