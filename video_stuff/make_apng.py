"""
Build an animated PNG (APNG) from the rendered frames in video_stuff/frames.
Handles either direct PNGs (frame_0.png, frame_1.png, ...) or subfolders
frame_i/frame_i.png, repeating the last available frame whenever an index
is missing. Keeps full color (no palette quantization) and overlays
``Iteration = i`` per frame.
"""

from pathlib import Path
from typing import Dict, List
import re

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

FPS = 5
OUTPUT = Path("video_stuff") / "evolution.png"  # APNG
FRAMES_DIR = Path("video_stuff") / "frames"
FRAMES_METRICS_DIR = Path("video_stuff") / "frames_metrics"
MAX_FRAME_INDEX = 200  # inclusive


def _collect_available_frames() -> Dict[int, Path]:
    """Return a mapping frame_index -> PNG path (direct or nested)."""
    pattern = re.compile(r"frame_(\d+)\.png$", re.IGNORECASE)
    indexed_paths: Dict[int, Path] = {}

    for png_path in FRAMES_DIR.glob("frame_*.png"):
        match = pattern.match(png_path.name)
        if match:
            indexed_paths[int(match.group(1))] = png_path

    for frame_dir in FRAMES_DIR.glob("frame_*"):
        if not frame_dir.is_dir():
            continue
        candidate = frame_dir / f"{frame_dir.name}.png"
        match = pattern.match(candidate.name)
        if match and candidate.exists():
            indexed_paths[int(match.group(1))] = candidate

    return indexed_paths


def load_frame_paths() -> List[Path]:
    """Return ordered list of frame PNGs for 0..MAX_FRAME_INDEX (reuse last when missing)."""
    indexed_paths = _collect_available_frames()
    if not indexed_paths:
        return []

    min_idx = min(indexed_paths)
    max_idx = max(indexed_paths)
    missing = []
    paths: List[Path] = []
    last_path = indexed_paths[min_idx]

    for i in range(0, MAX_FRAME_INDEX + 1):
        if i in indexed_paths:
            last_path = indexed_paths[i]
        else:
            missing.append(i)
        paths.append(last_path)

    if missing:
        print(f"[WARN] Missing {len(missing)} frames (first few: {missing[:5]}), reusing last available.")
    print(f"[INFO] Found frames for indices {min_idx}..{max_idx}, exporting 0..{MAX_FRAME_INDEX} -> total {len(paths)} frames.")
    return paths


def load_metrics_paths() -> List[Path]:
    """Return ordered list of metric frame PNGs for 0..MAX_FRAME_INDEX (reuse last when missing)."""
    indexed_paths: Dict[int, Path] = {}
    for png_path in FRAMES_METRICS_DIR.glob("metrics_*.png"):
        stem = png_path.stem
        try:
            idx = int(stem.split("_")[-1])
        except ValueError:
            continue
        indexed_paths[idx] = png_path

    if not indexed_paths:
        print("[WARN] No metric frames found; returning empty list.")
        return []

    min_idx = min(indexed_paths)
    max_idx = max(indexed_paths)
    missing = []
    paths: List[Path] = []
    last_path = indexed_paths[min_idx]

    for i in range(0, MAX_FRAME_INDEX + 1):
        if i in indexed_paths:
            last_path = indexed_paths[i]
        else:
            missing.append(i)
        paths.append(last_path)

    if missing:
        print(f"[WARN] Missing {len(missing)} metric frames (first few: {missing[:5]}), reusing last available.")
    print(f"[INFO] Found metric frames for indices {min_idx}..{max_idx}, exporting 0..{MAX_FRAME_INDEX} -> total {len(paths)} frames.")
    return paths


def _load_font(img_height: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    target_height = max(1, img_height // 5)
    for name in ("DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, target_height)
        except OSError:
            continue
    return ImageFont.load_default()


def _stack_horizontal(left: Image.Image, right: Image.Image, gap: int = 6) -> Image.Image:
    """Return new image stacking left and right with optional gap, aligning heights."""
    if left.height != right.height:
        new_width = int(right.width * (left.height / right.height))
        right = right.resize((new_width, left.height), resample=Image.BILINEAR)
    width = left.width + gap + right.width
    height = left.height
    out = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def build_apng(paths: List[Path], metrics_paths: List[Path]) -> None:
    """Create the APNG at OUTPUT using the provided frame paths."""
    if not paths:
        raise ValueError("No frames found to build the APNG.")
    if not metrics_paths:
        raise ValueError("No metric frames found to build the APNG.")

    frames = []
    for idx in tqdm(range(len(paths)), desc="Processing frames"):
        img = Image.open(paths[idx]).convert("RGBA")
        metric_img = Image.open(metrics_paths[idx]).convert("RGBA")

        font = _load_font(img.height)
        draw = ImageDraw.Draw(img, "RGBA")
        text = f"Iteration = {idx}"
        draw.text((10, 10), text, font=font, fill=(0, 0, 0, 255))

        combined = _stack_horizontal(img, metric_img)
        frames.append(combined)

    duration_ms = int(1000 / FPS)
    durations = [duration_ms] * len(frames)
    if durations:
        durations[-1] = 5000  # hold the final frame for 5 seconds

    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        format="PNG",
    )


def main() -> None:
    frame_paths = load_frame_paths()
    metrics_paths = load_metrics_paths()
    print(f"Found {len(frame_paths)} frames and {len(metrics_paths)} metric frames")
    build_apng(frame_paths, metrics_paths)
    print(f"APNG written to {OUTPUT}")


if __name__ == "__main__":
    main()
