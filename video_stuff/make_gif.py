"""
Build an animated GIF from the rendered PNG frames in video_stuff/frames.
Handles either direct PNGs (frame_0.png, frame_1.png, ...) or subfolders
frame_i/frame_i.png, repeating the last available frame whenever an index
is missing.
"""

from pathlib import Path
from typing import List

from PIL import Image
from tqdm import tqdm
import re

FPS = 5
OUTPUT = Path("video_stuff") / "evolution.gif"
FRAMES_DIR = Path("video_stuff") / "frames"
PALETTE_PATH = Path("/Users/jzaragoza/PhD/Codes/MillingAround/video_stuff/palette.png")


def load_frame_paths() -> List[Path]:
    """Return ordered list of frame PNGs, repeating last when indices are missing."""
    pattern = re.compile(r"frame_(\d+)\.png$", re.IGNORECASE)
    indexed_paths = {}

    # Direct PNGs: video_stuff/frames/frame_10.png
    for png_path in FRAMES_DIR.glob("frame_*.png"):
        match = pattern.match(png_path.name)
        if match:
            indexed_paths[int(match.group(1))] = png_path

    # Nested directories: video_stuff/frames/frame_10/frame_10.png
    for frame_dir in FRAMES_DIR.glob("frame_*"):
        if frame_dir.is_dir():
            dir_match = pattern.match(f"{frame_dir.name}.png")
            if not dir_match:
                continue
            candidate = frame_dir / f"{frame_dir.name}.png"
            if candidate.exists():
                indexed_paths[int(dir_match.group(1))] = candidate

    if not indexed_paths:
        return []

    max_idx = max(indexed_paths)
    paths: List[Path] = []
    last_path = indexed_paths[min(indexed_paths)]
    for i in range(0, max_idx + 1):
        if i in indexed_paths:
            last_path = indexed_paths[i]
        paths.append(last_path)
    return paths


def build_gif(paths: List[Path]) -> None:
    """Create the GIF at OUTPUT using the provided frame paths."""
    if not paths:
        raise ValueError("No frames found to build the GIF.")

    palette_img = None
    if PALETTE_PATH.exists():
        palette_img = Image.open(PALETTE_PATH).convert("P", palette=Image.ADAPTIVE, colors=255)
    else:
        print(f"[WARN] Palette file not found at {PALETTE_PATH}, using adaptive palette.")

    images = []
    for p in tqdm(paths, desc="Loading frames"):
        images.append(Image.open(p).convert("RGBA"))

    pal_frames = []
    for img in tqdm(images, desc="Quantizing frames"):
        rgb = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img).convert("RGB")
        if palette_img is not None:
            pal_img = rgb.quantize(palette=palette_img, dither=Image.FLOYDSTEINBERG)
        else:
            pal_img = rgb.convert("P", palette=Image.ADAPTIVE, colors=255, dither=Image.FLOYDSTEINBERG)
        pal_frames.append(pal_img)

    duration_ms = int(1000 / FPS)
    pal_frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )


def main() -> None:
    frame_paths = load_frame_paths()
    print(f"Found {len(frame_paths)} frames")
    build_gif(frame_paths)
    print(f"GIF written to {OUTPUT}")


if __name__ == "__main__":
    main()
