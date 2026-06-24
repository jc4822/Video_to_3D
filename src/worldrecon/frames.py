from __future__ import annotations

from pathlib import Path

from .process import run_command


def extract_frames(
    *,
    ffmpeg: str,
    video_path: Path,
    image_dir: Path,
    fps: float,
    max_width: int,
    overwrite: bool,
) -> int:
    image_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(image_dir.glob("frame_*.jpg"))
    if existing and not overwrite:
        print(f"Using {len(existing)} existing frames in {image_dir}")
        return len(existing)

    if overwrite:
        for frame in existing:
            frame.unlink()

    scale_filter = f"fps={fps},scale=w='min({max_width},iw)':h=-2"
    output_pattern = image_dir / "frame_%05d.jpg"
    run_command(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            scale_filter,
            "-q:v",
            "2",
            str(output_pattern),
        ]
    )

    frames = sorted(image_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("FFmpeg completed but no frames were written.")
    return len(frames)
