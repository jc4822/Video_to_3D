from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from worldrecon.run_id import make_run_id


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or reuse reconstruction on a sample video, then open clean and semantic outputs."
    )
    parser.add_argument("--video", type=Path, help="Input video. Defaults to newest video in examples/.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("outputs") / "runs",
        help="Base output directory. Existing runs are reused when they match the input video.",
    )
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate.")
    parser.add_argument("--max-width", type=int, default=960, help="Maximum image width.")
    parser.add_argument("--ffmpeg", type=Path, help="FFmpeg executable path.")
    parser.add_argument("--colmap", type=Path, help="COLMAP executable or COLMAP.bat path.")
    parser.add_argument("--cpu", action="store_true", help="Disable COLMAP GPU SIFT.")
    parser.add_argument("--no-open", action="store_true", help="Do not open viewers after reconstruction.")
    parser.add_argument(
        "--force-reconstruct",
        action="store_true",
        help="Ignore existing output for this video and run reconstruction again.",
    )
    parser.add_argument(
        "--overwrite-frames",
        action="store_true",
        help="Regenerate extracted frames if the workspace already has frames.",
    )
    parser.add_argument(
        "--skip-semantics",
        action="store_true",
        help="Skip YOLO semantic generation. Existing semantic output can still be opened.",
    )
    parser.add_argument(
        "--force-semantics",
        action="store_true",
        help="Regenerate YOLO semantic output even if it already exists.",
    )
    parser.add_argument("--semantic-model", default="yolo11n.pt", help="YOLO model for semantic labels.")
    parser.add_argument("--semantic-conf", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument("--semantic-imgsz", type=int, default=960, help="YOLO inference image size.")
    parser.add_argument("--semantic-device", default=None, help="YOLO device, e.g. 0, cpu, cuda:0.")
    parser.add_argument("--semantic-every", type=int, default=2, help="Run YOLO on every Nth frame.")
    parser.add_argument(
        "--semantic-classes",
        default=None,
        help="Comma-separated COCO classes to keep, or 'all'. Defaults to auto_label.py defaults.",
    )
    parser.add_argument("--semantic-min-area", type=float, default=400.0, help="Minimum YOLO box area.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    video = args.video.resolve() if args.video else find_latest_video(project_root / "examples")

    if video is None:
        raise SystemExit("No sample video found. Put a .mp4/.mov/.mkv/.avi file in examples/ or pass --video.")

    print(f"Selected video: {video}")
    base_workspace = args.workspace.resolve()
    workspace = None if args.force_reconstruct else find_existing_run(base_workspace, video)

    if workspace:
        print(f"Reusing existing reconstruction: {workspace}")
    else:
        ffmpeg = resolve_tool(args.ffmpeg, "ffmpeg", project_root)
        colmap = resolve_tool(args.colmap, "colmap", project_root)
        if ffmpeg is None:
            raise SystemExit("Could not find FFmpeg. Install it or pass --ffmpeg.")
        if colmap is None:
            raise SystemExit("Could not find COLMAP. Install it or pass --colmap.")

        workspace = base_workspace / make_run_id(video)
        reconstruct_cmd = [
            sys.executable,
            str(project_root / "reconstruct.py"),
            "--video",
            str(video),
            "--workspace",
            str(workspace),
            "--fps",
            str(args.fps),
            "--max-width",
            str(args.max_width),
            "--ffmpeg",
            str(ffmpeg),
            "--colmap",
            str(colmap),
            "--no-timestamp",
        ]
        if args.cpu:
            reconstruct_cmd.append("--cpu")
        if args.overwrite_frames:
            reconstruct_cmd.append("--overwrite-frames")

        print("Running reconstruction:")
        print(" ".join(reconstruct_cmd))
        subprocess.run(reconstruct_cmd, check=True, cwd=project_root)

    output_cloud = workspace / "artifacts" / "scene_clean.ply"
    if not output_cloud.exists():
        raise SystemExit(f"Expected output was not created: {output_cloud}")

    semantic_cloud = workspace / "artifacts" / "scene_semantic.ply"
    semantic_labels = workspace / "artifacts" / "scene_semantic_labels.json"
    has_semantic_output = semantic_cloud.exists() and semantic_labels.exists()
    should_generate_semantics = not args.skip_semantics and (args.force_semantics or not has_semantic_output)

    if should_generate_semantics:
        semantic_cmd = [
            sys.executable,
            str(project_root / "auto_label.py"),
            "--workspace",
            str(workspace),
            "--model",
            args.semantic_model,
            "--conf",
            str(args.semantic_conf),
            "--imgsz",
            str(args.semantic_imgsz),
            "--every",
            str(args.semantic_every),
            "--min-area",
            str(args.semantic_min_area),
            "--project",
        ]
        if args.semantic_device:
            semantic_cmd.extend(["--device", args.semantic_device])
        if args.semantic_classes:
            semantic_cmd.extend(["--classes", args.semantic_classes])

        print("\nRunning semantic YOLO projection:")
        print(" ".join(semantic_cmd))
        subprocess.run(semantic_cmd, check=True, cwd=project_root)
    elif has_semantic_output:
        print(f"\nReusing existing semantic output: {semantic_cloud}")
    else:
        print("\nSemantic output not available because --skip-semantics was used.")

    has_semantic_output = semantic_cloud.exists() and semantic_labels.exists()

    print(f"\nClean point cloud: {output_cloud}")
    if has_semantic_output:
        print(f"Semantic point cloud: {semantic_cloud}")

    if not args.no_open:
        open_viewer(project_root, output_cloud, "clean")
        if has_semantic_output:
            open_viewer(project_root, semantic_cloud, "semantic")


def find_latest_video(examples_dir: Path) -> Path | None:
    if not examples_dir.exists():
        return None

    videos = [
        path
        for path in examples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not videos:
        return None
    return max(videos, key=lambda path: path.stat().st_mtime).resolve()


def find_existing_run(base_workspace: Path, video: Path) -> Path | None:
    if not base_workspace.exists():
        return None

    video_key = normalized_path(video)
    candidates: list[Path] = []
    for report_path in base_workspace.glob("*/artifacts/report.json"):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        input_video = report.get("input_video")
        if not input_video or normalized_path(Path(input_video)) != video_key:
            continue

        run_workspace = report_path.parent.parent
        if (run_workspace / "artifacts" / "scene_clean.ply").exists():
            candidates.append(run_workspace)

    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime).resolve()


def normalized_path(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def open_viewer(project_root: Path, cloud_path: Path, label: str) -> None:
    viewer_cmd = [sys.executable, str(project_root / "view_scene.py"), str(cloud_path)]
    print(f"Opening {label} viewer:")
    print(" ".join(viewer_cmd))
    subprocess.Popen(viewer_cmd, cwd=project_root)


def resolve_tool(explicit: Path | None, name: str, project_root: Path) -> Path | str | None:
    if explicit:
        explicit = explicit.resolve()
        return explicit if explicit.exists() else None

    on_path = shutil.which(name)
    if on_path:
        return on_path

    if name == "colmap":
        local_colmap = project_root / "tools" / "colmap-x64-windows-cuda" / "COLMAP.bat"
        if local_colmap.exists():
            return local_colmap
        for candidate in (project_root / "tools").glob("**/COLMAP.bat"):
            return candidate.resolve()

    if name == "ffmpeg":
        for candidate in local_ffmpeg_candidates():
            if candidate.exists():
                return candidate.resolve()

    return None


def local_ffmpeg_candidates() -> list[Path]:
    candidates: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return candidates

    base = Path(local_app_data)
    candidates.extend((base / "Overwolf" / "Extensions").glob("**/ffmpeg.exe"))
    candidates.extend((base / "DouyuLive").glob("**/ffmpeg.exe"))
    return candidates


if __name__ == "__main__":
    main()
