from __future__ import annotations

import argparse
from pathlib import Path

from .camera import export_camera_trajectory
from .cleanup import clean_point_cloud, make_open3d_mesh
from .colmap import convert_model_to_text, run_colmap_reconstruction
from .frames import extract_frames
from .process import ToolMissingError, resolve_executable
from .report import write_report
from .run_id import make_run_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconstruct a lightweight 3D spatial world model from a short indoor video."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input phone video.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("outputs") / "runs",
        help="Base output directory. A timestamped run folder is created inside it by default.",
    )
    parser.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Use --workspace exactly instead of creating a timestamped subfolder.",
    )
    parser.add_argument("--fps", type=float, default=1.5, help="Frame extraction rate.")
    parser.add_argument(
        "--max-width",
        type=int,
        default=1280,
        help="Maximum extracted frame width and COLMAP dense image size.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable or full path.")
    parser.add_argument("--colmap", default="colmap", help="COLMAP executable or full path.")
    parser.add_argument("--cpu", action="store_true", help="Disable COLMAP GPU SIFT.")
    parser.add_argument(
        "--sparse-only",
        action="store_true",
        help="Stop after sparse camera/point reconstruction.",
    )
    parser.add_argument(
        "--colmap-mesh",
        action="store_true",
        help="Also run COLMAP poisson_mesher on the dense fused cloud.",
    )
    parser.add_argument(
        "--open3d-mesh",
        action="store_true",
        help="Build an additional Open3D Poisson mesh from the cleaned point cloud.",
    )
    parser.add_argument(
        "--overwrite-frames",
        action="store_true",
        help="Regenerate extracted frames even when they already exist.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.01,
        help="Open3D voxel downsample size. Use 0 to disable.",
    )
    parser.add_argument(
        "--outlier-neighbors",
        type=int,
        default=24,
        help="Neighbor count for statistical outlier removal.",
    )
    parser.add_argument(
        "--outlier-std-ratio",
        type=float,
        default=2.0,
        help="Standard deviation ratio for statistical outlier removal.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    video_path = args.video.resolve()
    workspace_base = args.workspace.resolve()
    run_id = make_run_id(video_path)
    workspace = workspace_base if args.no_timestamp else workspace_base / run_id
    image_dir = workspace / "images"
    artifacts_dir = workspace / "artifacts"

    if not video_path.exists():
        raise SystemExit(f"Video does not exist: {video_path}")

    try:
        ffmpeg = resolve_executable(args.ffmpeg)
        colmap = resolve_executable(args.colmap)
    except ToolMissingError as exc:
        raise SystemExit(str(exc)) from exc

    workspace.mkdir(parents=True, exist_ok=True)

    frame_count = extract_frames(
        ffmpeg=ffmpeg,
        video_path=video_path,
        image_dir=image_dir,
        fps=args.fps,
        max_width=args.max_width,
        overwrite=args.overwrite_frames,
    )

    outputs = run_colmap_reconstruction(
        colmap=colmap,
        workspace=workspace,
        image_dir=image_dir,
        max_image_size=args.max_width,
        use_gpu=not args.cpu,
        dense=not args.sparse_only,
        make_mesh=args.colmap_mesh,
    )

    model_text_dir = convert_model_to_text(
        colmap=colmap,
        sparse_model=outputs["sparse_model"],
        text_dir=workspace / "sparse_txt",
    )
    registered_cameras = export_camera_trajectory(
        model_text_dir=model_text_dir,
        output_path=artifacts_dir / "camera_trajectory.json",
    )

    cleanup_stats = None
    open3d_mesh_stats = None
    fused_cloud = outputs.get("fused_cloud")
    if fused_cloud:
        cleaned_cloud = artifacts_dir / "scene_clean.ply"
        cleanup_stats = clean_point_cloud(
            input_path=fused_cloud,
            output_path=cleaned_cloud,
            voxel_size=args.voxel_size,
            nb_neighbors=args.outlier_neighbors,
            std_ratio=args.outlier_std_ratio,
        )

        if args.open3d_mesh:
            open3d_mesh_stats = make_open3d_mesh(
                point_cloud_path=cleaned_cloud,
                mesh_path=artifacts_dir / "scene_open3d_poisson.ply",
                depth=8,
                density_quantile=0.04,
            )

    report = {
        "run_id": run_id,
        "input_video": str(video_path),
        "workspace": str(workspace),
        "frame_count": frame_count,
        "registered_cameras": registered_cameras,
        "sparse_model": str(outputs["sparse_model"]),
        "dense_fused_cloud": str(fused_cloud) if fused_cloud else None,
        "colmap_poisson_mesh": str(outputs.get("poisson_mesh")) if outputs.get("poisson_mesh") else None,
        "cleaned_cloud": cleanup_stats,
        "open3d_mesh": open3d_mesh_stats,
        "world_model_artifacts": {
            "geometry": str(cleanup_stats["output"]) if cleanup_stats else str(outputs["sparse_model"]),
            "camera_trajectory": str(artifacts_dir / "camera_trajectory.json"),
            "report": str(artifacts_dir / "report.json"),
        },
    }
    write_report(artifacts_dir / "report.json", report)

    print("\nDone.")
    print(f"Workspace: {workspace}")
    print(f"Report: {artifacts_dir / 'report.json'}")
    if cleanup_stats:
        print(f"Cleaned point cloud: {cleanup_stats['output']}")


if __name__ == "__main__":
    main()
