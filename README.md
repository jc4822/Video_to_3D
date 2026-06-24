# Humanoid Video to 3D Spatial World Model

This is a laptop-friendly pipeline for the Humanoid intern challenge: take a short phone video of a small indoor scene and reconstruct a coherent 3D representation.

The system is deliberately geometry-first. It builds a lightweight spatial world model made of:

- reconstructed scene geometry as a point cloud or mesh,
- estimated camera trajectory,
- a JSON quality report with frame count, registered cameras, and cleanup stats.

I use "world model" in the spatial robotics sense: a persistent 3D representation that a robot could use for navigation, inspection, or downstream semantic reasoning. This project does not claim generative future prediction.

## Why This Approach

The pipeline is designed for a normal laptop with an RTX 4060:

- FFmpeg extracts a small set of useful frames from video.
- COLMAP estimates camera poses and reconstructs sparse/dense geometry.
- Open3D cleans the dense point cloud and can optionally build a mesh.
- The output is reproducible and inspectable instead of depending on heavy model training.

This keeps the submission focused on the challenge requirement: geometric reconstruction from video.

## Requirements

Install system tools:

- Python 3.10+
- FFmpeg
- COLMAP with CUDA support if available

Install Python dependencies with `uv`:

```bash
uv sync
```

Or, with `pip`:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Capture Tips

Use a small, textured indoor area such as a desk, shelf, chair, or room corner.

- Record 20-60 seconds.
- Move slowly.
- Keep strong overlap between views.
- Avoid motion blur, dark lighting, blank white walls, glass, and shiny surfaces.
- Walk in a small arc or loop rather than only panning from one point.

## Run

Place a short video in `examples/`, for example:

```text
examples/room.mp4
```

Run the default 4060-friendly reconstruction. This creates a timestamped folder under `outputs/runs/`, for example `outputs/runs/20260623_143012_room/`:

```bash
uv run python reconstruct.py --video examples/room.mp4
```

For a smaller/faster test:

```bash
uv run python reconstruct.py --video examples/room.mp4 --fps 1 --max-width 960
```

For CPU-only COLMAP:

```bash
uv run python reconstruct.py --video examples/room.mp4 --cpu
```

To also generate meshes:

```bash
uv run python reconstruct.py --video examples/room.mp4 --colmap-mesh --open3d-mesh
```

### Open Included Example Outputs

This repository may include copied reconstruction outputs under `examples/outputs/`. You do not need to rerun reconstruction to inspect those `.ply` files.

Open the clean reconstructed point cloud:

```bash
uv run python view_scene.py examples/outputs/20260623_190044_VID_20260623_185453/artifacts/scene_clean.ply
```

Open the semantic point cloud:

```bash
uv run python view_scene.py examples/outputs/20260623_190044_VID_20260623_185453/artifacts/scene_semantic.ply
```

If `scene_semantic_labels.json` is in the same `artifacts/` folder, the viewer also shows the semantic label names in 3D.

## Outputs

The main outputs are written under a timestamped workspace:

```text
outputs/runs/20260623_143012_room/
  images/                         extracted video frames
  sparse/                         COLMAP sparse model
  sparse_txt/                     COLMAP text export
  dense/fused.ply                 dense fused point cloud
  dense/meshed-poisson.ply        optional COLMAP mesh
  artifacts/
    scene_clean.ply               cleaned point cloud
    scene_open3d_poisson.ply      optional Open3D mesh
    camera_trajectory.json        camera poses in world coordinates
    report.json                   reconstruction summary
```

View the final geometry:

```bash
uv run python view_scene.py outputs/runs/20260623_143012_room/artifacts/scene_clean.ply
```

## One-Command Local Run

After installing the dependencies, `run_auto.py` can find the newest video in `examples/`, run the reconstruction, generate YOLO semantic labels, and open both the clean and semantic point clouds:

```bash
uv run python run_auto.py
```

You can also pass explicit paths:

```bash
uv run python run_auto.py --video examples/room.mp4 --workspace outputs/runs --fps 2 --max-width 960
```

If a completed reconstruction for the same video is already present under `outputs/runs/`, the script reuses it instead of running COLMAP again. It also reuses `artifacts/scene_semantic.ply` when that semantic output already exists.

If `examples/` contains multiple videos, pass `--video` to choose the exact cached video; otherwise the newest video file is selected.

Use `--no-open` if you only want to generate the files without launching the viewer.

Useful rerun controls:

```bash
uv run python run_auto.py --force-reconstruct
uv run python run_auto.py --force-semantics
uv run python run_auto.py --skip-semantics
```

## Optional Semantic Extension

The challenge welcomes 3D semantic labels when they are aligned with geometry. This project uses an automated YOLO-box workflow: detect objects in extracted frames, project those boxes into the reconstructed 3D point cloud, and assign labels by multi-view voting.

The easiest path is the one-command runner:

```bash
uv run python run_auto.py --video examples/room.mp4
```

After reconstruction, `run_auto.py` automatically creates or reuses the semantic cloud and opens both:

```text
artifacts/scene_clean.ply
artifacts/scene_semantic.ply
```

To run only the semantic step on an existing reconstruction workspace:

```bash
uv run python auto_label.py --workspace outputs/runs/20260623_143012_room --project
```

This writes:

```text
labels/auto_labels_20260623_143012_room.json
artifacts/scene_semantic.ply
artifacts/scene_semantic_labels.json
artifacts/semantic_report.json
```

View the semantic cloud directly:

```bash
uv run python view_scene.py outputs/runs/20260623_143012_room/artifacts/scene_semantic.ply
```

When `scene_semantic_labels.json` is present, the viewer overlays semantic label names at their 3D cluster centers.

The default detector is `yolo11n.pt`. Useful controls:

```bash
uv run python auto_label.py --workspace outputs/runs/20260623_143012_room --device cpu --every 4 --project
uv run python auto_label.py --workspace outputs/runs/20260623_143012_room --classes chair,laptop,cup,bottle --project
```

## Design Choices and Tradeoffs

COLMAP is used because the core challenge is geometric reconstruction, and classical SfM/MVS is a strong baseline on limited hardware. Sequential matching is chosen because the input is video, so nearby frames are likely to overlap. The frame rate and image size are intentionally capped to keep runtime and memory reasonable on a laptop GPU.

Open3D cleanup removes obvious outliers and downsamples the cloud for easier viewing. Mesh generation is optional because point clouds are often more reliable than surfaces for quick indoor monocular video captures.

The project exports camera trajectory and reconstruction metadata so the output is more than a visual artifact: it is a small spatial world model that can support later planning, occupancy mapping, or semantic projection. The semantic extension is intentionally projection-based: labels are only attached to 3D points when those points reproject into labelled image regions.



## Known Failure Cases

- Very little camera translation: COLMAP may register few images.
- Flat white walls: too few visual features.
- Reflective or transparent objects: unstable geometry.
- Fast motion or rolling shutter blur: weak feature matches.
- Large rooms at high resolution: slow dense stereo and noisy surfaces.

When this happens, reduce the scene size, improve lighting, lower `--fps`, or record a slower video with more parallax.
