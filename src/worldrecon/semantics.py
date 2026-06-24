from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .camera import quaternion_to_rotation_matrix


DEFAULT_COLORS = {
    "unknown": [220, 220, 220],
    "chair": [230, 80, 80],
    "table": [80, 130, 230],
    "desk": [80, 130, 230],
    "floor": [80, 180, 110],
    "wall": [180, 180, 190],
    "monitor": [180, 90, 220],
    "keyboard": [240, 190, 70],
    "plant": [60, 170, 90],
}


@dataclass(frozen=True)
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass(frozen=True)
class ImagePose:
    image_id: int
    camera_id: int
    image_name: str
    rotation_world_to_camera: np.ndarray
    translation_world_to_camera: np.ndarray


@dataclass(frozen=True)
class BoxLabel:
    image_name: str
    label: str
    box: tuple[float, float, float, float]


def label_point_cloud(
    *,
    workspace: Path,
    labels_path: Path,
    point_cloud_path: Path | None = None,
    output_cloud_path: Path | None = None,
    report_path: Path | None = None,
    unknown_label: str = "unknown",
) -> dict[str, Any]:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for semantic labelling. Run: uv sync") from exc

    model_dir = workspace / "sparse_txt"
    cameras = read_cameras(model_dir / "cameras.txt")
    images = read_images(model_dir / "images.txt")
    label_boxes, colors = read_label_boxes(labels_path, cameras)

    if point_cloud_path is None:
        point_cloud_path = workspace / "artifacts" / "scene_clean.ply"
    if output_cloud_path is None:
        output_cloud_path = workspace / "artifacts" / "scene_semantic.ply"
    if report_path is None:
        report_path = workspace / "artifacts" / "semantic_report.json"
    annotations_path = output_cloud_path.with_name(f"{output_cloud_path.stem}_labels.json")

    point_cloud = o3d.io.read_point_cloud(str(point_cloud_path))
    if point_cloud.is_empty():
        raise RuntimeError(f"Point cloud is empty or unreadable: {point_cloud_path}")

    points = np.asarray(point_cloud.points)
    label_for_point = assign_labels(
        points=points,
        cameras=cameras,
        images=images,
        label_boxes=label_boxes,
        unknown_label=unknown_label,
    )

    rgb = np.array([color_for_label(label, colors) for label in label_for_point], dtype=float)
    point_cloud.colors = o3d.utility.Vector3dVector(rgb / 255.0)

    output_cloud_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_cloud_path), point_cloud)

    label_counts = Counter(label_for_point)
    labelled_count = len(label_for_point) - label_counts.get(unknown_label, 0)
    annotations = make_label_annotations(
        points=points,
        labels=label_for_point,
        colors=colors,
        unknown_label=unknown_label,
    )
    annotations_payload = {
        "source_cloud": str(output_cloud_path),
        "annotations": annotations,
    }
    annotations_path.write_text(json.dumps(annotations_payload, indent=2), encoding="utf-8")

    report = {
        "workspace": str(workspace),
        "input_cloud": str(point_cloud_path),
        "output_cloud": str(output_cloud_path),
        "report": str(report_path),
        "annotations": str(annotations_path),
        "labels_file": str(labels_path),
        "total_points": len(label_for_point),
        "labelled_points": labelled_count,
        "labelled_fraction": labelled_count / max(1, len(label_for_point)),
        "label_counts": dict(sorted(label_counts.items())),
        "used_labelled_frames": sorted({box.image_name for box in label_boxes}),
        "num_label_boxes": len(label_boxes),
        "label_colors": colors,
        "label_annotations": annotations,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def make_label_annotations(
    *,
    points: np.ndarray,
    labels: list[str],
    colors: dict[str, list[int]],
    unknown_label: str,
) -> list[dict[str, Any]]:
    annotations = []
    labels_array = np.array(labels)
    for label in sorted(set(labels)):
        if label == unknown_label:
            continue
        mask = labels_array == label
        count = int(mask.sum())
        if count == 0:
            continue
        center = points[mask].mean(axis=0)
        annotations.append(
            {
                "label": label,
                "count": count,
                "center": center.tolist(),
                "color": color_for_label(label, colors),
            }
        )
    return annotations


def assign_labels(
    *,
    points: np.ndarray,
    cameras: dict[int, Camera],
    images: list[ImagePose],
    label_boxes: list[BoxLabel],
    unknown_label: str,
) -> list[str]:
    boxes_by_image: dict[str, list[BoxLabel]] = defaultdict(list)
    for box in label_boxes:
        boxes_by_image[box.image_name].append(box)

    votes: list[Counter[str]] = [Counter() for _ in range(len(points))]

    for image in images:
        boxes = boxes_by_image.get(image.image_name)
        if not boxes:
            continue

        camera = cameras[image.camera_id]
        pixel_xy, valid = project_points(points, camera, image)
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) == 0:
            continue

        projected = pixel_xy[valid_indices]
        for box in boxes:
            x1, y1, x2, y2 = box.box
            inside = (
                (projected[:, 0] >= x1)
                & (projected[:, 0] <= x2)
                & (projected[:, 1] >= y1)
                & (projected[:, 1] <= y2)
            )
            for point_index in valid_indices[inside]:
                votes[point_index][box.label] += 1

    return [vote.most_common(1)[0][0] if vote else unknown_label for vote in votes]


def project_points(
    points: np.ndarray,
    camera: Camera,
    image: ImagePose,
) -> tuple[np.ndarray, np.ndarray]:
    points_camera = (image.rotation_world_to_camera @ points.T).T + image.translation_world_to_camera
    z = points_camera[:, 2]
    valid = z > 1e-8

    x = np.zeros_like(z)
    y = np.zeros_like(z)
    x[valid] = points_camera[valid, 0] / z[valid]
    y[valid] = points_camera[valid, 1] / z[valid]

    u, v = camera_project(camera, x, y)
    valid &= (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    return np.column_stack([u, v]), valid


def camera_project(camera: Camera, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    params = camera.params
    model = camera.model.upper()

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[:3]
        return f * x + cx, f * y + cy

    if model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
        return fx * x + cx, fy * y + cy

    if model == "SIMPLE_RADIAL":
        f, cx, cy, k = params[:4]
        r2 = x * x + y * y
        distortion = 1.0 + k * r2
        return f * x * distortion + cx, f * y * distortion + cy

    if model == "RADIAL":
        f, cx, cy, k1, k2 = params[:5]
        r2 = x * x + y * y
        distortion = 1.0 + k1 * r2 + k2 * r2 * r2
        return f * x * distortion + cx, f * y * distortion + cy

    if model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params[:8]
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        x_distorted = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y_distorted = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return fx * x_distorted + cx, fy * y_distorted + cy

    raise ValueError(f"Unsupported COLMAP camera model: {camera.model}")


def read_cameras(path: Path) -> dict[int, Camera]:
    if not path.exists():
        raise FileNotFoundError(f"Missing COLMAP cameras.txt: {path}")

    cameras: dict[int, Camera] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        cameras[camera_id] = Camera(
            camera_id=camera_id,
            model=parts[1],
            width=int(parts[2]),
            height=int(parts[3]),
            params=np.array([float(value) for value in parts[4:]], dtype=float),
        )
    return cameras


def read_images(path: Path) -> list[ImagePose]:
    if not path.exists():
        raise FileNotFoundError(f"Missing COLMAP images.txt: {path}")

    images: list[ImagePose] = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    idx = 0
    while idx < len(lines):
        parts = lines[idx].split()
        if len(parts) < 10:
            idx += 1
            continue

        rotation = quaternion_to_rotation_matrix(*map(float, parts[1:5]))
        translation = np.array([float(value) for value in parts[5:8]], dtype=float)
        images.append(
            ImagePose(
                image_id=int(parts[0]),
                camera_id=int(parts[8]),
                image_name=parts[9],
                rotation_world_to_camera=rotation,
                translation_world_to_camera=translation,
            )
        )
        idx += 2
    return images


def read_label_boxes(path: Path, cameras: dict[int, Camera]) -> tuple[list[BoxLabel], dict[str, list[int]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing labels file: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_colors = payload.get("colors", {})
    colors = {**DEFAULT_COLORS, **{key: list(value) for key, value in raw_colors.items()}}

    frames_payload = payload.get("frames", payload.get("labels", payload))
    boxes: list[BoxLabel] = []

    default_width = next(iter(cameras.values())).width if cameras else 1
    default_height = next(iter(cameras.values())).height if cameras else 1

    for image_name, entries in frames_payload.items():
        if image_name == "colors":
            continue
        for entry in entries:
            label = str(entry["label"])
            if "box" in entry:
                box = tuple(float(value) for value in entry["box"])
            elif "box_norm" in entry:
                x1, y1, x2, y2 = (float(value) for value in entry["box_norm"])
                box = (x1 * default_width, y1 * default_height, x2 * default_width, y2 * default_height)
            else:
                raise ValueError(f"Label entry for {image_name} needs 'box' or 'box_norm': {entry}")

            if len(box) != 4:
                raise ValueError(f"Label box must have four values: {entry}")
            x1, y1, x2, y2 = box
            boxes.append(BoxLabel(image_name=image_name, label=label, box=normalize_box(x1, y1, x2, y2)))

    return boxes, colors


def normalize_box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def color_for_label(label: str, colors: dict[str, list[int]]) -> list[int]:
    if label in colors:
        return colors[label]

    # Deterministic fallback color for custom labels.
    seed = sum((idx + 1) * ord(char) for idx, char in enumerate(label))
    return [
        60 + seed % 170,
        60 + (seed // 7) % 170,
        60 + (seed // 17) % 170,
    ]


def write_label_template(*, workspace: Path, output_path: Path, every: int = 5) -> int:
    images_dir = workspace / "images"
    images = sorted(images_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No extracted .jpg frames found in {images_dir}")

    selected = images[::every]
    if images[-1] not in selected:
        selected.append(images[-1])

    payload = {
        "colors": {
            "chair": [230, 80, 80],
            "table": [80, 130, 230],
            "floor": [80, 180, 110],
            "wall": [180, 180, 190],
        },
        "frames": {
            image.name: [
                {
                    "label": "chair",
                    "box": [100, 100, 500, 600],
                    "note": "Replace this example box with real pixel coordinates.",
                }
            ]
            for image in selected
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(selected)
