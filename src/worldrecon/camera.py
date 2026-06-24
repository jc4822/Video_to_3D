from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def export_camera_trajectory(*, model_text_dir: Path, output_path: Path) -> int:
    images_txt = model_text_dir / "images.txt"
    if not images_txt.exists():
        raise FileNotFoundError(f"Missing COLMAP images.txt at {images_txt}")

    cameras = []
    with images_txt.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if not line.startswith("#")]

    idx = 0
    while idx < len(lines):
        parts = lines[idx].split()
        if len(parts) < 10:
            idx += 1
            continue

        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        camera_id = int(parts[8])
        image_name = parts[9]

        rotation = quaternion_to_rotation_matrix(qw, qx, qy, qz)
        translation = np.array([tx, ty, tz], dtype=float)
        center = -rotation.T @ translation

        cameras.append(
            {
                "image_id": image_id,
                "camera_id": camera_id,
                "image_name": image_name,
                "position_world": center.tolist(),
                "rotation_world_to_camera": rotation.tolist(),
                "translation_world_to_camera": translation.tolist(),
            }
        )
        idx += 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"cameras": cameras}, indent=2), encoding="utf-8")
    return len(cameras)


def quaternion_to_rotation_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=float)
    norm = np.linalg.norm(q)
    if norm == 0:
        return np.eye(3)
    qw, qx, qy, qz = q / norm

    return np.array(
        [
            [
                1 - 2 * qy * qy - 2 * qz * qz,
                2 * qx * qy - 2 * qz * qw,
                2 * qx * qz + 2 * qy * qw,
            ],
            [
                2 * qx * qy + 2 * qz * qw,
                1 - 2 * qx * qx - 2 * qz * qz,
                2 * qy * qz - 2 * qx * qw,
            ],
            [
                2 * qx * qz - 2 * qy * qw,
                2 * qy * qz + 2 * qx * qw,
                1 - 2 * qx * qx - 2 * qy * qy,
            ],
        ],
        dtype=float,
    )
