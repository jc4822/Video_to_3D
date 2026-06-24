from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from worldrecon.semantics import DEFAULT_COLORS, label_point_cloud


DEFAULT_CLASS_ALIASES = {
    "person": "person",
    "chair": "chair",
    "couch": "sofa",
    "bed": "bed",
    "dining table": "table",
    "tv": "monitor",
    "laptop": "laptop",
    "keyboard": "keyboard",
    "mouse": "mouse",
    "book": "book",
    "potted plant": "plant",
    "bottle": "bottle",
    "cup": "cup",
    "vase": "vase",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automatically detect 2D YOLO boxes on extracted frames for 3D semantic projection."
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Completed reconstruction workspace.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output labels JSON. Defaults to labels/auto_labels_<run>.json.",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO model name or path.")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size.")
    parser.add_argument("--device", default=None, help="YOLO device, e.g. 0, cpu, cuda:0. Leave empty for auto.")
    parser.add_argument("--every", type=int, default=2, help="Run YOLO on every Nth extracted frame.")
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASS_ALIASES.keys()),
        help="Comma-separated COCO class names to keep, or 'all'.",
    )
    parser.add_argument("--min-area", type=float, default=400.0, help="Drop boxes smaller than this pixel area.")
    parser.add_argument(
        "--project",
        action="store_true",
        help="After writing labels, immediately project them into the 3D point cloud.",
    )
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    images_dir = workspace / "images"
    images = sorted(images_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No extracted .jpg frames found in {images_dir}")

    selected_images = images[:: max(1, args.every)]
    if images[-1] not in selected_images:
        selected_images.append(images[-1])

    output_path = args.out.resolve() if args.out else default_output_path(workspace)
    labels = run_yolo_boxes(
        image_paths=selected_images,
        model_name=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        class_filter=parse_class_filter(args.classes),
        min_area=args.min_area,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    print(f"Wrote YOLO labels: {output_path}")
    print(f"Processed frames: {labels['metadata']['processed_frames']} / {len(images)}")
    print(f"Detections kept: {labels['metadata']['detections_kept']}")
    print(f"Label counts: {labels['metadata']['label_counts']}")

    if args.project:
        report = label_point_cloud(workspace=workspace, labels_path=output_path)
        print("\nProjected labels into 3D.")
        print(f"Semantic cloud: {report['output_cloud']}")
        print(f"Semantic report: {report['report']}")
        print(f"Labelled points: {report['labelled_points']} / {report['total_points']}")


def run_yolo_boxes(
    *,
    image_paths: list[Path],
    model_name: str,
    conf: float,
    imgsz: int,
    device: str | None,
    class_filter: set[str] | None,
    min_area: float,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is required. Run: uv sync") from exc

    model = YOLO(model_name)
    predict_kwargs: dict[str, Any] = {
        "source": [str(path) for path in image_paths],
        "conf": conf,
        "imgsz": imgsz,
        "verbose": False,
    }
    if device:
        predict_kwargs["device"] = device

    frames: dict[str, list[dict[str, Any]]] = {}
    label_counts: Counter[str] = Counter()
    detection_count = 0

    for result in model.predict(**predict_kwargs):
        image_name = Path(result.path).name
        entries: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            confidence = boxes.conf.cpu().numpy()
            for raw_box, raw_class, raw_conf in zip(xyxy, cls, confidence):
                source_name = result.names[int(raw_class)]
                if class_filter is not None and source_name not in class_filter:
                    continue

                x1, y1, x2, y2 = [float(value) for value in raw_box]
                if (x2 - x1) * (y2 - y1) < min_area:
                    continue

                label = DEFAULT_CLASS_ALIASES.get(source_name, source_name)
                entries.append(
                    {
                        "label": label,
                        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "confidence": round(float(raw_conf), 4),
                        "source_class": source_name,
                    }
                )
                label_counts[label] += 1
                detection_count += 1

        frames[image_name] = entries

    return {
        "metadata": {
            "source": "ultralytics-yolo-boxes",
            "model": model_name,
            "confidence_threshold": conf,
            "imgsz": imgsz,
            "processed_frames": len(image_paths),
            "detections_kept": detection_count,
            "label_counts": dict(sorted(label_counts.items())),
            "note": "Boxes are projected into 3D by semantic_label.py / worldrecon.semantics.",
        },
        "colors": DEFAULT_COLORS,
        "frames": frames,
    }


def parse_class_filter(value: str) -> set[str] | None:
    value = value.strip()
    if value.lower() == "all":
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def default_output_path(workspace: Path) -> Path:
    return Path("labels") / f"auto_labels_{workspace.name}.json"


if __name__ == "__main__":
    main()
