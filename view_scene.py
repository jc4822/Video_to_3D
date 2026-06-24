import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Open a reconstructed point cloud or mesh.")
    parser.add_argument(
        "geometry",
        nargs="?",
        type=Path,
        default=Path("outputs") / "auto_run" / "artifacts" / "scene_clean.ply",
        help="Point cloud or mesh path.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Semantic label sidecar JSON. Defaults to <cloud_stem>_labels.json when present.",
    )
    parser.add_argument("--no-labels", action="store_true", help="Do not draw semantic text labels.")
    args = parser.parse_args()

    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit("Open3D is required. Run: pip install -r requirements.txt") from exc

    geometry_path = args.geometry.resolve()
    if not geometry_path.exists():
        raise SystemExit(f"Geometry file does not exist: {geometry_path}")

    label_path = None if args.no_labels else resolve_label_path(geometry_path, args.labels)

    mesh = o3d.io.read_triangle_mesh(str(geometry_path))
    if len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()
        geometry = mesh
    else:
        point_cloud = o3d.io.read_point_cloud(str(geometry_path))
        if point_cloud.is_empty():
            raise SystemExit(f"Open3D could not read geometry: {geometry_path}")
        geometry = point_cloud

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25)
    if label_path:
        draw_with_labels(o3d, geometry, frame, geometry_path, label_path)
    else:
        o3d.visualization.draw_geometries([geometry, frame], window_name=str(geometry_path.name))


def resolve_label_path(geometry_path: Path, explicit_path: Path | None) -> Path | None:
    if explicit_path:
        explicit_path = explicit_path.resolve()
        if not explicit_path.exists():
            raise SystemExit(f"Label sidecar does not exist: {explicit_path}")
        return explicit_path

    candidate = geometry_path.with_name(f"{geometry_path.stem}_labels.json")
    return candidate if candidate.exists() else None


def draw_with_labels(o3d, geometry, frame, geometry_path: Path, label_path: Path) -> None:
    try:
        gui = o3d.visualization.gui
    except AttributeError:
        print(f"Open3D label overlay is unavailable. Sidecar: {label_path}")
        o3d.visualization.draw_geometries([geometry, frame], window_name=str(geometry_path.name))
        return

    payload = json.loads(label_path.read_text(encoding="utf-8"))
    annotations = payload.get("annotations", [])
    print("Semantic labels:")
    for item in annotations:
        print(f"- {item['label']}: {item['count']} points")

    app = gui.Application.instance
    app.initialize()
    visualizer = o3d.visualization.O3DVisualizer(str(geometry_path.name), 1280, 800)
    visualizer.show_settings = True
    visualizer.add_geometry("scene", geometry)
    visualizer.add_geometry("axes", frame)
    for item in annotations:
        center = item.get("center")
        label = item.get("label")
        count = item.get("count")
        if center is None or label is None:
            continue
        visualizer.add_3d_label(center, f"{label} ({count})")
    app.add_window(visualizer)
    app.run()


if __name__ == "__main__":
    main()
