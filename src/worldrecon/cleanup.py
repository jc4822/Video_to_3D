from __future__ import annotations

from pathlib import Path


def clean_point_cloud(
    *,
    input_path: Path,
    output_path: Path,
    voxel_size: float,
    nb_neighbors: int,
    std_ratio: float,
) -> dict[str, int | float | str]:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for cleanup. Run: pip install -r requirements.txt") from exc

    point_cloud = o3d.io.read_point_cloud(str(input_path))
    if point_cloud.is_empty():
        raise RuntimeError(f"Point cloud is empty or unreadable: {input_path}")

    original_points = len(point_cloud.points)
    if voxel_size > 0:
        point_cloud = point_cloud.voxel_down_sample(voxel_size=voxel_size)

    if len(point_cloud.points) >= nb_neighbors:
        point_cloud, _ = point_cloud.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), point_cloud)

    aabb = point_cloud.get_axis_aligned_bounding_box()
    return {
        "input": str(input_path),
        "output": str(output_path),
        "points_before": original_points,
        "points_after": len(point_cloud.points),
        "voxel_size": voxel_size,
        "bbox_min": aabb.min_bound.tolist(),
        "bbox_max": aabb.max_bound.tolist(),
    }


def make_open3d_mesh(
    *,
    point_cloud_path: Path,
    mesh_path: Path,
    depth: int,
    density_quantile: float,
) -> dict[str, int | float | str]:
    try:
        import numpy as np
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D and NumPy are required for meshing.") from exc

    point_cloud = o3d.io.read_point_cloud(str(point_cloud_path))
    if point_cloud.is_empty():
        raise RuntimeError(f"Point cloud is empty or unreadable: {point_cloud_path}")

    point_cloud.estimate_normals()
    point_cloud.orient_normals_consistent_tangent_plane(50)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        point_cloud,
        depth=depth,
    )
    densities_np = np.asarray(densities)
    keep_threshold = np.quantile(densities_np, density_quantile)
    mesh.remove_vertices_by_mask(densities_np < keep_threshold)
    mesh.compute_vertex_normals()

    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)

    return {
        "input": str(point_cloud_path),
        "output": str(mesh_path),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "poisson_depth": depth,
        "density_quantile_removed": density_quantile,
    }
