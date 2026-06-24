from __future__ import annotations

from pathlib import Path

from .process import run_command


def run_colmap_reconstruction(
    *,
    colmap: str,
    workspace: Path,
    image_dir: Path,
    max_image_size: int,
    use_gpu: bool,
    dense: bool,
    make_mesh: bool,
) -> dict[str, Path | None]:
    database = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    dense_dir = workspace / "dense"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    gpu_flag = "1" if use_gpu else "0"

    run_command(
        [
            colmap,
            "feature_extractor",
            "--database_path",
            str(database),
            "--image_path",
            str(image_dir),
            "--ImageReader.single_camera",
            "1",
            "--FeatureExtraction.use_gpu",
            gpu_flag,
            "--FeatureExtraction.max_image_size",
            str(max_image_size),
        ]
    )

    run_command(
        [
            colmap,
            "sequential_matcher",
            "--database_path",
            str(database),
            "--FeatureMatching.use_gpu",
            gpu_flag,
        ]
    )

    run_command(
        [
            colmap,
            "mapper",
            "--database_path",
            str(database),
            "--image_path",
            str(image_dir),
            "--output_path",
            str(sparse_dir),
        ]
    )

    sparse_model = find_sparse_model(sparse_dir)
    if sparse_model is None:
        raise RuntimeError("COLMAP did not produce a sparse model.")

    fused_cloud: Path | None = None
    poisson_mesh: Path | None = None

    if dense:
        dense_dir.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                colmap,
                "image_undistorter",
                "--image_path",
                str(image_dir),
                "--input_path",
                str(sparse_model),
                "--output_path",
                str(dense_dir),
                "--output_type",
                "COLMAP",
                "--max_image_size",
                str(max_image_size),
            ]
        )

        run_command(
            [
                colmap,
                "patch_match_stereo",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--PatchMatchStereo.geom_consistency",
                "true",
            ]
        )

        fused_cloud = dense_dir / "fused.ply"
        run_command(
            [
                colmap,
                "stereo_fusion",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--input_type",
                "geometric",
                "--output_path",
                str(fused_cloud),
            ]
        )

        if make_mesh:
            poisson_mesh = dense_dir / "meshed-poisson.ply"
            run_command(
                [
                    colmap,
                    "poisson_mesher",
                    "--input_path",
                    str(fused_cloud),
                    "--output_path",
                    str(poisson_mesh),
                ]
            )

    return {
        "database": database,
        "sparse_model": sparse_model,
        "dense_dir": dense_dir if dense else None,
        "fused_cloud": fused_cloud,
        "poisson_mesh": poisson_mesh,
    }


def find_sparse_model(sparse_dir: Path) -> Path | None:
    candidates = sorted(path for path in sparse_dir.iterdir() if path.is_dir())
    if not candidates:
        return None

    def image_file_size(path: Path) -> int:
        image_bin = path / "images.bin"
        return image_bin.stat().st_size if image_bin.exists() else 0

    return max(candidates, key=image_file_size)


def convert_model_to_text(*, colmap: str, sparse_model: Path, text_dir: Path) -> Path:
    text_dir.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            colmap,
            "model_converter",
            "--input_path",
            str(sparse_model),
            "--output_path",
            str(text_dir),
            "--output_type",
            "TXT",
        ]
    )
    return text_dir
