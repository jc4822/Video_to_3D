from __future__ import annotations

import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from worldrecon.semantics import label_point_cloud, write_label_template


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project 2D semantic boxes into a reconstructed 3D point cloud."
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Completed reconstruction workspace.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="JSON labels file. Required unless --write-template is used.",
    )
    parser.add_argument(
        "--cloud",
        type=Path,
        default=None,
        help="Input point cloud. Defaults to artifacts/scene_clean.ply.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output labelled point cloud. Defaults to artifacts/scene_semantic.ply.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output semantic report. Defaults to artifacts/semantic_report.json.",
    )
    parser.add_argument(
        "--write-template",
        type=Path,
        default=None,
        help="Write a starter labels JSON file and exit.",
    )
    parser.add_argument(
        "--template-every",
        type=int,
        default=5,
        help="When writing a template, include every Nth frame.",
    )
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    if args.write_template:
        count = write_label_template(
            workspace=workspace,
            output_path=args.write_template.resolve(),
            every=max(1, args.template_every),
        )
        print(f"Wrote template for {count} frames: {args.write_template.resolve()}")
        return

    if args.labels is None:
        raise SystemExit("Pass --labels or use --write-template to create a starter file.")

    report = label_point_cloud(
        workspace=workspace,
        labels_path=args.labels.resolve(),
        point_cloud_path=args.cloud.resolve() if args.cloud else None,
        output_cloud_path=args.out.resolve() if args.out else None,
        report_path=args.report.resolve() if args.report else None,
    )

    print("Semantic labelling complete.")
    print(f"Output cloud: {report['output_cloud']}")
    print(f"Report: {report['report']}")
    print(f"Labelled points: {report['labelled_points']} / {report['total_points']}")


if __name__ == "__main__":
    main()
