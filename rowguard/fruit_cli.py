"""Argument handling kept separate so that other commands do not import scipy."""

from datetime import datetime
from pathlib import Path
import cv2 as cv


def add_arguments(parser, default_root=None):
    parser.add_argument(
        "root",
        type=Path,
        **({"nargs": "?", "default": default_root} if default_root is not None else {}),
        help="Parent folder of per-group registered/input.json",
    )
    parser.add_argument("--out", type=Path, help="New output folder (defaults to a dated sibling)")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=("left", "right", "left_4k"),
        default=["left", "right", "left_4k"],
    )
    parser.add_argument("--near-mm", type=int, default=0)
    parser.add_argument("--far-mm", type=int, default=1200)
    parser.add_argument("--reference-mm", type=float, default=800, help="Motion reference in mm")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="Group-specific intrinsics and optional weight calibration JSON",
    )
    parser.add_argument(
        "--preview-root",
        type=Path,
        help="Optional parent of group/final/preview.png for annotation",
    )
    parser.add_argument(
        "--onnx", type=Path, help="Local tomato-only YOLOv8 detection ONNX, without NMS"
    )
    parser.add_argument("--classes", type=int, default=1)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--threshold", type=float, default=0.25, help="Minimum ONNX confidence")


def execute(args, parser):
    try:
        from .fruit_count import count_all, load_json
        from .fruit_onnx import TomatoONNX
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        parser.error('Counting requires scipy. Run python -m pip install ".[count]" in RowGuard.')
    try:
        options = load_json(args.calibration) if args.calibration else {}
        detector = (
            TomatoONNX(args.onnx, args.classes, args.input_size, args.threshold)
            if args.onnx
            else None
        )
        out = args.out or args.root.resolve().parent / (
            "counts_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        count_all(
            args.root,
            out,
            groups=args.groups,
            calibration=options,
            near_mm=args.near_mm,
            far_mm=args.far_mm,
            reference_mm=args.reference_mm,
            detector=detector,
            preview_root=args.preview_root,
        )
        return out
    except (OSError, ValueError, KeyError, cv.error) as exc:
        parser.error(str(exc))
