"""CLI for independent group counts and optional, end-to-end strip processing."""

from datetime import datetime
from pathlib import Path
import cv2 as cv


def add_arguments(parser, default_root=None):
    parser.add_argument(
        "root",
        type=Path,
        **({"nargs": "?", "default": default_root} if default_root is not None else {}),
        help="Parent of per-group registered/input.json or, with --from-strips, strip.json",
    )
    parser.add_argument("--out", type=Path, help="Empty output folder (default: dated sibling)")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=("left", "right", "left_4k"),
        default=["left", "right", "left_4k"],
    )
    parser.add_argument(
        "--recover-tracks",
        action="store_true",
        help="Validate motion depth and recover interrupted detector tracks",
    )
    parser.add_argument("--near-mm", type=int, default=0)
    parser.add_argument("--far-mm", type=int, default=1200)
    parser.add_argument(
        "--reference-mm",
        type=float,
        help="Override registered motion reference (manifest or 800 mm)",
    )
    parser.add_argument(
        "--from-strips", action="store_true", help="Stitch each group/strip.json before counting"
    )
    parser.add_argument("--calibration", type=Path, help="Group intrinsics and weight data (JSON)")
    parser.add_argument("--preview-root", type=Path, help="Parent of group/final/preview.png")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--yolo", type=Path, help="Trusted local single-class tomato .pt")
    model.add_argument(
        "--replay", type=Path, help="Reuse detections.json from a previous YOLO count root"
    )
    parser.add_argument("--device", help="YOLO inference device, e.g. cpu or 0")
    parser.add_argument("--nms-iou", type=float, help="YOLO NMS IoU (0.50)")
    parser.add_argument("--max-det", type=int, help="YOLO maximum detections per frame (200)")
    parser.add_argument(
        "--suppress-nested", action="store_true", help="Suppress weak nested boxes before tracking"
    )
    parser.add_argument("--nested-rule", type=Path, help="Override nested-box thresholds with JSON")
    parser.add_argument(
        "--frame-review",
        action="store_true",
        help="Save full-frame YOLO review with local JPEG previews",
    )
    model.add_argument("--onnx", type=Path, help="Local tomato-only YOLO detection ONNX, no NMS")
    model.add_argument(
        "--tomato-acl",
        action="store_true",
        help="Use pretrained tomatoACLv1, download verified ONNX once (10.8 MB)",
    )
    parser.add_argument("--classes", type=int, help="Number of tomato classes in custom ONNX (1)")
    parser.add_argument("--input-size", type=int, help="Input size for ONNX (640) or YOLO (1920)")
    parser.add_argument("--threshold", type=float, help="Model confidence threshold (0.25)")


def _detector(args):
    if args.yolo is None and any(v is not None for v in (args.device, args.nms_iou, args.max_det)):
        raise ValueError("--device, --nms-iou and --max-det require --yolo")
    if args.yolo is not None or args.replay is not None:
        from .fruit_boxes import BoxSource, NestedRule
        from .fruit_yolo import TomatoYOLO
        import json

        if args.classes is not None:
            raise ValueError("--classes requires --onnx")
        rule = NestedRule()
        if args.nested_rule:
            options = json.loads(args.nested_rule.read_text("utf-8-sig"))
            if not isinstance(options, dict) or set(options) - set(vars(rule)):
                raise ValueError("Unknown nested rule keys or invalid object")
            rule = NestedRule(**options)
        model = None
        if args.replay is not None:
            if args.threshold is not None or args.input_size is not None:
                raise ValueError("Replay uses the original inference settings")
        else:
            params = dict(
                side=args.input_size,
                threshold=args.threshold,
                device=args.device,
                nms=args.nms_iou,
                max_det=args.max_det,
            )
            model = TomatoYOLO(args.yolo, **{k: v for k, v in params.items() if v is not None})
        return BoxSource(
            model,
            replay=args.replay,
            suppress=args.suppress_nested,
            rule=rule,
            review=args.frame_review,
        )
    if args.suppress_nested or args.frame_review or args.nested_rule is not None:
        raise ValueError("Nested filtering and frame review require --yolo or --replay")
    if args.onnx is None and (args.classes is not None or args.input_size is not None):
        raise ValueError("--classes and --input-size require --onnx")
    if not args.tomato_acl and args.onnx is None:
        if args.threshold is not None:
            raise ValueError("--threshold requires --tomato-acl, --onnx or --yolo")
        print("Detector: OpenCV (colour and shape)")
        return None
    from .fruit_onnx import TomatoONNX
    from .tomato_model import tomato_model, MODEL_SIDE

    threshold = 0.25 if args.threshold is None else args.threshold
    if not 0 < threshold < 1:
        raise ValueError("Expected 0 < --threshold < 1")
    if args.tomato_acl:
        detector = TomatoONNX(tomato_model(), 1, MODEL_SIDE, threshold)
        detector.config["name"] = "AitorConS/tomatoACLv1"
    else:
        classes = 1 if args.classes is None else args.classes
        side = 640 if args.input_size is None else args.input_size
        detector = TomatoONNX(args.onnx, classes, side, threshold)
    print(f"Detector: ONNX {detector.config['name']} ({detector.side} px, threshold {threshold})")
    return detector


def _stitch(args, out):
    from .scanline import scanline

    if args.preview_root is not None or args.reference_mm is not None:
        raise ValueError(
            "--from-strips uses its own previews and reference_mm from each strip.json"
        )
    rows = out / "rows"
    for group in args.groups:
        file = args.root / group / "strip.json"
        if not file.is_file():
            raise FileNotFoundError(f"Missing strip: {file}")
    for group in args.groups:
        scanline(args.root / group / "strip.json", rows / group, args.near_mm, args.far_mm)
    return rows


def execute(args, parser):
    try:
        from .fruit_count import count_all, load_json

        options = load_json(args.calibration) if args.calibration else {}
        out = args.out or args.root.resolve().parent / (
            "counts_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"Output directory already in use: {out}")
        if len(set(args.groups)) != len(args.groups):
            raise ValueError("Each group must be selected only once")
        if not 0 <= args.near_mm < args.far_mm <= 65535:
            raise ValueError("Expected 0 <= near < far <= 65535")
        if args.recover_tracks and args.yolo is None and args.replay is None:
            raise ValueError("--recover-tracks requires --yolo or --replay")
        detector = _detector(args)
        root = args.root
        if args.from_strips:
            root = _stitch(args, out)
            out = out / "counts"
        count_all(
            root,
            out,
            groups=args.groups,
            calibration=options,
            near_mm=args.near_mm,
            far_mm=args.far_mm,
            reference_mm=args.reference_mm,
            detector=detector,
            preview_root=args.preview_root,
            recover_tracks=args.recover_tracks,
        )
        return out
    except ModuleNotFoundError as exc:
        if exc.name not in ("scipy", "numba"):
            raise
        extra = "count,scanline" if args.from_strips else "count"
        parser.error(f'Install missing dependencies with python -m pip install ".[{extra}]"')
    except (OSError, ValueError, KeyError, cv.error) as exc:
        parser.error(str(exc))
