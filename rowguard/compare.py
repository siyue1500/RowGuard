"""Compare OpenCV frame tracks to panorama detections or an optional tomato YOLO."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of group/registered/input.json")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=("left", "right", "left_4k"),
        default=["left", "right", "left_4k"],
    )
    parser.add_argument("--preview-root", type=Path, help="Alternative parent of group/final/")
    parser.add_argument(
        "--points", type=Path, help="Folder of optional independent group.csv centre annotations"
    )
    parser.add_argument("--near-mm", type=int, default=500)
    parser.add_argument("--far-mm", type=int, default=1200)
    parser.add_argument(
        "--tomato-acl",
        action="store_true",
        help="Compare to YOLO instead of panorama (downloads verified weights on first use)",
    )
    args = parser.parse_args()
    try:
        from .comparison.run import compare

        detector = None
        if args.tomato_acl:
            from .fruit_onnx import TomatoONNX
            from .tomato_model import tomato_model, MODEL_SIDE

            detector = TomatoONNX(tomato_model(), 1, MODEL_SIDE, 0.25)
            detector.config["name"] = "AitorConS/tomatoACLv1"
        compare(args, detector)
    except ModuleNotFoundError as e:
        if e.name != "scipy":
            raise
        parser.error('Install the optional count dependencies: pip install ".[count]"')
    except (ValueError, OSError, KeyError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
