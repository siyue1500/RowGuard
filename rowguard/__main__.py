"""Console entry point."""

import argparse
from pathlib import Path
from .demo import fixture
from .pipeline import run
from .stitch import stitch


def main():
    parser = argparse.ArgumentParser(
        prog="rowguard", description="Audit or repair registered RGB-D row panoramas."
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, description in [
        ("demo", "Create and repair a synthetic example"),
        ("stitch", "Join rectified frames using known horizontal offsets"),
        ("run", "Audit and repair a panorama"),
    ]:
        p = sub.add_parser(name, help=description)
        if name != "demo":
            p.add_argument("manifest", type=Path)
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--near-mm", type=int, default=0)
        p.add_argument("--far-mm", type=int, default=1200)
        if name == "run":
            p.add_argument(
                "--threshold",
                type=float,
                default=1.12,
                help="Directional scale ratio for calibrated native sampling",
            )
            p.add_argument(
                "--detect",
                action="store_true",
                help="Report additional two-view candidates without editing them",
            )
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose an empty output directory to preserve existing data.")
    if not 0 <= args.near_mm < args.far_mm <= 65535:
        parser.error("Expected 0 <= near < far <= 65535")
    if args.mode == "demo":
        file = fixture(args.out / "fixture")
        run(file, args.out / "repaired", args.near_mm, args.far_mm)
        stitch(file.parent / "strip.json", args.out / "stitched", args.near_mm, args.far_mm)
    elif args.mode == "stitch":
        result = stitch(args.manifest, args.out, args.near_mm, args.far_mm)
        print(f"Saved {len(result['tracks'])} candidate tracks to {args.out/'input.json'}")
    else:
        run(args.manifest, args.out, args.near_mm, args.far_mm, args.threshold, args.detect)


if __name__ == "__main__":
    main()
