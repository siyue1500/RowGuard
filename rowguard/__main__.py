"""Console entry point."""

import argparse
from pathlib import Path
from .demo import fixture
from .pipeline import run
from .stitch import stitch


def main():
    parser = argparse.ArgumentParser(
        prog="rowguard", description="Stitch RGB-D rows, review contours and count tomatoes across views."
    )
    # scanline 串联光流配准、全局轨迹、接缝重选、深度与形变检查。
    # 学习入口。stitch 从多帧得到长图和候选轨迹，run 读取长图与轨迹，逐条决定改不改。
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, description in [
        ("demo", "Create and repair a synthetic example"),
        ("stitch", "Join rectified frames using known horizontal offsets"),
        ("scanline", "Register a row with optical flow, global tracks and protected seams"),
        ("run", "Audit and repair a panorama"),
    ]:
        p = sub.add_parser(name, help=description)
        if name != "demo":
            p.add_argument("manifest", type=Path)
        p.add_argument("--out", required=True, type=Path)
        # 深度范围用毫米。保留 0.5 到 1.2 米时传 500 和 1200。默认下限 0 仍排除无效深度 0。
        p.add_argument("--near-mm", type=int, default=0)
        p.add_argument("--far-mm", type=int, default=1200)
        if name in ("run", "scanline"):
            # 这是变形程度的无量纲比值，只在有可信映射时参与几何判断。它和相机距离是两回事。
            p.add_argument(
                "--threshold",
                type=float,
                default=1.12,
                help="Directional scale ratio for calibrated native sampling",
            )
        if name == "run":
            p.add_argument(
                "--detect",
                action="store_true",
                help="Report additional two-view candidates without editing them",
            )
    from .fruit_cli import add_arguments, execute

    add_arguments(
        sub.add_parser("count", help="Count red, orange, yellow and green tomatoes by camera group")
    )
    args = parser.parse_args()
    if args.mode == "count":
        execute(args, parser)
        return
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose an empty output directory to preserve existing data.")
    if not 0 <= args.near_mm < args.far_mm <= 65535:
        parser.error("Expected 0 <= near < far <= 65535")
    if args.mode == "demo":
        # demo 平行演示两个实验。repaired 使用人工放入缺口的 input.json，
        # stitched 使用 strip.json 的五帧。要串联请再对 stitched/input.json 运行 run。
        file = fixture(args.out / "fixture")
        run(file, args.out / "repaired", args.near_mm, args.far_mm)
        stitch(file.parent / "strip.json", args.out / "stitched", args.near_mm, args.far_mm)
    elif args.mode == "scanline":
        try:
            from .scanline import scanline
        except ModuleNotFoundError as exc:
            if exc.name not in ("numba", "scipy"):
                raise
            parser.error('Install the research dependencies with pip install ".[scanline]"')
        scanline(args.manifest, args.out, args.near_mm, args.far_mm, args.threshold)
    elif args.mode == "stitch":
        result = stitch(args.manifest, args.out, args.near_mm, args.far_mm)
        print(f"Saved {len(result['tracks'])} candidate tracks to {args.out/'input.json'}")
    else:
        run(args.manifest, args.out, args.near_mm, args.far_mm, args.threshold, args.detect)


if __name__ == "__main__":
    main()
