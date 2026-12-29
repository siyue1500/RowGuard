"""Local one-command entry. Run from any directory without moving the original images."""

import argparse
from pathlib import Path
from rowguard.fruit_cli import add_arguments, execute


def main(argv=None):
    home = Path(__file__).resolve().parent
    # 既支持独立克隆仓库，也兼容旧项目在仓库旁缓存配准结果的布局。
    outputs = home / "outputs"
    if not (outputs / "rowguard_joint").is_dir():
        outputs = home.parent / "outputs"
    parser = argparse.ArgumentParser(description="Count each RGB-D camera group independently.")
    add_arguments(parser, default_root=outputs / "rowguard_joint")
    # 本地项目已经生成了配准清单。默认按脚本位置寻找，显式输入时允许另一套数据。
    args = parser.parse_args(argv)
    if args.root.resolve() == (outputs / "rowguard_joint").resolve():
        path = home / "tomato_calibration.json"
        if args.calibration is None and path.is_file():
            args.calibration = path
        preview = outputs / "rowguard_audit"
        if not args.from_strips and args.preview_root is None and all(
            (preview / group / "final" / "preview.png").is_file() for group in args.groups
        ):
            args.preview_root = preview
    return execute(args, parser)


if __name__ == "__main__":
    main()
