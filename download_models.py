"""Download and verify the two public RowGuard v0.4.0 YOLOv8n checkpoints."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


BASE = "https://github.com/siyue1500/RowGuard/releases/download/v0.4.0/"
FILES = {
    "main.pt": (6180963, "d0d3aba3e52f25b3afdb6d6567816788d840a957b1d91ef93b77926448d3409b"),
    "prior.pt": (6181390, "3d343cfff50f426cd506aec23b990cf85a51bf759a8fa5696c8909c671553279"),
}


def fetch(folder, name, size, digest):
    target = folder / name
    if target.exists() or target.is_symlink():
        if (target.is_file() and target.stat().st_size == size
                and sha256(target.read_bytes()).hexdigest() == digest):
            return
        raise ValueError(f"Refusing to overwrite {target}. Choose another --out folder.")
    # 验证完整文件后才写入目标目录。独占创建避免覆盖用户自己的同名权重。
    with urlopen(BASE + name, timeout=90) as response:
        data = response.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid size or SHA-256 for {name}")
    with target.open("xb") as output:
        output.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        for filename, (size, digest) in FILES.items():
            fetch(args.out, filename, size, digest)
            print(f"Verified {args.out / filename}  {digest}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
