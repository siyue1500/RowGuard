"""Opt-in, version-pinned tomato detector. Never send local image data to the network."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

REVISION = "a228d44bdf24306cedec6d433da093242c4fb05d"
MODEL_URL = f"https://huggingface.co/AitorConS/tomatoACLv1/resolve/{REVISION}/tomatoACLv1.onnx"
MODEL_SHA256 = "993908fcb60285115a53a9f5e4a47d0bbe6e1ca312c17ca6e5a493ca3a7514bd"
MODEL_BYTES = 10814128
MODEL_SIDE = 960


def get_verified(url, size, digest):
    """Fetch a known asset with a fixed size limit. Never execute code from the host."""
    request = Request(url, headers={"User-Agent": "RowGuard/0.3 (github.com/siyue1500/RowGuard)"})
    with urlopen(request, timeout=90) as response:
        data = response.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError("Download did not match the published size and SHA-256")
    return data


def tomato_model(cache=None):
    """Cache just the ONNX graph. Re-check it before each run, even when offline."""
    folder = Path(cache) if cache is not None else Path.home() / ".cache" / "rowguard"
    file = folder / f"tomatoACLv1-{REVISION[:12]}.onnx"
    if file.exists():
        if (
            file.stat().st_size != MODEL_BYTES
            or sha256(file.read_bytes()).hexdigest() != MODEL_SHA256
        ):
            raise ValueError(f"Invalid cached model at {file}. Move it aside and rerun.")
        return file
    folder.mkdir(parents=True, exist_ok=True)
    print("Downloading AitorConS/tomatoACLv1 ONNX (10.8 MB) ...", flush=True)
    data = get_verified(MODEL_URL, MODEL_BYTES, MODEL_SHA256)
    # 校验完成后原子替换，下载中断不会留下一个外观正常的残缺模型。
    with TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp) / file.name
        tmp.write_bytes(data)
        tmp.replace(file)
    return file
