"""课程模型清单与可恢复的 4-bit 权重安装。推理不调用下载器。"""
import hashlib
import json
import os
import platform
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path
from urllib.request import Request, urlopen

from filelock import FileLock

from . import BASE, LAUNCHER
from .storage import atomic_write

MODELS = BASE / "models"
SIZES = {"1.7b": "Qwen3-1.7B", "4b": "Qwen3-4B-Instruct-2507"}
# Hugging Face 仓库提交号。镜像也必须通过同一份 SHA-256 清单。
_MLX = {
    "1.7b": "3b1b1768f8f8cf8351c712464f906e86c2b8269e",
    "4b": "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
}
_GGUF = {
    "1.7b": ("d7f544eead698dbd1f15126ef60b45a1e1933222",
             "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    "4b": ("a06e946bb6b655725eafa393f4a9745d460374c9",
           "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
}


def device():
    override = os.getenv("PRA_DEVICE", "").strip().lower()
    if override and override not in {"mlx", "cpu", "cuda"}:
        raise ValueError("PRA_DEVICE 只能是 mlx、cpu 或 cuda，也可取消设置以自动选择")
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    return override or ("mlx" if apple else "cpu")


def installed_size():
    selection = MODELS / "selected.txt"
    size = selection.read_text(encoding="utf-8").strip() if selection.is_file() else "4b"
    if size not in SIZES:
        raise ValueError(f"无法识别模型大小，请重新运行 {LAUNCHER} setup")
    return size


def model_path(size, backend):
    if backend == "mlx":
        return MODELS / f"qwen3-{size}"
    return MODELS / "gguf" / f"{SIZES[size]}-Q4_K_M.gguf"


def _catalog(size, backend):
    path = model_path(size, backend)
    if backend == "mlx":
        manifest = Path(__file__).with_name(f"qwen3-{size}.sha256.json")
        files = json.loads(manifest.read_text(encoding="utf-8"))
        return f"mlx-community/{SIZES[size]}-4bit", _MLX[size], path, files
    revision, digest = _GGUF[size]
    return f"unsloth/{SIZES[size]}-GGUF", revision, path.parent, {path.name: digest}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(url, partial):
    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("下载偏移不一致")
        elif response.status == 200:
            offset = 0  # 服务器不支持续传
        else:
            raise ValueError("下载请求未成功")
        total = int(response.headers.get("Content-Length", 0)) + offset
        done = offset
        with partial.open("ab" if offset else "wb") as f:
            while chunk := response.read(1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if done // (128 << 20) != (done - len(chunk)) // (128 << 20):
                    print(f"  已下载 {done / 1e9:.2f} GB", flush=True)
        if total > offset and done != total:
            raise OSError("下载未完成")


def _ensure(target, digest, repo, revision, offline):
    if target.is_file() and checksum(target) == digest:
        return
    if offline:
        raise FileNotFoundError(f"离线校验失败：{target.name} 缺失或损坏。请联网重新执行 setup")
    partial = target.with_name(target.name + ".part")
    if partial.is_symlink():
        raise ValueError("下载临时文件不能是符号链接")
    for base in (f"https://modelscope.cn/models/{repo}/resolve/master",
                 f"https://huggingface.co/{repo}/resolve/{revision}"):
        print(f"下载并校验 {target.name} · {base.split('/')[2]}", flush=True)
        try:
            _download(f"{base}/{target.name}", partial)
        except (HTTPException, OSError, ValueError) as exc:
            if getattr(exc, "code", None) == 416:
                partial.unlink(missing_ok=True)
            continue
        if checksum(partial) == digest:
            partial.replace(target)
            return
        partial.unlink(missing_ok=True)
    raise RuntimeError(f"{target.name} 下载或 SHA-256 校验失败。检查网络与磁盘后重试 setup")


def install(size="4b"):
    backend = device()
    # 条件依赖在不支持的平台上可能会全部跳过，pip check 仍能通过。
    module = "mlx_lm" if backend == "mlx" else "llama_cpp"
    if not os.getenv("PRA_DEVICE", "").strip() and find_spec(module) is None:
        raise RuntimeError(
            f"当前 Python 环境未安装推理后端 {module}，已停止下载。请核对 README 的系统架构与 "
            "64 位 Python 3.12 要求，在项目 .venv 中安装 requirements.txt 后重试。"
        )
    MODELS.mkdir(parents=True, exist_ok=True)
    with FileLock(MODELS / ".setup.lock"):
        repo, revision, folder, files = _catalog(size, backend)
        print(f"本地模型 · {SIZES[size]} · 4-bit · {backend.upper()}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        offline = os.getenv("HF_HUB_OFFLINE", "").strip().upper() in {"1", "TRUE", "YES", "ON"}
        for name, digest in files.items():
            _ensure(folder / name, digest, repo, revision, offline)
        # 切换模型失败时仍能继续使用之前的选择。
        atomic_write(MODELS / "selected.txt", size + "\n")
    print(f"{len(files)} 个文件校验通过 · {model_path(size, backend)}")
    print(f"运行 {LAUNCHER} web 启动工作台。")
