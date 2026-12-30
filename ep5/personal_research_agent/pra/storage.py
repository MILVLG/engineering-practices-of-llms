"""个人目录的数据边界与原子写入。样例目录只读，使用 demo 命令生成独立副本。"""
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from filelock import FileLock

from . import BASE, LAUNCHER


def validate_day(day: str):
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError("日期格式应为 YYYY-MM-DD")


def atomic_write(path: Path, text: str):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("不允许向符号链接写入")
    # Windows 上覆盖目标前必须先关闭临时文件。统一使用 UTF-8 和 LF，
    # 以免追加笔记时重复转换此前的行尾。
    fd, name = tempfile.mkstemp(dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def initialize(root: Path):
    if root.is_symlink() or root.resolve().is_relative_to(BASE / "sample"):
        raise ValueError(f"请选择独立的工作目录，样例请用 {LAUNCHER} demo")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("notes", "papers", "reports"):
        folder = root / name
        if folder.is_symlink():
            raise ValueError(f"不支持符号链接目录 {name}")
        folder.mkdir(mode=0o700, exist_ok=True)
    with locked(root):
        for topic in ("三维视觉", "大语言模型", "其他"):
            path = root / "notes" / f"{topic}.md"
            if not path.exists() and not path.is_symlink():
                atomic_write(path, f"# {topic}\n")
        if not (root / "state.json").exists():
            save_history(root, {"read_ids": [], "recommended_ids": [], "daily": {}})


@contextmanager
def locked(root):
    """串行化编号、追加和同日推荐。独立 CLI 进程和网页线程共享这把锁。"""
    path = root / ".lock"
    if root.is_symlink() or path.is_symlink():
        raise ValueError("工作区锁不能是符号链接")
    with FileLock(path, mode=0o600):
        yield


def history(root):
    path = root / "state.json"
    if path.is_symlink():
        raise ValueError("阅读记录不能是符号链接")
    state = json.loads(path.read_text(encoding="utf-8"))
    state.setdefault("daily", {})
    return state


def save_history(root, state):
    atomic_write(root / "state.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def report_path(root, day):
    validate_day(day)
    path = root / "reports" / f"{day}.md"
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("简报不能是符号链接")
    return path
