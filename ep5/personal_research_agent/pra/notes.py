"""用 Markdown 作为唯一笔记源。上层在追加时持有工作区锁。"""

import re
import unicodedata
from pathlib import Path

from .storage import atomic_write, validate_day

_ID = r"[A-Za-z0-9_-]{1,80}"
_HEADER = re.compile(rf"^## (\d{{4}}-\d{{2}}-\d{{2}}) · ({_ID})[ \t]*$", re.MULTILINE)


def topics(root: Path) -> list[str]:
    """仅列出可操作的主题。调用者传入的主题必须来自这份列表。"""
    folder = root / "notes"
    if root.is_symlink() or folder.is_symlink():
        raise ValueError("笔记目录不能使用符号链接")
    return sorted(
        p.stem for p in folder.glob("*.md")
        if not p.is_symlink() and p.is_file() and p.stem.isprintable()
        and not p.stem.startswith(".") and "\\" not in p.stem
    )


def _records(root: Path):
    seen = set()
    for topic in topics(root):
        body = (root / "notes" / f"{topic}.md").read_text(encoding="utf-8")
        # split 保留两个捕获组，每个小节按 日期、ID、正文 排列。忽略文件标题。
        sections = _HEADER.split(body)
        for offset in range(1, len(sections), 3):
            day, note_id, text = sections[offset:offset + 3]
            validate_day(day)
            if note_id in seen:
                raise ValueError(f"笔记 ID 重复，无法唯一引用 {note_id}")
            seen.add(note_id)
            yield {"id": note_id, "date": day, "topic": topic, "text": text.strip()}


def append_note(root: Path, topic: str, day: str, note_id: str, text: str) -> None:
    """只允许向已有主题追加。重复提交同一条记录时不重写文件。"""
    if topic not in topics(root):
        raise ValueError("请选择已有笔记主题")
    validate_day(day)
    if not re.fullmatch(_ID, note_id):
        raise ValueError("无效的笔记 ID")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or re.search(r"^\s*#{1,2}(?:\s|$)", text, re.MULTILINE):
        raise ValueError("笔记正文不能为空，也不能包含一级或二级标题")

    for row in _records(root):
        if row["id"] == note_id:
            if (row["topic"], row["date"], row["text"]) == (topic, day, text):
                return
            raise ValueError(f"笔记 ID {note_id} 已被使用")
    path = root / "notes" / f"{topic}.md"
    # 保留原有字节内容，包括手写的注释、空行和换行格式。
    previous = path.read_bytes().decode("utf-8")
    separator = "\n" if previous.endswith("\n") else "\n\n"
    atomic_write(path, f"{previous}{separator}## {day} · {note_id}\n\n{text}\n")


def _terms(text: str) -> set[str]:
    """中文用相邻双字匹配，英文用完整单词匹配，不需要词典或向量库。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    terms = set(re.findall(r"[a-z0-9]+", text))
    for phrase in re.findall(r"[\u3400-\u9fff]+", text):
        terms.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    return terms - {"一下", "查一", "帮我", "笔记", "我的", "什么", "为什", "关于", "记录"}


def search_notes(root: Path, query: str = "", day: str | None = None) -> list[dict]:
    """按不同命中词数排序，同分时优先近期记录。空查询列出全部或指定日期的记录。"""
    if day is not None:
        validate_day(day)
    query = query.strip()
    terms = _terms(query)
    ranked = []
    for row in _records(root):
        if day is not None and row["date"] != day:
            continue
        score = 0
        if query:
            document = f"{row['id']} {row['topic']} {row['text']}"
            score = len(terms & _terms(document))
            if not score and not (len(query) == 1 and query in document):
                continue
        ranked.append((score, row))
    ranked.sort(key=lambda pair: (pair[0], pair[1]["date"]), reverse=True)
    return [row for _, row in ranked]
