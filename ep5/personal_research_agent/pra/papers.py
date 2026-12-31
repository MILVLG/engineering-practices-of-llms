"""离线读取每日候选。按需联网获取分类快照，或仅按指定的主题检索 arXiv。"""

import json
import re
import stat
import time
import xml.etree.ElementTree as ET
from http.client import HTTPException
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .storage import atomic_write, validate_day

_ATOM = "{http://www.w3.org/2005/Atom}"
# 按相关度检索可能返回 2007 年前的论文，例如 cs/0205027v1。
_ARXIV_ID = r"([0-9]{4}\.[0-9]{4,5}|[a-z]+(?:-[a-z]+)*/[0-9]{7})(?:v[0-9]+)?"
_MAX_BYTES = 2_000_000
_api_lock = Lock()
_next_request = 0.0


def _path(root: Path, day: str) -> Path:
    validate_day(day)
    path = root / "papers" / f"{day}.json"
    if root.is_symlink() or path.parent.is_symlink() or path.is_symlink():
        raise ValueError("论文目录和文件不能是符号链接")
    return path


def _canonical(key: str) -> str:
    # 只对 arXiv 编号去版本，保留课程数据及其他来源中的原始 ID。
    match = re.fullmatch(_ARXIV_ID, key)
    return match[1] if match else key


def _unique(rows: list, excluded: set[str]) -> list[dict]:
    if not isinstance(rows, list):
        raise ValueError("论文文件应为 JSON 数组")  # noqa: TRY004 — 输入文件内容错误
    seen = {_canonical(key) for key in excluded}
    result = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("id", "title", "abstract")
        ):
            raise ValueError(f"第 {i} 条论文缺少有效的 id、title 或 abstract")
        key = _canonical(row["id"].strip())
        url = row.get("url", "")
        if not (re.fullmatch(r"[A-Za-z0-9][\w.:-]{0,95}", key) or re.fullmatch(_ARXIV_ID, key)):
            raise ValueError(f"第 {i} 条论文的 ID 无效")
        if not isinstance(url, str) or (url and not re.fullmatch(r"https?://[^\s<>\[\]()]+", url)):
            raise ValueError(f"第 {i} 条论文的链接无效")
        if key not in seen:
            seen.add(key)
            result.append({"id": key, "title": " ".join(row["title"].split()),
                           "abstract": " ".join(row["abstract"].split()), "url": url})
    return result


def available_papers(pool, state):
    """从已校验、去重的候选池中排除已读和已推荐的论文。"""
    excluded = {_canonical(key) for key in (*state["read_ids"], *state["recommended_ids"])}
    return [row for row in pool if row["id"] not in excluded]


def list_papers(root: Path, day: str, excluded: set[str]) -> list[dict]:
    """不存在当天快照时只返回空列表，避免读取个人笔记时隐式联网。"""
    path = _path(root, day)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return []
    if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
        raise ValueError("候选池应为不超过 2 MB 的普通 JSON 文件")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"请检查 papers/{path.name}，应为 UTF-8 编码的 JSON 数组") from exc
    return _unique(rows, excluded)


def _request(query: str, *, timeout: int = 25) -> bytes:
    global _next_request
    request = Request("https://export.arxiv.org/api/query?" + query,
                      headers={"User-Agent": "PersonalResearchAgent/1.0", "Accept": "application/atom+xml"})
    # arXiv 要求单连接，请求之间至少间隔三秒。
    with _api_lock:
        time.sleep(max(0, _next_request - time.monotonic()))
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read(_MAX_BYTES + 1)
        except HTTPError as exc:
            reason = "请求受限，请稍后重试" if exc.code == 429 else "请检查检索词或分类，稍后重试"
            raise RuntimeError(f"arXiv HTTP {exc.code}，{reason}") from exc
        except (OSError, HTTPException) as exc:
            raise RuntimeError("arXiv 连接失败或超时，请检查网络后重试") from exc
        finally:
            _next_request = time.monotonic() + 3


def _parse(data: bytes) -> list[dict]:
    if len(data) > _MAX_BYTES or b"<!DOCTYPE" in data:
        raise ValueError("arXiv 响应过大或包含不支持的 XML 声明")
    try:
        feed = ET.fromstring(data)
    except (ET.ParseError, LookupError) as exc:
        raise ValueError("arXiv 返回的 XML 无法解析") from exc
    if feed.tag != _ATOM + "feed":
        raise ValueError("arXiv 未返回 Atom 订阅源")
    rows = []
    for entry in feed.findall(_ATOM + "entry"):
        url = entry.findtext(_ATOM + "id", "").strip()
        match = re.fullmatch(r"https?://arxiv\.org/abs/" + _ARXIV_ID, url)
        # arXiv 也可能以 HTTP 200 的 Atom 条目返回错误，不能误保存为空快照。
        if not match:
            raise ValueError("arXiv 返回错误条目或无效编号，请检查检索词或分类，稍后重试")
        rows.append({"id": match[1], "title": entry.findtext(_ATOM + "title"),
                     "abstract": entry.findtext(_ATOM + "summary"),
                     "url": "https://arxiv.org/abs/" + match[1]})
    return _unique(rows, set())


def search_arxiv(topic: str, limit: int = 6) -> list[dict]:
    """只读的主题检索，不访问工作目录，也不追加推荐历史。"""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("检索数量必须是 1 至 20 的整数")
    if not isinstance(topic, str) or len(topic) > 140:
        raise ValueError("请输入 1 至 140 字的论文主题")
    # 始终提交一个短语。移除能闭合、转义引号的字符，防止输入改变查询结构。
    phrase = " ".join(re.sub(r'["“”\\]', " ", topic).split())
    if not phrase.isprintable() or not any(c.isalnum() for c in phrase):
        raise ValueError("请输入有效的论文主题")
    query = urlencode({
        "search_query": f'all:"{phrase}"', "sortBy": "relevance",
        "sortOrder": "descending", "max_results": limit * 3,
    })
    rows = _parse(_request(query, timeout=15))
    # 标题直指该主题的论文优先，其余保留 arXiv 的相关度顺序。
    rows.sort(key=lambda row: phrase.casefold() not in row["title"].casefold())
    return rows[:limit]


def fetch_arxiv(root: Path, day: str, categories: list[str], limit: int = 12) -> int:
    """只填充缺失或为空数组的候选池。无结果时返回 0，不写文件。调用方持有工作区锁。"""
    target = _path(root, day)
    if list_papers(root, day, set()):
        raise FileExistsError(f"已有 {target.name} 论文池，保留原文件")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit 必须是 1 至 100 的整数")
    if not isinstance(categories, list) or not categories or not all(
        isinstance(c, str) and re.fullmatch(r"[a-z]+(?:-[a-z]+)*(?:\.[A-Za-z]+(?:-[a-z]+)*)?", c)
        for c in categories
    ):
        raise ValueError("请指定 arXiv 学科分类列表，如 cs.CV、cs.CL")
    query = urlencode({
        "search_query": " OR ".join("cat:" + c for c in dict.fromkeys(categories)),
        "sortBy": "submittedDate", "sortOrder": "descending", "max_results": limit,
    })
    rows = _parse(_request(query))[:limit]
    if not rows:
        return 0
    content = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    if len(content.encode("utf-8")) > _MAX_BYTES:
        raise ValueError("论文候选超过 2 MB，请减少获取数量后重试")
    # 联网期间用户可能手动导入文件。再次校验，只允许替换合法的空数组。
    if list_papers(root, day, set()):
        raise FileExistsError(f"已有 {target.name} 论文池，保留原文件")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, content)
    return len(rows)
