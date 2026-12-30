"""主题检索和笔记驱动的每日推荐分开存放。检索不创建笔记或修改阅读历史。"""
import json
import re
from pathlib import Path

from . import papers
from .storage import atomic_write, validate_day


def _path(root: Path, day: str):
    validate_day(day)
    path = root / "research" / f"{day}.json"
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("主题检索目录不能是符号链接")
    return path


def saved(root, day):
    path = _path(root, day)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def remember(root, day, topic, results):
    path = _path(root, day)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    earlier = [item for item in saved(root, day) if item["topic"].casefold() != topic.casefold()]
    data = [{"topic": topic, "results": results}, *earlier]
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _card(paper, phrase):
    # 只展示真实摘要的命中片段，不让模型杜撰论文或推断论文结论。
    abstract = paper["abstract"]
    hit = phrase.search(abstract)
    start = max(0, hit.start() - 80) if hit else 0
    end = start + 290
    excerpt = ("…" if start else "") + abstract[start:end] + ("…" if end < len(abstract) else "")
    return {"id": paper["id"], "title": paper["title"], "url": paper["url"],
            "reason": excerpt, "question": ""}


def lookup(root, day, topic, *, online=False):
    topic = " ".join(topic.split())
    if not 1 <= len(topic) <= 140:
        raise ValueError("请输入 1 至 140 字的研究主题")
    phrase = re.compile(r"[\s-]+".join(map(re.escape, topic.split())), re.IGNORECASE)
    if online:
        rows = papers.search_arxiv(topic)
        source = "arXiv"
    else:
        previous = saved(root, day)
        for item in previous:
            if item["topic"].casefold() == topic.casefold():
                if item != previous[0]:
                    remember(root, day, topic, item["results"])
                return {**item, "answer": f"找到「{topic}」的 {len(item['results'])} 条主题荐读。",
                        "trace": ["复用本地主题检索结果"]}
        pool = papers.list_papers(root, day, set())
        rows = [p for p in pool if phrase.search(p["title"]) or phrase.search(p["abstract"])]
        rows.sort(key=lambda p: not phrase.search(p["title"]))
        source = f"当天本地候选池（{len(pool)} 篇）"

    results = [_card(row, phrase) for row in rows[:6]]
    if results:
        remember(root, day, topic, results)
        answer = f"从{source}找到 {len(results)} 篇与「{topic}」相关的论文。"
    elif online:
        answer = f"arXiv 没有返回「{topic}」相关论文。请尝试更短的英文关键词。"
    else:
        answer = (f"{source}没有匹配「{topic}」的标题或摘要。"
                  "可尝试其他关键词，或在允许联网时使用 arXiv 搜索。")
    return {"answer": answer, "trace": [f"主题检索 · {source} · {len(results)} 篇"],
            "topic": topic, "results": results}
