"""论文筛选与 Markdown 输出。模型不产生来源链接，待办必须能在原文中找到。"""
import hashlib
import json
import re

from .decisions import Picks, Summary, decide
from .storage import atomic_write, history, locked, report_path, save_history


def plain(text):
    """外部论文标题、笔记和模型输出作为纯文本，避免注入 Markdown 图片或 HTML。"""
    return " ".join(text.split()).translate(str.maketrans("<>[]", "＜＞［］"))


def choose_papers(model, notes, papers):
    # 同时控制笔记和论文的上下文；大候选池分组初筛，最后一轮再比较。
    scope = [{"id": n["id"], "text": n["text"][:900]} for n in notes[-12:]]
    note_ids = {n["id"] for n in scope}

    def select(batch):
        by_id = {p["id"]: p for p in batch}
        payload = {"notes": scope, "papers": [
            {"id": p["id"], "title": p["title"][:240], "abstract": p["abstract"][:1000]}
            for p in batch
        ]}
        selection = decide(model, Picks, payload)
        valid = []
        for pick in selection.picks:
            if pick.note_id not in note_ids or pick.id not in by_id:
                continue
            original = by_id.pop(pick.id)
            valid.append({**pick.model_dump(), "title": original["title"], "url": original["url"]})
        return valid

    if not papers or not notes:
        return []
    while len(papers) > 12:
        selected = {pick["id"] for i in range(0, len(papers), 12)
                    for pick in select(papers[i:i + 12])}
        papers = [paper for paper in papers if paper["id"] in selected]
    return select(papers) if papers else []


def render_picks(picks):
    if not picks:
        return "暂无合适的新论文。"
    entries = []
    for i, pick in enumerate(picks, 1):
        url = pick["url"]
        source = f"{pick['id']} · {url}" if url else f"本地候选池 · {pick['id']}"
        entries.append(
            f"### {i}. {plain(pick['title'])}\n\n"
            f"关联笔记 {pick['note_id']} · {plain(pick['reason'])}\n\n"
            f"阅读问题　{plain(pick['question'])}\n\n"
            f"来源　{source}"
        )
    return "\n\n".join(entries)


def report_signature(notes, picks, read_ids, candidates=()):
    """只比较所选日期的内容，其他日期的阅读和微信投递不会使简报过期。"""
    read = [p["id"] for p in picks if p["id"] in read_ids]
    inputs = [notes, picks, read]
    # 尚无推荐时，新增或更新的候选可能改变选文结果。已有推荐则继续复用。
    if notes and not picks and candidates:
        inputs.append(candidates)
    data = json.dumps(inputs, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _note_todos(original, proposed):
    # 模型有时补上句末标点。去掉标点后仍然要求逐字命中。
    excerpts = [item.rstrip("。.!！").strip() for item in proposed]
    valid = [item for item in excerpts if item and item in original]
    if valid:
        return valid

    # 仅在本条笔记没有有效摘录时补选明确的计划整句。保留问号，避免把问题当作计划。
    for sentence in re.split(r"(?<=[。！？!?；;\n])", original):
        item = sentence.strip().rstrip("。.!！；;").strip()
        # 单句命令也会原样存入笔记。去掉开头的记笔记指令，待办仍是原文的连续片段。
        item = re.sub(r"^(?:请)?(?:帮我记一下|帮我记下|记录一下|记笔记)[，,：:]\s*", "", item)
        if not re.fullmatch(
            r"(?:(?:我(?:们)?)?(?:明天|后天|下周)(?:要|做(?!的)|复测|检查|验证|测试|整理|核对)"
            r"|我想试试|待办[：:])\s*\S.+", item
        ):
            continue
        if len(item) > 500 or re.search(r"[？?吗呢不没已]|什么|怎么|如何|要是|取消|完毕|完成了|做完了", item):
            continue
        valid.append(item)
    return valid


def write_report(root, model, day, notes, picks, candidates=()):
    learning, todos = [], []
    for note in notes:
        original = note["text"]
        result = decide(model, Summary, {"text": original})
        ref = f"《{plain(note['topic'])}》{note['id']}"
        learning.append(f"- {plain(result.summary)}　{ref}")
        for excerpt in _note_todos(original, result.todos):
            todos.append(f"- [ ] {plain(excerpt)}　{ref}")
    # 推理期间不持锁。写入前再读取已读状态，避免覆盖刚刚标记的记录。
    with locked(root):
        state = history(root)
        read = set(state["read_ids"])
        finished = [p for p in picks if p["id"] in read]
        remaining = [p for p in picks if p["id"] not in read]
        sections = [f"# 学习简报 · {day}", "## 今日学习", "\n".join(learning) or "今日无新增笔记。"]
        if finished:
            sections.extend(["## 已读论文", render_picks(finished)])
        if remaining or not finished:
            sections.extend(["## 值得读的论文", render_picks(remaining)])
        sections.extend(["## 下一步", "\n".join(dict.fromkeys(todos)) or "暂无。"])
        body = "\n\n".join(sections)
        atomic_write(report_path(root, day), body + "\n")
        state.setdefault("report_inputs", {})[day] = report_signature(notes, picks, read, candidates)
        save_history(root, state)
    return body
