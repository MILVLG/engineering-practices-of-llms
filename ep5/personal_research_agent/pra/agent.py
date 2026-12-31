"""LangGraph 工作流。终端、定时器和本地网页共享相同的工具与规则。"""
import hashlib
import operator
import os
import time
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from . import autonomy, integrations, websearch
from .cloud import CloudModel
from .decisions import Answer, Route, Topic, decide
from .feishu_reader import read_command, read_feishu
from .literature import lookup, saved
from .model import LocalModel
from .notes import append_note, search_notes, topics
from .papers import available_papers, fetch_arxiv, list_papers
from .research import choose_papers, render_picks, report_signature, write_report
from .storage import (
    history,
    initialize,
    locked,
    report_path,
    save_history,
    validate_day,
)


class State(TypedDict, total=False):
    action: str
    text: str
    day: str
    note_id: str
    note_topic: str
    intent: str
    options: list[str]
    notes: list[dict]
    topic: str
    mode: str
    tool: str
    term: str
    attempts: list[tuple[str, str]]
    sources: list[dict]
    suggestion: dict
    results: list[dict]
    candidates: list[dict]
    picks: list[dict]
    answer: str
    trace: Annotated[list[str], operator.add]


class Agent:
    def __init__(self, root: Path, model=None, categories=("cs.CV", "cs.AI", "cs.CL"), *,
                 mode="auto", cloud=None, wechat=None, feishu=None):
        if mode not in autonomy.MODES:
            raise ValueError("无效的运行模式")
        self.mode = mode
        self.cloud = None if mode == "offline" else (cloud or CloudModel.from_env())
        self.root = Path(root).expanduser().absolute()
        initialize(self.root)
        # 同名工作区也必须隔离浏览器回复，不将本机完整路径交给网页。
        self.workspace_id = hashlib.sha256(os.fsencode(self.root.resolve())).hexdigest()
        self.integrations = integrations.Integrations(
            self.root, wechat if mode != "offline" else None, feishu if mode != "offline" else None)
        self.model = model or LocalModel()
        self.categories = list(categories)
        graph = StateGraph(State)
        for node in (self.route, self.list_topics, self.record, self.sync_note, self.query, self.chat,
                     self.collect, self.select, self.recommend, self.report, self.literature,
                     self.plan, autonomy.search, self.assess, self.advise, self.synthesize, self.clarify):
            graph.add_node(node.__name__, node)
        graph.add_edge(START, "route")
        graph.add_conditional_edges("route", self.dispatch, {
            "note": "list_topics", "query": "query", "chat": "chat",
            "recommend": "collect", "report": "collect", "literature": "literature",
            "plan": "plan", "search": "search", "clarify": "clarify",
        })
        graph.add_conditional_edges("plan", lambda s: "assess" if s["tool"] == "finish" else "search",
                                    ["assess", "search"])
        graph.add_conditional_edges("search", lambda s: "assess" if (
            s["action"] == "search" or len(s["attempts"]) >= autonomy.MAX_SEARCHES
        ) else "plan", ["assess", "plan"])
        graph.add_conditional_edges("assess", lambda s: "advise" if (
            s["mode"] == "hybrid" and s["sources"]
        ) else "synthesize", ["advise", "synthesize"])
        graph.add_edge("advise", "synthesize")
        graph.add_edge("synthesize", END)
        graph.add_edge("list_topics", "record")
        graph.add_edge("record", "sync_note")
        graph.add_edge("collect", "select")
        graph.add_conditional_edges("select", lambda s: s["intent"], {
            "report": "report", "recommend": "recommend",
        })
        for last in ("sync_note", "query", "chat", "report", "recommend", "literature", "clarify"):
            graph.add_edge(last, END)
        self.graph = graph.compile()

    @staticmethod
    def dispatch(s):
        if s["intent"] in ("literature", "web"):
            return "literature" if s["mode"] == "offline" else "plan"
        return s["intent"]

    def route(self, s):
        intent = s["action"]
        if intent == "search":
            return {"intent": "search", "tool": "arxiv", "term": s["text"], "topic": s["text"],
                    "trace": ["手动检索 · arXiv"]}
        if intent == "ask":
            decision = decide(self.model, Route, {"text": s["text"]})
            intent = decision.intent
            topic = decision.topic.strip()
            if intent in ("recommend", "web") and topic and topic.casefold() in s["text"].casefold():
                intent = "literature" if intent == "recommend" else "web"
                offline = s["mode"] == "offline" or autonomy.local_only(s["text"])
                label = "论文调研" if intent == "literature" else "网页资料"
                return {"intent": intent, "topic": topic, "mode": "offline" if offline else s["mode"],
                        "trace": [f"本机识别 · {label}", "仅使用本机资料" if offline else "本机规划检索词"]}
            if intent == "web" or (intent == "recommend" and topic):
                intent = "clarify"
        return {"intent": intent, "trace": [f"意图 · {intent}"]}

    def clarify(self, s):
        return {"answer": "没能从这句话中确认检索主题，尚未联网。请给出简短的主题词，例如「调研空间智能论文」。"}

    def plan(self, s):
        return autonomy.plan(self.model, s)

    def assess(self, s):
        if s["mode"] == "hybrid" and self.cloud and s["sources"]:
            return {"trace": ["将检索词及公开资料交给云端模型筛选"]}
        return {"trace": ["本机核对候选来源" if s["sources"] else "检查本地记录"]}

    def advise(self, s):
        return autonomy.advise(self.cloud, s)

    def synthesize(self, s):
        return autonomy.finish(self.root, self.model, s)

    def literature(self, s):
        with locked(self.root):
            return lookup(self.root, s["day"], s["topic"])

    def list_topics(self, s):
        options = topics(self.root)
        return {"options": options, "trace": ["列出笔记 · " + "、".join(options)]}

    def record(self, s):
        topic = decide(self.model, Topic, {"topics": s["options"], "text": s["text"]}).topic
        if topic not in s["options"]:
            topic = "其他"
        # 保存原始输入而非改写的内容，保留引用和待办的依据。
        key = s["note_id"] or "N" + uuid4().hex[:8].upper()
        with locked(self.root):
            append_note(self.root, topic, s["day"], key, s["text"])
        return {"note_id": key, "note_topic": topic, "answer": f"已记录在《{topic}》 · {key}",
                "trace": [f"归档 · notes/{topic}.md · {key}"]}

    def sync_note(self, s):
        if not self.integrations.auto_target or s["mode"] == "offline":
            return {}
        note = {"id": s["note_id"], "date": s["day"], "topic": s["note_topic"], "text": s["text"]}
        try:
            status = self.integrations.sync([note])
        except (OSError, ValueError):
            status = "本地笔记已保留，飞书同步状态无法保存，请检查工作区。"
        return {"answer": s["answer"] + "\n" + status, "trace": [status]}

    def query(self, s):
        text = s["text"]
        today = "今天" in text or "今日" in text
        matches = search_notes(self.root, text, day=s["day"] if today else None)
        if today and not matches:
            matches = search_notes(self.root, day=s["day"])
        matches = [n for n in matches if n["date"] <= s["day"]][:6]
        sources = {n["id"]: f"《{n['topic']}》{n['date']} · {n['id']}" for n in matches}
        result = "笔记中未找到足够的依据。"
        if matches:
            response = decide(self.model, Answer, {
                "question": text, "notes": [{**n, "text": n["text"][:1400]} for n in matches]})
            if response.ids and all(key in sources for key in response.ids):
                refs = "、".join(sources[key] for key in dict.fromkeys(response.ids))
                result = f"{response.answer}\n\n来源　{refs}"
        return {"answer": result, "trace": [f"检索笔记 · {len(matches)} 条候选"]}

    def chat(self, s):
        return {"answer": self.model(
            "你是中文个人助理。简短回答当前问题。当前是闲聊，没有读取或修改任何文件，不要虚构执行结果。",
            s["text"], max_tokens=280), "trace": ["普通对话 · 无文件操作"]}

    def collect(self, s):
        day = s["day"]
        notes = search_notes(self.root, day=day)
        trace = [f"读取 {day} 笔记 · {len(notes)} 条"]
        state = history(self.root)
        if day in state["daily"]:
            cached = state["daily"][day]
            return {"notes": notes, "picks": cached, "trace": trace + ["复用当日推荐"]}
        if not notes:
            return {"notes": [], "picks": [], "trace": trace + ["跳过论文筛选"]}
        try:
            pool = list_papers(self.root, day, set())
        except (OSError, ValueError) as exc:
            if s["intent"] != "report":
                raise ValueError(f"无法读取 papers/{day}.json，请检查候选文件。") from exc
            return {"notes": notes, "picks": [], "trace": trace + ["候选文件不可用，仅生成笔记简报"]}
        candidates = available_papers(pool, state)
        trace.append("过滤已读和历史推荐 · 剩余 " + ("、".join(p["id"] for p in candidates) or "0 篇"))
        return {"notes": notes, "candidates": candidates, "trace": trace}

    def select(self, s):
        if "picks" in s:
            return {"trace": []}
        picks = choose_papers(self.model, s["notes"], s["candidates"])
        # 无候选时不冻结空结果。稍后导入论文或补记笔记后可以再次尝试。
        if picks:
            with locked(self.root):
                # 推理期间另一个进程可能已写入今日推荐或标记已读。
                state = history(self.root)
                if s["day"] in state["daily"]:
                    return {"picks": state["daily"][s["day"]], "trace": ["复用当日推荐"]}
                excluded = set(state["read_ids"]) | set(state["recommended_ids"])
                picks = [p for p in picks if p["id"] not in excluded]
                if picks:
                    state["daily"][s["day"]] = picks
                    state["recommended_ids"].extend(p["id"] for p in picks)
                    save_history(self.root, state)
        return {"picks": picks, "trace": [f"核验论文与笔记 ID · 选中 {len(picks)} 篇"]}

    def recommend(self, s):
        answer = render_picks(s["picks"])
        if not s["notes"]:
            answer = "今日无新增笔记，请先记录研究问题。"
        elif not s["picks"] and not list_papers(self.root, s["day"], set()):
            answer = "今天还没有论文候选。请导入本地论文，或在联网模式下使用「联网获取」。"
        return {"answer": answer}

    def report(self, s):
        body = write_report(self.root, self.model, s["day"], s["notes"], s["picks"], s.get("candidates", ()))
        return {"answer": body, "trace": [f"写入简报 · reports/{s['day']}.md"]}

    def snapshot(self, day: str):
        validate_day(day)
        with locked(self.root):
            state = history(self.root)
            path = report_path(self.root, day)
            report = path.read_text(encoding="utf-8") if path.exists() else ""
            notes = search_notes(self.root, day=day)
        picks = state["daily"].get(day, [])
        previous = state.get("report_inputs", {}).get(day)
        pool_error = ""
        try:
            pool = list_papers(self.root, day, set())
        except (OSError, ValueError):
            pool = []
            pool_error = f"无法读取 papers/{day}.json，请检查文件格式和权限。笔记和简报仍可使用。"
        candidates = available_papers(pool, state) if report and notes and not picks else ()
        stale = bool(report) and previous != report_signature(notes, picks, state["read_ids"], candidates)
        research = saved(self.root, day)
        return {
            "date": day, "topics": topics(self.root), "notes": notes,
            "integrations": self.integrations.snapshot(day, state, notes, pool=pool),
            "read_ids": state["read_ids"], "picks": picks,
            "research": research[0] if research else None,
            "pool_size": len(pool), "pool_error": pool_error,
            "pool_exists": (self.root / "papers" / f"{day}.json").exists(),
            "report": report, "report_stale": stale,
            "model": self.model.name, "workspace": self.root.name, "workspace_id": self.workspace_id,
            "mode": self.mode, "cloud_model": self.cloud.name if self.cloud else "",
            "web_provider": websearch.provider(),
        }

    def handle(self, action: str, day: str, text: str = "", *, note_id: str = "",
               mode=None, progress=None, feishu_target=""):
        validate_day(day)
        if action not in {"ask", "recommend", "report", "read", "fetch", "search"} | integrations.ACTIONS:
            raise ValueError("不支持的操作")
        if not isinstance(text, str) or len(text) > 4000 or (action == "ask" and not text.strip()):
            raise ValueError("请使用 1 至 4000 字的文本")
        start = time.perf_counter()
        if mode is not None and mode not in autonomy.MODES:
            raise ValueError("无效的运行模式")
        mode = self.mode if mode is None or self.mode == "offline" else mode
        if not isinstance(feishu_target, str) or len(feishu_target) > 2048 or (
                feishu_target and action not in ("read-feishu", "sync-feishu")):
            raise ValueError("飞书目标无效")
        command = read_command(text.strip()) if action == "ask" else None
        if action in integrations.ACTIONS or command:
            if mode == "offline":
                raise ValueError("离线模式已禁止微信推送和飞书读写")
            if action == "read-feishu" or command:
                target, question = command or (feishu_target, text.strip())
                with tracing_context(enabled=False):
                    return read_feishu(self.integrations.feishu, target, question, self.model, progress)
            if text:
                raise ValueError("外部写入仅接受工作日期和已配置的目标")
            return self.integrations.manual(action, day, feishu_target)
        if action in ("search", "fetch") and (mode == "offline" or autonomy.local_only(text)):
            raise ValueError("当前请求仅使用本机资料，已阻止联网")
        if action == "search" and not 1 <= len(text.strip()) <= 140:
            raise ValueError("请输入 1 至 140 字的研究主题")
        if action == "search" and progress:
            progress("正在检索 arXiv")
        if action in ("read", "fetch") or (action == "search" and mode != "hybrid"):
            return self.manual(action, day, text)
        initial = {"day": day, "text": text.strip(), "action": action, "mode": mode,
                   "note_id": note_id, "trace": [], "attempts": [], "sources": []}
        # 关闭外部追踪。每个节点完成时只对页面发布执行步骤，不发布输入或中间资料。
        with tracing_context(enabled=False):
            reported = 0
            for result in self.graph.stream(initial, stream_mode="values"):
                if progress:
                    for step in result["trace"][reported:]:
                        progress(step)
                    reported = len(result["trace"])
        result["trace"].append(f"用时 {time.perf_counter() - start:.2f} 秒")
        return result

    def manual(self, action, day, text):
        with locked(self.root):
            if action == "search":
                return lookup(self.root, day, text, online=True)
            if action == "fetch":
                try:
                    count = fetch_arxiv(self.root, day, self.categories)
                except FileExistsError as exc:
                    raise ValueError("当日已有论文候选，已保留原文件。请刷新工作区查看。") from exc
                if not count:
                    return {"answer": "arXiv 暂未返回论文，可稍后重新获取。", "trace": ["未保存空候选池"]}
                return {"answer": f"已从 arXiv 获取 {count} 篇论文。", "trace": [f"papers/{day}.json"]}
            if action == "read":
                state = history(self.root)
                if text not in {p["id"] for p in state["daily"].get(day, [])}:
                    raise ValueError("只能标记当日推荐中的论文")
                if text not in state["read_ids"]:
                    state["read_ids"].append(text)
                    save_history(self.root, state)
                return {"answer": f"已读 · {text}", "trace": ["更新阅读历史"]}
