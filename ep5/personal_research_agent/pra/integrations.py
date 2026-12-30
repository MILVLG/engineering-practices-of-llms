"""微信论文摘要和飞书笔记副本。外部写入只使用服务进程配置的目标。"""
import time

from . import LAUNCHER
from .autonomy import private_text
from .clawbot import ClawBot, NeedBinding, NeedMessage, plain_text
from .feishu import FeishuNotes
from .feishu_resources import LABELS
from .literature import saved
from .notes import search_notes
from .papers import available_papers, list_papers
from .storage import history, locked, save_history
from .wechat import Rejected, WeChatPush, markdown, public_papers

ACTIONS = {"push-wechat", "sync-feishu", "read-feishu"}
_WECHAT_STATUS = {
    "sending": "正在提交",
    "accepted": "微信推送已受理",
    "binding": "微信绑定失效，请检查账号或重新扫码",
    "waiting": "等待本人给 ClawBot 发消息",
    "rejected": "提交被拒绝，可重试",
    "unknown": "结果未知，请先核对微信",
}


def _status(receipt):
    status = receipt.get("status")
    if status == "sending" and time.time() - receipt["at"] > 180:
        # 进程异常退出时请求可能已经到达网关，仅允许用户核对后手动重试。
        return "unknown"
    return status


def _candidates(root, day, state, pool=None):
    """优先发个性化荐读。没有合适的推荐时，依次取当天主题论文、分类候选。"""
    sent = {url for record in state.get("wechat", {}).values()
            if record["status"] == "accepted" for url in record["urls"]}
    read = set(state["read_ids"])

    def fresh(rows):
        unique = {}
        for row in rows:
            for paper in public_papers([row]):
                url = paper["url"]
                if url not in sent and url.split("/abs/")[-1] not in read:
                    unique.setdefault(url, paper)
            if len(unique) == 2:
                break
        return list(unique.values())

    picks = fresh(state["daily"].get(day, []))
    if picks:
        return picks, "每日推荐"
    research = fresh(p for item in saved(root, day) for p in item["results"])
    if research:
        return research, "主题荐读"
    if pool is None:
        pool = list_papers(root, day, set())
    return fresh(available_papers(pool, state)), "分类候选"


class Integrations:
    def __init__(self, root, wechat=None, feishu=None):
        self.root = root
        self.wechat = wechat
        self.feishu = feishu
        self.time = ""

    @property
    def channel(self):
        if isinstance(self.wechat, ClawBot):
            return "ClawBot（复用 DailyBot）" if self.wechat.shared else "ClawBot"
        return "Server酱 Turbo" if isinstance(self.wechat, WeChatPush) else ""

    @property
    def auto_target(self):
        if isinstance(self.feishu, FeishuNotes):
            return self.feishu.auto
        return "base" if self.feishu else ""

    def _feishu_status(self, state, notes):
        if not self.feishu:
            return {"feishu_status": "未配置", "feishu_targets": [], "feishu_auto": "", "feishu_identity": ""}
        client = self.feishu
        multi = isinstance(client, FeishuNotes)
        options = []
        for key in (client.targets if multi else ("base",)):
            can_write = not multi or key in client.writable
            synced = (state.get("feishu_sync", {}).get(client.scope(key), {})
                      if multi else state.get("feishu", {}))
            count = sum(synced.get(n["id"]) == "synced" for n in notes)
            failed = sum(synced.get(n["id"]) == "failed" for n in notes)
            label = f"已同步 {count}/{len(notes)} 条" if notes else "已配置"
            if failed:
                label += f" · {failed} 条失败"
            options.append({"key": key, "label": LABELS[key], "writable": can_write,
                            "status": label if can_write else "数据表目录"})
        return {"feishu_targets": options, "feishu_auto": self.auto_target,
                "feishu_identity": client.identity if multi else "应用身份",
                "feishu_status": (options[0]["status"] if len(options) == 1 else
                                  f"已配置 {len(options)} 个目标" if options else "可通过链接读取")}

    def snapshot(self, day, state, notes, *, pool=None):
        wx = _status(state.get("wechat", {}).get(day, {}))
        submitted = wx in ("accepted", "sending")
        papers, source = [], ""
        if self.wechat and not submitted:
            papers, source = _candidates(self.root, day, state, pool)
        wx_label = source if papers else "暂无新论文"
        if wx == "accepted":
            wx_label = f"已受理 · {len(state['wechat'][day]['urls'])} 篇"
        elif wx:
            wx_label = _WECHAT_STATUS[wx]
        session = self.wechat.status() if isinstance(self.wechat, ClawBot) else ""
        if wx == "waiting" and session == "ready":
            wx_label = "会话已更新"
        if session == "binding" and not submitted:
            wx_label = _WECHAT_STATUS["binding"]
        return {
            "time": self.time, "wechat": bool(self.wechat), "feishu": bool(self.feishu),
            "wechat_channel": self.channel, "wechat_session": session,
            "wechat_pending": wx == "waiting" and state["wechat"][day].get("scheduled", False),
            "wechat_sent": submitted, "papers": papers,
            "wechat_status": wx_label if self.wechat else "未配置",
            **self._feishu_status(state, notes),
        }

    def preview(self, day, *, legacy=False):
        state = history(self.root)
        status = _status(state.get("wechat", {}).get(day, {}))
        if status in ("accepted", "sending"):
            return {"answer": f"{day} · {_WECHAT_STATUS[status]}，不会再次发送。", "trace": ["仅预览"]}
        items, source = _candidates(self.root, day, state)
        render = markdown if legacy else plain_text
        return {"answer": render(day, items), "trace": ["仅预览 · " + source]}

    def push(self, day, *, scheduled=False, pending_only=False):
        if not self.wechat:
            raise ValueError(f"请先运行 {LAUNCHER} bind-wechat 绑定本人微信 ClawBot")
        # 预先留下提交记录，防止定时任务、网页和另一个 CLI 同时发出同一份通知。
        with locked(self.root):
            state = history(self.root)
            receipts = state.setdefault("wechat", {})
            previous = receipts.get(day, {})
            status = _status(previous)
            if pending_only and not (status == "waiting" and previous.get("scheduled")):
                return None
            if status in ("accepted", "sending") or (scheduled and status == "unknown"):
                return f"{day} · {_WECHAT_STATUS[status]}，跳过重复提交。"
            papers, source = _candidates(self.root, day, state)
            if not papers:
                return f"{day} 没有可推送的新 arXiv 论文，未发送。"
            receipt = {"status": "sending", "at": time.time(), "urls": [p["url"] for p in papers]}
            if scheduled or (status == "waiting" and previous.get("scheduled")):
                receipt["scheduled"] = True
            receipts[day] = receipt
            save_history(self.root, state)
        # 网络请求期间释放工作区锁，本地记笔记和查阅照常工作。
        try:
            self.wechat.send(day, papers)
        except NeedMessage:
            result = "waiting"
        except NeedBinding:
            result = "binding"
        except Rejected:
            result = "rejected"
        except (RuntimeError, OSError):
            result = "unknown"
        else:
            result = "accepted"
        with locked(self.root):
            state = history(self.root)
            if state["wechat"].get(day) == receipt:
                state["wechat"][day]["status"] = result
                save_history(self.root, state)
        hint = ""
        if result == "waiting":
            hint = "请在私聊中发送 /help，" + ("今天内会自动补发。" if receipt.get("scheduled") else "然后手动重试。")
        return f"{day} · {source} {len(papers)} 篇 · {_WECHAT_STATUS[result]}。{hint}"

    def retry_waiting(self, day):
        """只补发当天因未打开回复窗口而搁置的定时任务。"""
        receipt = history(self.root).get("wechat", {}).get(day, {})
        if receipt.get("status") != "waiting" or not receipt.get("scheduled"):
            return
        if self.wechat.shared and self.wechat.status() == "waiting":
            return
        return self.push(day, scheduled=True, pending_only=True)

    def sync(self, notes, target=""):
        if not self.feishu:
            raise ValueError("飞书未配置，请先设置应用凭证或个人访问令牌")
        scope = ""
        if isinstance(self.feishu, FeishuNotes):
            writable = self.feishu.writable
            target = target or self.auto_target or (writable[0] if len(writable) == 1 else "")
            if target not in writable:
                raise ValueError("请从已配置的云文档、Wiki 或多维表格中选择同步目标")
            scope = self.feishu.scope(target)
        if not notes:
            return "当日没有笔记，未同步。"
        successful = skipped = 0
        for note in notes:
            if private_text(note["text"]) or private_text(note["topic"]):
                skipped += 1
                continue
            try:
                if scope:
                    self.feishu.upsert(note, target)
                else:
                    self.feishu.upsert(note)
            except (RuntimeError, OSError, ValueError):
                status = "failed"
            else:
                status = "synced"
                successful += 1
            with locked(self.root):
                state = history(self.root)
                if scope:
                    state.setdefault("feishu_sync", {}).setdefault(scope, {})[note["id"]] = status
                else:
                    state.setdefault("feishu", {})[note["id"]] = status
                save_history(self.root, state)
            if status == "failed":
                # 授权或网络异常时停止本批，避免连续请求和长时间占用页面。
                return (f"飞书同步失败，已成功 {successful} 条。本地笔记已保留，"
                        "请检查授权、同步目标、表格字段或远端笔记是否被修改。")
        result = f"飞书已同步 {successful} 条。"
        if scope:
            result += f"目标为{LABELS[target]}。"
        if skipped:
            result += f"已跳过 {skipped} 条含保密要求或疑似敏感信息的笔记。"
        return result

    def manual(self, action, day, target=""):
        if action == "push-wechat":
            answer = self.push(day)
        elif action == "sync-feishu":
            answer = self.sync(search_notes(self.root, day=day), target)
        else:
            raise ValueError("不支持的外部操作")
        return {"answer": answer, "trace": ["手动操作 · " + answer]}
