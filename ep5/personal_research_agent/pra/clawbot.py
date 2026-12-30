"""微信 ClawBot 的本人私聊接口。仅按本机绑定发送，不接受网页指定收件人。"""
import base64
import hashlib
import json
import re
import secrets
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlencode

from .storage import atomic_write, locked, validate_day
from .wechat import Rejected, public_papers

ROOT_URL = "https://ilinkai.weixin.qq.com"
_FILE = ".clawbot.json"
_WINDOW = 24 * 3600
_MAX_BYTES = 1024 * 1024


class NeedMessage(Rejected):
    """仅当用户重新打开 24 小时窗口后才可投递。"""


class NeedBinding(Rejected):
    """未绑定本人、账号已更换或登录已失效。"""


def origin(url):
    if not isinstance(url, str) or not re.fullmatch(r"https://(?:[a-z0-9-]+\.)+weixin\.qq\.com/?", url):
        raise ValueError("微信服务地址无效")
    return url.rstrip("/")


def account(data):
    fields = ("bot_token", "ilink_user_id", "ilink_bot_id")
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) and data[key].strip() and data[key].isprintable()
        for key in fields
    ):
        raise ValueError("缺少微信本人绑定信息")
    return {**{key: data[key] for key in fields}, "baseurl": origin(data.get("baseurl") or ROOT_URL)}


def request(base_url, endpoint, *, body=None, params=None, token=None, timeout=15):
    """腾讯 iLink JSON 接口。禁止 HTTP 跳转、重发及回显平台错误原文。"""
    host = origin(base_url).removeprefix("https://")
    path = "/ilink/bot/" + endpoint
    if params:
        path += "?" + urlencode(params)
    headers = {"iLink-App-Id": "bot", "iLink-App-ClientVersion": str(3 << 16)}
    if body is not None:
        headers.update({"Content-Type": "application/json", "AuthorizationType": "ilink_bot_token",
                        "X-WECHAT-UIN": base64.b64encode(str(secrets.randbits(32)).encode()).decode()})
    if token:
        headers["Authorization"] = "Bearer " + token
        body = {**body, "base_info": {"channel_version": "3.0.0/pra-1", "bot_agent": "PersonalResearchAgent/1.0"}}
    try:
        conn = HTTPSConnection(host, timeout=timeout)
        try:
            if body is None:
                conn.request("GET", path, headers=headers)
            else:
                conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode(), headers)
            response = conn.getresponse()
            if response.status in (401, 403) and token:
                raise NeedBinding("微信登录已失效，请重新绑定")
            if response.status in (400, 404, 405, 413, 415, 422, 429):
                raise Rejected(f"微信请求被拒绝（HTTP {response.status}）")
            if response.status != 200:
                raise RuntimeError(f"微信请求异常（HTTP {response.status}）")
            raw = response.read(_MAX_BYTES + 1)
        finally:
            conn.close()
        if len(raw) > _MAX_BYTES:
            raise ValueError()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError()
        codes = (data.get("ret", 0), data.get("errcode", 0))
        if any(type(code) is not int for code in codes):
            raise ValueError()
        if -14 in codes:
            raise NeedBinding("微信登录已失效，请重新绑定")
        if endpoint == "sendmessage" and -2 in codes:
            raise NeedMessage("微信拒绝当前会话，请给 ClawBot 发送新消息")
        if any(codes):
            raise Rejected("微信 ClawBot 拒绝请求，请在微信中发送新消息并检查绑定")
        # 协议允许成功时省略 ret。未知结构不能当作已经受理。
        if endpoint == "sendmessage" and data and not {"ret", "errcode"}.intersection(data):
            raise ValueError()
        return data
    except TimeoutError:
        raise TimeoutError("微信连接超时") from None
    except (HTTPException, OSError, TypeError, ValueError, RecursionError):
        raise RuntimeError("微信连接或响应异常") from None


def plain_text(day, papers):
    validate_day(day)
    items = [f"{i}. {paper['title']}\n{paper['url']}"
             for i, paper in enumerate(public_papers(papers)[:2], 1)]
    return "\n\n".join([f"{day} 每日论文", *(items or ["暂无可推送的 arXiv 论文。"])])


def _read(path):
    if path.is_symlink() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("微信配置文件无效")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("微信配置格式无效")
    return data


def _identity(user):
    key = json.dumps([user["ilink_bot_id"], user["ilink_user_id"]]).encode()
    return hashlib.sha256(key).hexdigest()


def _dailybot(directory):
    # 只读取 DailyBot 本人绑定信息，不接管它的收件队列或更新游标。
    config = _read(directory / "config/personal.json")
    channel = config["channels"]["ilink"]
    folder = (directory / Path(config["data_dir"]).expanduser()).resolve() / "ilink"
    user = account(_read(folder / "account.json"))
    if channel["enabled"] is not True or channel["owner_id"] != user["ilink_user_id"]:
        raise ValueError("DailyBot 未启用本人 ClawBot 或账号不匹配")
    return user, folder / f"ilink-{_identity(user)}.json"


def bind(root, dailybot=None, *, replace=False):
    path = root / _FILE
    with locked(root):
        if path.exists() and not replace:
            raise ValueError("已有微信绑定。如要更换，请先停止研记，再使用 bind-wechat --replace")
    if dailybot:
        directory = dailybot.expanduser().resolve()
        try:
            user, _ = _dailybot(directory)
        except (ValueError, OSError, KeyError, TypeError, RecursionError):
            raise ValueError("请检查 DailyBot 目录、本人绑定及启用状态") from None
        settings = {"dailybot": str(directory), "identity": _identity(user)}
    else:
        from .wechat_login import pair
        settings = {"account": account(pair())}
    with locked(root):
        if path.exists() and not replace:
            raise ValueError("微信绑定已变更，请重新检查")
        atomic_write(path, json.dumps(settings))


def unbind(root):
    with locked(root):
        (root / _FILE).unlink(missing_ok=True)


def _update(session, data, owner):
    """仅保存游标和绑定者最近私聊的时间与上下文，丢弃消息正文。"""
    if not isinstance(data.get("msgs", []), list):
        raise Rejected("微信未返回有效的消息列表")
    cursor = data.get("get_updates_buf")
    if isinstance(cursor, str) and cursor:
        session["get_updates_buf"] = cursor
    for msg in data.get("msgs") or []:
        if (not isinstance(msg, dict) or msg.get("from_user_id") != owner or msg.get("group_id")
                or msg.get("message_type") != 1 or msg.get("message_state") == 1 or msg.get("delete_time_ms")):
            continue
        token, stamp = msg.get("context_token"), msg.get("create_time_ms")
        if (isinstance(token, str) and token and type(stamp) is int and 0 < stamp < 10**15
                and session.get("received", 0) <= stamp / 1000 <= time.time() + 60):
            if stamp / 1000 > session.get("received", 0):
                session.pop("blocked_context", None)
            session.update(context_token=token, received=stamp / 1000)


def configured(root):
    path = root / _FILE
    return path.exists() or path.is_symlink()


def load(root):
    return ClawBot(root) if configured(root) else None


class ClawBot:
    def __init__(self, root):
        self.path = root / _FILE
        self.shared = False
        self._identity = None
        try:
            settings = self._settings()
            self.shared = "dailybot" in settings
            self._identity = settings.get("identity") if self.shared else _identity(account(settings.get("account")))
        except (ValueError, NeedBinding):
            # 保留本地工作台的其他功能。配置损坏时也不能回退到其他微信通道。
            pass

    def _settings(self):
        try:
            return _read(self.path)
        except (OSError, TypeError, ValueError, RecursionError):
            raise NeedBinding("请检查微信绑定配置") from None

    def _session(self):
        settings = self._settings()
        try:
            if self.shared:
                user, source = _dailybot(Path(settings["dailybot"]))
                if settings["identity"] != self._identity:
                    raise ValueError()
                if source.exists():
                    # 游标也可能更新文件时间，只能据此排除确定过期的会话。
                    stamp = source.stat().st_mtime
                    session = {**_read(source), "received": stamp,
                               "blocked_context": settings.get("blocked_context")}
                else:
                    session = {}
            else:
                user, session = account(settings["account"]), settings
            if (_identity(user) != self._identity
                    or type(session.get("received", 0)) not in (int, float)
                    or not isinstance(session.get("context_token", ""), str)):
                raise ValueError()
            return user, session
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            raise NeedBinding("微信绑定已变更或不可用，请核对本人账号") from None

    @staticmethod
    def _fresh(session):
        token = session.get("context_token")
        return (bool(token) and -60 <= time.time() - session.get("received", 0) < _WINDOW
                and hashlib.sha256(token.encode()).hexdigest() != session.get("blocked_context"))

    def status(self):
        try:
            _, session = self._session()
        except NeedBinding:
            return "binding"
        return "ready" if self._fresh(session) else "waiting"

    def refresh(self):
        """独立绑定时才拉取会话。网络请求期间不占用本地工作区锁。"""
        if self.shared:
            return
        user, current = self._session()
        cursor = current.get("get_updates_buf", "")
        try:
            data = request(user["baseurl"], "getupdates", body={"get_updates_buf": cursor},
                           token=user["bot_token"], timeout=6)
        except TimeoutError:
            return
        except NeedBinding:
            raise
        except (OSError, RuntimeError):
            raise Rejected("获取微信会话失败，请稍后重试") from None
        with locked(self.path.parent):
            _, latest = self._session()
            if latest == current:
                _update(latest, data, user["ilink_user_id"])
                if latest != current:
                    atomic_write(self.path, json.dumps(latest))

    def send(self, day, papers):
        if not public_papers(papers):
            raise Rejected("暂无可推送的 arXiv 论文")
        try:
            text = plain_text(day, papers)
        except ValueError:
            raise Rejected("推送日期无效") from None
        user, session = self._session()
        if not self.shared and not self._fresh(session):
            self.refresh()
            user, session = self._session()
        if not self._fresh(session):
            raise NeedMessage("请先给微信 ClawBot 发一条私聊消息")
        message = {
            "from_user_id": "", "to_user_id": user["ilink_user_id"], "client_id": secrets.token_hex(16),
            "message_type": 2, "message_state": 2, "context_token": session["context_token"],
            "item_list": [{"type": 1, "text_item": {"text": text}}],
        }
        try:
            request(user["baseurl"], "sendmessage", body={"msg": message}, token=user["bot_token"])
        except NeedMessage:
            # 服务端拒绝这个上下文后，即使 DailyBot 更新了游标也不重发同一个请求。
            with locked(self.path.parent):
                _, current = self._session()
                if current.get("context_token") == message["context_token"]:
                    settings = self._settings()
                    settings["blocked_context"] = hashlib.sha256(message["context_token"].encode()).hexdigest()
                    atomic_write(self.path, json.dumps(settings))
            raise
