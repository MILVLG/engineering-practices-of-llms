"""仅供本机浏览器访问。网页和命令行共用同一个 Agent。"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
from uuid import UUID

from .autonomy import MODES
from .feishu_resources import LABELS
from .integrations import ACTIONS as EXTERNAL_ACTIONS
from .model import ModelNotInstalledError
from .storage import validate_day

WEB = Path(__file__).with_name("web")
GUIDE = WEB.parent.parent / "docs" / "微信与飞书.md"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/favicon.ico": ("favicon.svg", "image/svg+xml"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
ACTIONS = {"ask", "recommend", "report", "read", "fetch", "search"} | EXTERNAL_ACTIONS
MAX_BODY = 24 * 1024  # 允许 4000 字中文经 JSON 转义后的常见大小


def _valid_id(value):
    try:
        return isinstance(value, str) and len(value) == 36 and str(UUID(value, version=4)) == value
    except ValueError:
        return False


class _Progress:
    """只保留正在处理的请求。POST 结束或异常后立即释放。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}

    def begin(self, key):
        with self._lock:
            if key in self._jobs or len(self._jobs) >= 64:
                raise ValueError("请求重复或工作台繁忙，请稍后再试")
            self._jobs[key] = ["已收到请求，本机正在处理"]

        def publish(step):
            with self._lock:
                self._jobs[key].append(step)

        return publish

    def steps(self, key):
        with self._lock:
            return list(self._jobs.get(key, []))

    def end(self, key):
        with self._lock:
            self._jobs.pop(key, None)


class _Handler(BaseHTTPRequestHandler):
    timeout = 10  # 只限制套接字读写，不限制本机模型的生成耗时

    def log_request(self, *args, **kwargs):
        if not self.path.startswith("/api/progress?"):
            super().log_request(*args, **kwargs)

    def _respond(self, code, data, mime="application/json"):
        payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def _error(self, code, message):
        self._respond(code, {"error": message})

    def _authorize(self, post=False):
        # 即使外部域名被解析到本机，也不能通过该域名读取用户笔记。
        host = f"127.0.0.1:{self.server.server_port}"
        origins = self.headers.get_all("Origin")
        if self.headers.get_all("Host") != [host] or (
            (post or origins) and origins != [f"http://{host}"]
        ):
            self._error(403, "请从本机工作台访问")
            return False
        return True

    def do_GET(self):
        if not self._authorize():
            return
        path, _, query = self.path.partition("?")
        if path in ASSETS or path == "/integrations.txt":
            if path == "/integrations.txt":
                asset, mime = GUIDE, "text/plain"
            else:
                name, mime = ASSETS[path]
                asset = WEB / name
            if not asset.is_file() or asset.is_symlink() or asset.parent.is_symlink():
                return self._error(404, "页面资源不可用")
            return self._respond(200, asset.read_bytes(), mime)
        params = parse_qs(query, keep_blank_values=True)
        if path == "/api/progress":
            if set(params) != {"id"} or len(params["id"]) != 1 or not _valid_id(params["id"][0]):
                return self._error(400, "请求编号无效")
            return self._respond(200, {"steps": self.server.progress.steps(params["id"][0])})
        if path != "/api/day":
            return self._error(404, "未找到资源")
        if set(params) != {"date"} or len(params["date"]) != 1:
            return self._error(400, "请提供一个工作日期")
        self._run(params["date"][0])

    def do_POST(self):
        if not self._authorize(post=True):
            return
        if self.path != "/api/action":
            return self._error(404, "未找到操作")
        if self.headers.get_all("X-PRA") != ["1"]:
            return self._error(403, "请求缺少工作台标记")
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "请使用 JSON 请求")
        sizes = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(sizes) != 1 or
                len(sizes[0]) > 10 or not sizes[0].isascii() or not sizes[0].isdigit()):
            return self._error(400, "请求长度无效")
        size = int(sizes[0])
        if size > MAX_BODY:
            return self._error(413, "请求内容过长")
        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError):
            return self._error(400, "JSON 格式不正确")
        if not isinstance(data, dict):
            return self._error(400, "请求需要一个 JSON 对象")
        if "workspace_id" in data and data["workspace_id"] != self.server.agent.workspace_id:
            return self._error(409, "工作区已切换，请刷新页面，确认当前工作区后再操作。")
        action = data.get("action")
        text = data.get("text", "")
        if not isinstance(action, str) or action not in ACTIONS:
            return self._error(400, "不支持该操作")
        if not isinstance(text, str) or len(text) > 4000 or (action in {"ask", "read", "search"} and not text.strip()):
            return self._error(400, "请输入 1 至 4000 字的内容")
        if "mode" in data and data["mode"] not in MODES:
            return self._error(400, "无效的运行模式")
        if action in EXTERNAL_ACTIONS and (data.get("mode") not in ("auto", "hybrid")
                                            or (text and action != "read-feishu")):
            return self._error(400, "请确认联网模式及工作日期，外部写入不能指定正文")
        target = data.get("feishu_target", "")
        if (not isinstance(target, str) or len(target) > 2048
                or (target and action not in {"read-feishu", "sync-feishu"})
                or (target and action == "sync-feishu" and target not in LABELS)):
            return self._error(400, "飞书目标无效，写入仅允许使用已配置的目标")
        if "request_id" in data and not _valid_id(data["request_id"]):
            return self._error(400, "请求编号无效")
        self._run(data.get("date"), action, text, data.get("mode"), data.get("request_id"), target)

    def _run(self, day, action=None, text="", mode=None, request_id=None, target=""):
        try:
            validate_day(day)
        except ValueError:
            return self._error(400, "请使用有效日期 YYYY-MM-DD")
        try:
            if action is None:
                result = self.server.agent.snapshot(day)
            else:
                options = {} if mode is None else {"mode": mode}
                if target:
                    options["feishu_target"] = target
                if request_id:
                    options["progress"] = self.server.progress.begin(request_id)
                try:
                    response = self.server.agent.handle(action, day, text, **options)
                finally:
                    if request_id:
                        self.server.progress.end(request_id)
                result = {key: response[key] for key in ("answer", "trace", "topic", "results", "transient")
                          if key in response}
        except (ValueError, RuntimeError, ModelNotInstalledError) as exc:
            return self._error(400, str(exc))
        except OSError:
            return self._error(500, "无法读写工作区，请检查文件权限和剩余空间")
        except Exception:  # noqa: BLE001 — 不将内部异常或本地文件路径返回给浏览器
            return self._error(500, "本机处理异常，请检查服务和模型配置")
        self._respond(200, result)


def make_server(agent, port: int = 8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.agent = agent
    server.progress = _Progress()
    return server
