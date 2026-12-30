"""可选的 Chat Completions 客户端。只有服务进程能设置端点和密钥。"""

import json
import os
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

_TIMEOUT = 20
_MAX_BYTES = 1024 * 1024


def _content(raw: bytes) -> str:
    """只返回最终回答，忽略推理过程、工具调用和其他元数据。"""
    choice = json.loads(raw)["choices"][0]
    if choice.get("finish_reason") in {"length", "content_filter", "tool_calls", "function_call"}:
        raise ValueError
    content = choice["message"]["content"]
    # 部分兼容服务使用多个文本块。只读取明确标记为 text 的内容。
    if isinstance(content, list):
        content = "".join(item["text"] for item in content if item.get("type") == "text")
    if not isinstance(content, str) or not content.strip():
        raise ValueError
    return content.strip()


class CloudModel:
    def __init__(self, base_url: str, model: str, key: str):
        url = urlsplit(base_url)
        host = url.hostname
        if (not host or url.username is not None or url.query or url.fragment
                or url.port == 0 or "\\" in base_url or any(c.isspace() for c in base_url)):
            raise ValueError("云端地址无效")
        if url.scheme == "https":
            self._connection = HTTPSConnection
        elif url.scheme == "http" and host in {"127.0.0.1", "::1", "localhost"}:
            # 仅供本机服务与集成测试使用，避免 localhost 受本地解析配置影响。
            self._connection = HTTPConnection
            host = "127.0.0.1" if host == "localhost" else host
        else:
            raise ValueError("云端地址需要 HTTPS")
        if (not key or not key.isascii() or not key.isprintable() or " " in key
                or not model or not model.isprintable() or key in model):
            raise ValueError("云端模型配置无效")
        self.name = model
        self._key = key
        self._host, self._port = host, url.port
        path = url.path.rstrip("/")
        self._path = path if path.endswith("/chat/completions") else path + "/chat/completions"

    @classmethod
    def from_env(cls) -> "CloudModel | None":
        url = os.getenv("PRA_CLOUD_BASE_URL", "").strip()
        model = os.getenv("PRA_CLOUD_MODEL", "").strip()
        key = os.getenv("PRA_CLOUD_API_KEY", "").strip()
        try:
            return cls(url, model, key)
        except ValueError:
            return None

    def __call__(self, system: str, user: str, max_tokens: int = 384) -> str:
        payload = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        # 用独立连接直连配置的主机。http.client 不跟随重定向，也不会把密钥转发给新地址。
        try:
            conn = self._connection(self._host, self._port, timeout=_TIMEOUT)
            try:
                conn.request("POST", self._path, json.dumps(payload, ensure_ascii=False).encode(), headers)
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"云端请求失败（HTTP {response.status}）")
                raw = response.read(_MAX_BYTES + 1)
            finally:
                conn.close()
        except TimeoutError:
            raise RuntimeError("云端请求超时") from None
        except (OSError, HTTPException, ValueError):
            raise RuntimeError("云端连接失败") from None
        if len(raw) > _MAX_BYTES:
            raise RuntimeError("云端响应过大")
        try:
            return _content(raw)
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, RecursionError):
            # 不向 UI 或日志回显服务商的响应、请求正文或任何敏感信息。
            raise RuntimeError("云端未返回有效的完整回答") from None
