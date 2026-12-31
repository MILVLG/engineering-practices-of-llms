"""本机临时 HTTP 模型，验证请求内容、协议边界和脱敏。"""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from pra.cloud import CloudModel

KEY = "test-api-key-031"
MODEL = "vendor/model-7b"


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls.append((self.path, self.headers, json.loads(body)))
        self.server.ready.wait(timeout=2)
        self.send_response(self.server.status, "secret-upstream-details")
        if self.server.status == 307:
            self.send_header("Location", "/forbidden")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        try:
            self.wfile.write(self.server.body)
        except (ConnectionResetError, BrokenPipeError):
            pass  # 超时或响应超出上限后客户端可能已关闭连接。


class CloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/provider/v1/"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.calls = []
        self.server.status = 200
        self.server.ready = threading.Event()
        self.server.ready.set()
        self.server.body = b""
        env = patch.dict(os.environ, PRA_CLOUD_BASE_URL=self.url, PRA_CLOUD_MODEL=MODEL, PRA_CLOUD_API_KEY=KEY)
        env.start()
        self.addCleanup(env.stop)

    def answer(self, content, **fields):
        choice = {"message": {"content": content, "reasoning_content": "不可展示的推理"}, **fields}
        self.server.body = json.dumps({"choices": [choice]}).encode()

    def test_explicit_config_and_transport(self):
        self.assertEqual(CloudModel.from_env().name, MODEL)
        for setting in ("PRA_CLOUD_BASE_URL", "PRA_CLOUD_MODEL", "PRA_CLOUD_API_KEY"):
            with self.subTest(setting=setting), patch.dict(os.environ, {setting: " "}):
                self.assertIsNone(CloudModel.from_env())
        for url in ("http://example.org", "http://localhost.evil.test", "https://user:pass@example.org",
                    "https://example.org/?key=x", "https://host#fragment", "ftp://a", "https://[", "https://host:bad"):
            with self.subTest(url=url), patch.dict(os.environ, PRA_CLOUD_BASE_URL=url):
                self.assertIsNone(CloudModel.from_env())
        with patch.dict(os.environ, PRA_CLOUD_BASE_URL="https://example.org/v1"):
            self.assertEqual(CloudModel.from_env().name, MODEL)
        self.assertFalse(self.server.calls)

    def test_route_token_and_payload(self):
        model = CloudModel.from_env()
        self.answer("  只返回答案。  ")
        self.assertEqual(model("请阅读。", "公开摘要", max_tokens=108), "只返回答案。")
        path, headers, data = self.server.calls[0]
        self.assertEqual(path, "/provider/v1/chat/completions")
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(data, {
            "model": MODEL, "stream": False, "max_tokens": 108,
            "messages": [{"role": "system", "content": "请阅读。"}, {"role": "user", "content": "公开摘要"}],
        })
        self.assertNotIn(KEY, repr(model))

    def test_content_blocks(self):
        self.answer([{"type": "text", "text": "一"}, {"type": "reasoning", "text": KEY},
                     {"type": "text", "text": "二"}])
        with patch.dict(os.environ, PRA_CLOUD_BASE_URL=self.url + "chat/completions"):
            self.assertEqual(CloudModel.from_env()("s", "u"), "一二")
        self.assertEqual(self.server.calls[0][0], "/provider/v1/chat/completions")

    def test_no_redirect_or_credential_disclosure(self):
        self.server.body = json.dumps({"error": KEY}).encode()
        for status in (307, 401, 429, 500):
            self.server.calls.clear()
            self.server.status = status
            with self.subTest(status=status), self.assertRaises(RuntimeError) as error:
                CloudModel.from_env()("secret", "private")
            self.assertEqual(len(self.server.calls), 1)
            self.assertIn(str(status), str(error.exception))
            for secret in ("secret-upstream-details", KEY, "private"):
                self.assertNotIn(secret, str(error.exception))

    def test_missing_invalid_or_truncated_response(self):
        model = CloudModel.from_env()
        for body in [KEY.encode(), b"null", b'{"choices":[]}', b'{"choices":[{}]}', b'{"choices":[null]}']:
            self.server.body = body
            with self.assertRaisesRegex(RuntimeError, "未返回有效"):
                model("s", "u")
        for content, finish in [(None, "stop"), ("   ", "stop"), ([], "stop"), ("truncated", "length")]:
            self.answer(content, finish_reason=finish)
            with self.assertRaisesRegex(RuntimeError, "未返回有效"):
                model("s", "u")

    def test_response_limit_and_timeout(self):
        model = CloudModel.from_env()
        self.answer("x" * 100)
        with patch("pra.cloud._MAX_BYTES", 80), self.assertRaisesRegex(RuntimeError, "过大"):
            model("s", "u")
        self.server.ready.clear()
        self.addCleanup(self.server.ready.set)
        with patch("pra.cloud._TIMEOUT", 0.1), self.assertRaisesRegex(RuntimeError, "超时"):
            model("s", "u")
