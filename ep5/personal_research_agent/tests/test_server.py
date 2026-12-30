"""只连接临时本机端口，模型和工作区均由测试替身隔离。"""

import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock, patch
from uuid import uuid4

from pra.model import ModelNotInstalledError
from pra.server import make_server

DAY = "2026-05-18"
ACTION = {"action": "ask", "date": DAY, "text": "记录一条笔记"}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = Mock()
        cls.server = make_server(cls.agent, port=0)
        cls.address = cls.server.server_address
        cls.origin = f"http://{cls.address[0]}:{cls.address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.agent.reset_mock(side_effect=True)
        logging = patch("pra.server._Handler.log_message")
        logging.start()
        self.addCleanup(logging.stop)

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection(*self.address, timeout=4)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            data = response.read()
            if response.headers.get_content_type() == "application/json":
                data = json.loads(data)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
            return response.status, data
        finally:
            conn.close()

    def post(self, body, path="/api/action", **override):
        headers = {"Origin": self.origin, "X-PRA": "1", "Content-Type": "application/json"}
        headers.update(override)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self.request("POST", path, data, {k: v for k, v in headers.items() if v is not None})

    def test_static_and_local_only(self):
        self.assertEqual(self.address[0], "127.0.0.1")
        for path in ("/?date=" + DAY, "/style.css", "/app.js", "/favicon.ico", "/integrations.txt"):
            status, data = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertTrue(data)
        for path in ("/../server.py", "/state.json", "/api/action", "/%2e%2e/storage.py"):
            self.assertEqual(self.request("GET", path)[0], 404)
        self.assertEqual(self.post(ACTION, "/")[0], 404)

    def test_snapshot_and_action(self):
        self.agent.snapshot.return_value = {"date": DAY, "notes": []}
        self.assertEqual(self.request("GET", "/api/day?date=" + DAY),
                         (200, self.agent.snapshot.return_value))
        self.agent.snapshot.assert_called_once_with(DAY)
        self.agent.handle.return_value = {"answer": "已记录", "trace": ["归档"], "private": "secret"}
        self.assertEqual(self.post(ACTION), (200, {"answer": "已记录", "trace": ["归档"]}))
        self.agent.handle.assert_called_once_with("ask", DAY, ACTION["text"])

    def test_research_response_preserves_cards_not_prompt_data(self):
        self.agent.handle.return_value = {
            "topic": "Spatial Intelligence", "results": [{"id": "2412.14171"}],
            "trace": [], "answer": "找到一篇", "private": "private",
        }
        status, data = self.post(ACTION | {"action": "search", "text": "Spatial Intelligence"})
        self.assertEqual(status, 200)
        self.assertEqual(data["results"][0]["id"], "2412.14171")
        self.assertNotIn("private", data)

    def test_mode_and_progress_are_request_scoped(self):
        key = str(uuid4())
        url = "/api/progress?id=" + key
        observed = []

        def on_run(*args, mode, progress):
            progress("已调用 arXiv")
            observed.append((mode, self.request("GET", url)))
            return {"answer": "done", "trace": []}

        self.agent.handle.side_effect = on_run
        status, _ = self.post(ACTION | {"mode": "hybrid", "request_id": key})
        self.assertEqual(status, 200)
        self.assertEqual(observed[0][0], "hybrid")
        self.assertEqual(observed[0][1][1]["steps"][-1], "已调用 arXiv")
        self.assertNotIn(ACTION["text"], str(observed))
        self.assertEqual(self.request("GET", url), (200, {"steps": []}))
        self.assertEqual(self.request("GET", url, headers={"Origin": "https://evil.invalid"})[0], 403)
        self.assertEqual(self.request("GET", "/api/progress?id=bad")[0], 400)
        for args in ({"request_id": "x"}, {"mode": "remote"}, {"mode": []}, {"request_id": 4}):
            self.assertEqual(self.post(ACTION | args)[0], 400)

    def test_external_actions_require_an_explicit_online_request(self):
        for action in ("push-wechat", "sync-feishu"):
            request = {"action": action, "date": DAY}
            for invalid in (request, request | {"mode": "offline"}, request | {"mode": "auto", "text": "x"}):
                self.assertEqual(self.post(invalid)[0], 400)
            self.assertEqual(self.post(request | {"mode": "auto"}, Origin="https://other.invalid")[0], 403)
            self.agent.handle.return_value = {"answer": "完成", "trace": [], "token": "private"}
            status, data = self.post(request | {"mode": "auto"})
            self.assertEqual(status, 200)
            self.assertNotIn("token", data)
            self.agent.handle.assert_called_once_with(action, DAY, "", mode="auto")
            self.agent.reset_mock()

    def test_feishu_ad_hoc_read_cannot_set_a_write_destination(self):
        url = "https://example.feishu.cn/docx/Private"
        body = {"date": DAY, "action": "read-feishu", "feishu_target": url, "text": "有哪些结论？"}
        for invalid in (body, body | {"mode": "offline"}, body | {"mode": "auto", "feishu_target": []},
                        body | {"mode": "auto", "action": "sync-feishu", "text": ""},
                        body | {"mode": "auto", "action": "ask"}):
            self.assertEqual(self.post(invalid)[0], 400)
        self.agent.handle.assert_not_called()
        self.agent.handle.return_value = {"answer": "内容", "transient": True, "token": "do-not-expose"}
        self.assertEqual(self.post(body | {"mode": "hybrid"}), (200, {"answer": "内容", "transient": True}))
        self.agent.handle.assert_called_once_with("read-feishu", DAY, "有哪些结论？", mode="hybrid", feishu_target=url)
        self.agent.reset_mock()
        self.assertEqual(self.post({"date": DAY, "action": "sync-feishu", "mode": "auto",
                                    "feishu_target": "wiki"})[0], 200)
        self.agent.handle.assert_called_once_with("sync-feishu", DAY, "", mode="auto", feishu_target="wiki")

    def test_invalid_origin_and_content(self):
        self.assertEqual(self.request("GET", "/api/day?date=" + DAY, headers={"Host": "evil.invalid"})[0], 403)
        for headers in ({"Origin": None}, {"Origin": "https://evil.invalid"}, {"X-PRA": None},
                        {"Host": "evil.invalid"}, {"X-PRA": "0"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.post(ACTION, **headers)[0], 403)
        self.assertEqual(self.post(ACTION, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post(b"x" * 32000)[0], 413)
        self.agent.handle.assert_not_called()
        self.agent.snapshot.assert_not_called()

    def test_invalid_args(self):
        for data in ([], b"{", {}, ACTION | {"date": "../../etc"}, ACTION | {"text": " "},
                     ACTION | {"text": "X" * 4001}, ACTION | {"action": "shell"}):
            self.assertEqual(self.post(data)[0], 400)
        for suffix in ("", "?date=2026-02-31", f"?date={DAY}&date={DAY}"):
            self.assertEqual(self.request("GET", "/api/day" + suffix)[0], 400)
        self.agent.handle.assert_not_called()
        self.agent.snapshot.assert_not_called()

    def test_stale_tab_cannot_write_to_another_workspace(self):
        self.agent.workspace_id = "new"
        status, data = self.post(ACTION | {"workspace_id": "old"})
        self.assertEqual(status, 409)
        self.assertIn("工作区已切换", data["error"])
        self.agent.handle.assert_not_called()

    def test_errors(self):
        self.agent.handle.side_effect = ValueError("请选择有效主题")
        self.assertEqual(self.post(ACTION), (400, {"error": "请选择有效主题"}))
        self.agent.handle.side_effect = ModelNotInstalledError("请运行 setup")
        self.assertEqual(self.post(ACTION), (400, {"error": "请运行 setup"}))
        for error in (OSError("/path/private"), FileNotFoundError("private"), KeyError("private")):
            self.agent.handle.side_effect = error
            status, data = self.post(ACTION)
            self.assertEqual(status, 500)
            self.assertNotIn("private", data["error"])
