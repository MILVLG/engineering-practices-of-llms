"""通过实际 HTTP 请求验证检索图的端云边界，所有数据和服务均在本机。"""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from pra.agent import Agent
from pra.notes import append_note

DAY = "2026-05-18"
TOPIC = "Spatial Intelligence"
REQUEST = f"调研 {TOPIC} 论文，我下周要在启明星小组汇报。"
NOTE = "未发表实验代号 Orion-33"
PAPERS = [
    {"id": "2501.00001", "title": "Spatial Intelligence in Video", "abstract": "Video evaluation.",
     "url": "https://arxiv.org/abs/2501.00001"},
    {"id": "2501.00002", "title": "Spatial Intelligence for Robots", "abstract": "Robot navigation.",
     "url": "https://arxiv.org/abs/2501.00002"},
]
CLOUD = {"ref": 1, "reason": "建议先看视频评测", "question": "如何评估视频？"}
LOCAL = {"ref": 2, "reason": "本地优先选择导航研究", "question": "如何验证导航表现？"}


class Reviewer(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.server.calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        content = json.dumps({"findings": [self.server.finding]})
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = cls.enterClassContext(HTTPServer(("127.0.0.1", 0), Reviewer))
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.calls = []
        self.server.status = 200
        self.server.finding = CLOUD
        self.enterContext(patch.dict(
            os.environ, PRA_CLOUD_BASE_URL=f"http://127.0.0.1:{self.server.server_port}/v1",
            PRA_CLOUD_MODEL="test-reviewer", PRA_CLOUD_API_KEY="test-only",
        ))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = Mock()
        self.model.name = "mock-local"
        self.model.side_effect = [json.dumps(item) for item in (
            {"intent": "recommend", "topic": TOPIC}, {"tool": "arxiv", "query": TOPIC},
            {"tool": "finish"}, {"findings": [{**LOCAL, "id": "fake", "url": "https://fake.invalid"}]},
        )]
        self.agent = Agent(root, self.model, mode="auto")
        append_note(root, "三维视觉", DAY, "N01", NOTE)

    def research(self, **options):
        with patch("pra.papers.search_arxiv", return_value=PAPERS) as search:
            result = self.agent.handle("ask", DAY, REQUEST, **options)
        search.assert_called_once_with(TOPIC)
        self.assertEqual(self.model.call_count, 4)
        review = json.loads(self.model.call_args.args[1])
        self.assertEqual(review["本机需求"], REQUEST)
        expected = {k: PAPERS[1][k] for k in ("id", "title", "url")}
        expected.update(reason=LOCAL["reason"], question=LOCAL["question"])
        self.assertEqual(result["results"], [expected])
        self.assertEqual(self.agent.snapshot(DAY)["research"]["results"], [expected])
        return review, result["trace"]

    def test_cloud_sees_only_public_sources_and_local_model_decides(self):
        review, _ = self.research(mode="hybrid")
        self.assertEqual(len(self.server.calls), 1)
        request = self.server.calls[0]
        for private in ("启明星小组", NOTE):
            self.assertNotIn(private, json.dumps(request, ensure_ascii=False))
        self.assertEqual(json.loads(request["messages"][1]["content"]), {
            "检索词": [TOPIC],
            "资料": [{"ref": i, "title": p["title"], "abstract": p["abstract"]}
                   for i, p in enumerate(PAPERS, 1)],
        })
        self.assertEqual(review["待核对的编辑建议"], {"findings": [CLOUD]})

    def check_fallback(self):
        review, trace = self.research(mode="hybrid")
        self.assertEqual(len(self.server.calls), 1)
        self.assertNotIn("待核对的编辑建议", review)
        self.assertTrue(any("回退" in step for step in trace))

    def test_cloud_failure_falls_back_to_local(self):
        self.server.status = 503
        self.check_fallback()

    def test_unknown_source_falls_back_to_local(self):
        self.server.finding = {**CLOUD, "ref": 3}
        self.check_fallback()

    def test_auto_skips_cloud_even_with_credentials(self):
        review, _ = self.research()
        self.assertFalse(self.server.calls)
        self.assertNotIn("待核对的编辑建议", review)
