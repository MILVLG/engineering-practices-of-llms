"""用可复现的决策序列检查工具权限、补搜、引用和回退。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pra.agent import Agent
from pra.literature import remember
from pra.storage import history

DAY = "2026-05-18"
REQUEST = "请调研三维场景理解的论文"
ROUTE = {"intent": "recommend", "topic": "三维场景理解"}
PAPERS = {"tool": "arxiv", "query": "3D scene understanding"}
WEB = {"tool": "web", "query": "scene understanding"}
STOP = {"tool": "finish"}
HIT = {"id": "P1", "title": "3D Scene Understanding", "abstract": "Scene parsing.",
       "url": "https://arxiv.org/abs/2501.00001"}
PAGE = {"id": "W1", "title": "3D scene", "abstract": "3D scenes.",
        "url": "https://en.wikipedia.org/wiki/Example"}
PICK = {"ref": 1, "reason": "介绍三维场景理解", "question": "如何评测？"}


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = Mock()
        self.model.name = "local"
        self.cloud = Mock()
        self.cloud.name = "cloud"
        self.agent = Agent(self.root, self.model, cloud=self.cloud)
        self.papers = self.enterContext(patch("pra.papers.search_arxiv", return_value=[HIT]))
        self.web = self.enterContext(patch("pra.websearch.search_web", return_value=[PAGE]))

    def replies(self, *values):
        self.model.side_effect = [json.dumps(v) for v in values]

    def test_two_searches_merge_public_sources_and_enforce_budget(self):
        before = history(self.root)
        self.web.return_value = [HIT, PAGE, {**PAGE, "url": "javascript:bad"}]
        self.replies(ROUTE, PAPERS, WEB, {"findings": [{**PICK, "ref": 2}, PICK, PICK]})
        progress = []
        result = self.agent.handle("ask", DAY, REQUEST, progress=progress.append)
        self.papers.assert_called_once_with(PAPERS["query"])
        self.web.assert_called_once_with(WEB["query"])
        self.cloud.assert_not_called()
        self.assertEqual(json.loads(self.model.call_args_list[2].args[1])["已有标题"], [HIT["title"]])
        self.assertEqual([p["id"] for p in result["results"]], ["W1", "P1"])
        self.assertEqual(progress, result["trace"][:-1])
        self.assertEqual(self.agent.snapshot(DAY)["research"]["results"], result["results"])
        self.assertEqual(history(self.root), before)
        self.assertEqual(self.agent.snapshot(DAY)["notes"], [])

    def test_web_only_and_repeated_query(self):
        self.replies({"intent": "web", "topic": "三维场景理解"}, WEB,
                     {**WEB, "query": "SCENE  understanding"}, {"findings": [PICK]})
        result = self.agent.handle("ask", DAY, "查一下三维场景理解的百科资料")
        self.papers.assert_not_called()
        self.web.assert_called_once_with(WEB["query"])
        self.assertIn("跳过重复检索", result["trace"])
        self.assertEqual(result["results"][0]["url"], PAGE["url"])

    def test_failure_uses_cache_without_sending_it_to_cloud(self):
        remember(self.root, DAY, ROUTE["topic"], [HIT])
        self.replies(ROUTE, PAPERS, STOP)
        self.papers.side_effect = RuntimeError("arXiv HTTP 429")
        result = self.agent.handle("ask", DAY, REQUEST, mode="hybrid")
        self.assertIn("本地", result["answer"])
        self.assertIn("429", "".join(result["trace"]))
        self.assertEqual(result["results"], [HIT])
        self.cloud.assert_not_called()

    def test_invalid_citations_do_not_invent_sources(self):
        self.replies(ROUTE, PAPERS, STOP, {"findings": [{**PICK, "ref": 3}]})
        reply = self.agent.handle("ask", DAY, REQUEST)
        self.assertEqual(reply["results"], [])
        self.assertIsNone(self.agent.snapshot(DAY)["research"])

    def test_no_remote_call_on_unsafe_or_invalid_plan(self):
        for plans in ([STOP], [{"tool": "shell"}] * 2, [{**WEB, "query": "/Users/me/Desktop"}],
                      [{**PAPERS, "query": "sk-testabcdefghij"}]):
            with self.subTest(plans=plans):
                self.replies(ROUTE, *plans)
                self.agent.handle("ask", DAY, REQUEST, mode="hybrid")
        self.web.assert_not_called()
        self.papers.assert_not_called()
        self.cloud.assert_not_called()

    def test_local_text_wins_over_model_and_click(self):
        for prefix in ("不要联网，", "根据我的笔记，", "仅用本地资料，", "token=secret，", "alice@example.org，"):
            self.replies(ROUTE)
            result = self.agent.handle("ask", DAY, prefix + REQUEST, mode="hybrid")
            self.assertEqual(result["mode"], "offline")
        self.papers.assert_not_called()
        self.cloud.assert_not_called()

    def test_offline_server_cannot_be_overridden(self):
        agent = Agent(self.root, self.model, mode="offline", cloud=self.cloud)
        self.assertEqual(agent.snapshot(DAY)["cloud_model"], "")
        self.replies(ROUTE)
        agent.handle("ask", DAY, REQUEST, mode="hybrid")
        for action in ("fetch", "search"):
            with self.assertRaises(ValueError):
                agent.handle(action, DAY, "3D", mode="auto")
        self.papers.assert_not_called()
        self.cloud.assert_not_called()

    def test_manual_hybrid_search_cannot_expand_query(self):
        self.replies({"findings": [PICK]})
        self.cloud.side_effect = RuntimeError("offline")
        result = self.agent.handle("search", DAY, "3D", mode="hybrid")
        self.papers.assert_called_once_with("3D")
        self.web.assert_not_called()
        self.assertEqual(result["results"][0]["id"], "P1")
