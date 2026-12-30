"""PRA_LIVE=1 时启用真实模型验收。禁止本测试进程建立外部网络连接。"""
import json
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pra import BASE
from pra.agent import Agent
from pra.model import LocalModel

D1, D2 = "2026-05-18", "2026-05-19"


@unittest.skipUnless(os.getenv("PRA_LIVE") == "1", "需显式启用本地模型权重")
class LocalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LocalModel()
        cls.items = json.loads((BASE / "sample/inputs.json").read_text(encoding="utf-8"))
        offline = patch.object(socket.socket, "connect", side_effect=AssertionError("禁止网络连接"))
        offline.start()
        cls.addClassCleanup(offline.stop)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "lab"
        shutil.copytree(BASE / "sample", self.root)
        self.agent = Agent(self.root, self.model, mode="offline")

    def enter(self, index, day=None):
        item = self.items[index]
        return self.agent.handle("ask", day or item["date"], item["text"], note_id=item["id"])

    def test_course_note_after_scheduled_report(self):
        day = "2026-05-20"
        self.agent.handle("report", day)
        note = "帮我记一下，今天做了代号为松塔的温度采集实验，采样间隔设为 17 秒。明天要检查传感器的时间戳是否连续。"
        result = self.agent.handle("ask", day, note)
        self.assertEqual(result["intent"], "note")
        self.assertTrue(self.agent.snapshot(day)["report_stale"])
        report = self.agent.handle("report", day)["answer"]
        self.assertIn(result["note_id"], report)
        self.assertRegex(report, r"17\s*秒")
        self.assertIn("- [ ] 明天要检查传感器的时间戳是否连续", report)
        self.assertFalse(self.agent.snapshot(day)["report_stale"])

    def test_two_days(self):
        self.enter(0)
        self.assertEqual(self.agent.snapshot(D1)["notes"][0]["topic"], "三维视觉")
        self.assertIn("U01", self.enter(1)["answer"])
        self.assertEqual(self.enter(2)["intent"], "chat")
        self.assertEqual(len(self.agent.snapshot(D1)["notes"]), 1)
        picks = self.enter(3)["picks"]
        self.assertEqual({p["id"] for p in picks}, {"P101", "P102"})
        print("本机模型论文推荐推理", self.model.metrics)
        agent = Agent(self.root, self.model)
        for _ in range(2):
            report = agent.handle("report", D1)
            self.assertEqual(report["picks"], picks)
            self.assertIn("明天要做一次视角翻转测试", report["answer"])
        self.enter(4)
        second = agent.handle("report", D2)
        self.assertEqual([p["id"] for p in second["picks"]], ["P201"])
        self.assertIn("- [ ] 明天要在摘要里单独保留工具调用记录", second["answer"])
        self.assertEqual(agent.snapshot(D2)["notes"][0]["topic"], "大语言模型")
        self.assertIn("今日无新增笔记", agent.handle("report", "2026-05-20")["answer"])

    def test_different_question_same_pool(self):
        self.enter(4, D1)
        picks = self.agent.handle("recommend", D1)["picks"]
        self.assertEqual([p["id"] for p in picks], ["P104"])

    def test_topic_without_notes(self):
        result = self.agent.handle("ask", D1, "我想调研一下Spatial Intelligence相关的论文")
        self.assertEqual(result["intent"], "literature")
        self.assertEqual(result["topic"], "Spatial Intelligence")
        self.assertEqual(result["results"], [])
        self.assertIn("arXiv", result["answer"])

    def test_local_model_plans_and_checks_public_sources(self):
        papers = [
            {"id": "P1", "title": "Spatial Intelligence: A Survey", "abstract": "Survey of spatial reasoning.",
             "url": "https://example.org/survey"},
            {"id": "P2", "title": "Spatial Intelligence in Video", "abstract": "Spatial reasoning for video.",
             "url": "https://example.org/video"},
            {"id": "P3", "title": "Testing Spatial Intelligence", "abstract": "Benchmark of spatial abilities.",
             "url": "https://example.org/bench"},
        ]
        agent = Agent(self.root, self.model)
        with patch("pra.papers.search_arxiv", return_value=papers) as search:
            result = agent.handle("ask", D1, "我想调研一下Spatial Intelligence相关的论文")
        search.assert_called_once_with("Spatial Intelligence")
        self.assertTrue(result["results"])
        self.assertTrue(all(item["url"] in {p["url"] for p in papers} for item in result["results"]))

    def test_empty_pool(self):
        self.enter(0)
        (self.root / "papers" / f"{D1}.json").write_text("[]")
        result = self.agent.handle("report", D1)
        self.assertFalse(result["picks"])
        self.assertIn("视角翻转测试", result["answer"])
