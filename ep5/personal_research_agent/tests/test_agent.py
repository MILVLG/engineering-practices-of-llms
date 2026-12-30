"""在临时工作区验证 LangGraph 路由、模型输出校验、磁盘状态和定时触发。"""
import json
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from pra import BASE
from pra.agent import Agent
from pra.notes import append_note
from pra.schedule import daily, scheduler
from pra.storage import history

DAY = "2026-05-18"
PICK = {"id": "P101", "note_id": "U01", "reason": "对比位置关系", "question": "如何确定参照物？"}
SUMMARY = {"summary": "左右视角", "todos": ["明天测试", "虚构的计划"]}


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "lab"
        shutil.copytree(BASE / "sample", self.root)
        self.model = Mock()
        self.model.name = "offline"
        self.agent = Agent(self.root, self.model)

    def replies(self, *values):
        self.model.side_effect = [json.dumps(v, ensure_ascii=False) for v in values]

    def note(self):
        append_note(self.root, "三维视觉", DAY, "U01", "位置关系随视角变化。明天测试。")

    def test_same_workspace_name_does_not_share_browser_replies(self):
        current = self.agent.snapshot(DAY)
        restarted = Agent(self.root, self.model).snapshot(DAY)
        other = Agent(self.root.parent / "another" / self.root.name, self.model).snapshot(DAY)
        self.assertEqual(current["workspace"], other["workspace"])
        self.assertEqual(current["workspace_id"], restarted["workspace_id"])
        self.assertNotEqual(current["workspace_id"], other["workspace_id"])
        self.assertNotIn(str(self.root), json.dumps(current))

    def test_no_notes_no_model(self):
        result = self.agent.handle("report", DAY)
        self.assertIn("今日无新增笔记", result["answer"])
        self.model.assert_not_called()
        self.assertEqual(self.agent.snapshot(DAY)["report"].strip(), result["answer"])
        self.assertFalse(self.agent.snapshot(DAY)["report_stale"])

    def test_late_notes_and_reading_invalidate_only_their_day(self):
        self.agent.handle("report", DAY)
        other = "2026-05-19"
        self.agent.handle("report", other)
        self.note()
        restarted = Agent(self.root, self.model)
        self.assertTrue(restarted.snapshot(DAY)["report_stale"])
        self.assertFalse(restarted.snapshot(other)["report_stale"])
        self.model.assert_not_called()
        self.replies({"picks": [PICK, {**PICK, "id": "P102"}]}, SUMMARY, SUMMARY)
        initial = restarted.handle("report", DAY)["answer"]
        self.assertIn("左右视角", initial)
        self.assertNotIn("已读论文", initial)
        self.assertFalse(restarted.snapshot(DAY)["report_stale"])
        restarted.handle("read", DAY, "P101")
        self.assertTrue(restarted.snapshot(DAY)["report_stale"])
        updated = restarted.handle("report", DAY)["answer"]
        read, pending = updated.split("## 值得读的论文")
        self.assertIn("## 已读论文", read)
        self.assertIn("P101", read)
        self.assertNotIn("P101", pending)
        self.assertIn("P102", pending)
        self.assertFalse(restarted.snapshot(DAY)["report_stale"])
        self.assertFalse(restarted.snapshot(other)["report_stale"])

    def test_legacy_report_and_edited_note_need_refresh(self):
        path = self.root / "reports" / f"{DAY}.md"
        path.write_text("今日无新增笔记。", encoding="utf-8")
        self.note()
        self.assertTrue(self.agent.snapshot(DAY)["report_stale"])
        self.replies({"picks": []}, SUMMARY)
        self.agent.handle("report", DAY)
        self.assertFalse(self.agent.snapshot(DAY)["report_stale"])
        note = self.root / "notes" / "三维视觉.md"
        note.write_text(note.read_text(encoding="utf-8").replace("明天测试", "周一测试"), encoding="utf-8")
        self.assertTrue(self.agent.snapshot(DAY)["report_stale"])

    def test_safe_routing_and_unsupported_citations(self):
        self.replies({"intent": "note"}, {"topic": "../../escape"}, {"intent": "query"},
                     {"ids": ["missing"], "answer": "虚假结论"})
        self.agent.handle("ask", DAY, "帮我记下天气晴朗。", note_id="X")
        self.assertEqual(self.agent.snapshot(DAY)["notes"][0]["topic"], "其他")
        result = self.agent.handle("ask", DAY, "我的笔记里天气如何？")
        self.assertNotIn("虚假结论", result["answer"])

    def test_invalid_decisions_do_not_mutate_data(self):
        self.model.side_effect = ['{"intent":"fetch"}', '{"intent":"execute"}']
        with self.assertRaises(ValueError):
            self.agent.handle("ask", DAY, "test")
        self.assertEqual(self.agent.snapshot(DAY)["notes"], [])
        self.assertEqual(self.model.call_count, 2)

    def test_forged_source_is_dropped_and_retries_work(self):
        self.note()
        invalid = [{**PICK, "id": "P100"}, {**PICK, "note_id": "N02"}]
        self.replies({"picks": invalid}, {"picks": [{**PICK, "title": "假标题"}, PICK]})
        self.assertFalse(self.agent.handle("recommend", DAY)["picks"])
        result = self.agent.handle("recommend", DAY)
        self.assertEqual(len(result["picks"]), 1)
        self.assertIn("Which Red Chair", result["answer"])
        self.assertNotIn("假标题", result["answer"])

    def test_restart_cache_preserves_picks_and_includes_later_notes(self):
        self.note()
        self.replies({"picks": [PICK]}, SUMMARY, {"summary": "第二条记录", "todos": []})
        first = self.agent.handle("recommend", DAY)
        self.agent.handle("read", DAY, "P101")
        append_note(self.root, "其他", DAY, "U11", "后来新增的记录。")
        report = Agent(self.root, self.model).handle("report", DAY)
        self.assertEqual(first["picks"], report["picks"])
        self.assertIn("第二条记录", report["answer"])
        self.assertIn("## 已读论文", report["answer"])
        self.assertNotIn("暂无合适的新论文", report["answer"])
        self.assertIn("- [ ] 明天测试", report["answer"])
        self.assertNotIn("虚构的计划", report["answer"])
        self.assertEqual(history(self.root)["recommended_ids"], ["P101"])
        self.assertIn("P101", self.agent.snapshot(DAY)["read_ids"])
        with self.assertRaises(ValueError):
            self.agent.handle("read", DAY, "P999")

    def test_explicit_topic_bypasses_notes_and_reuses_online_results(self):
        query = "我想调研一下Spatial Intelligence相关的论文"
        topic = {"intent": "recommend", "topic": "Spatial Intelligence"}
        self.replies(topic, topic)
        before = history(self.root)
        paper = {"id": "2412.14171", "title": "Thinking in Space", "url": "https://arxiv.org/abs/2412.14171",
                 "abstract": "A visual spatial intelligence benchmark."}
        with patch("pra.papers.search_arxiv", return_value=[paper]) as online:
            reply = self.agent.handle("ask", DAY, query, mode="offline")
            self.assertEqual(reply["intent"], "literature")
            self.assertEqual(reply["results"], [])
            self.assertIn("arXiv", reply["answer"])
            online.assert_not_called()
            match = self.agent.handle("search", DAY, reply["topic"])
            online.assert_called_once_with("Spatial Intelligence")
            restarted = Agent(self.root, self.model)
            result = restarted.handle("ask", DAY, query, mode="offline")
            self.assertEqual(result["results"], match["results"])
            self.assertEqual(restarted.snapshot(DAY)["research"]["results"][0]["url"], paper["url"])
            self.assertIsNone(restarted.snapshot("2026-05-19")["research"])
        self.assertEqual(history(self.root), before)
        self.assertEqual(self.agent.snapshot(DAY)["notes"], [])

    def test_topic_uses_existing_pool_with_no_notes_and_no_network(self):
        self.replies({"intent": "recommend", "topic": "red chair"})
        with patch("pra.papers.search_arxiv") as search:
            result = self.agent.handle("ask", DAY, "调研 red chair 的论文", mode="offline")
            self.assertEqual([x["id"] for x in result["results"]], ["P101"])
            search.assert_not_called()
        self.assertFalse(self.agent.snapshot(DAY)["picks"])

    def test_timer_uses_same_workflow_and_handles_fetch_failure(self):
        job = scheduler(self.agent, "21:00", False).get_jobs()[0]
        start = datetime.fromisoformat(DAY + "T20:59").astimezone()
        fire = job.trigger.get_next_fire_time(None, start)
        self.assertEqual(fire.strftime("%H:%M"), "21:00")
        self.assertIs(job.func, daily)
        with patch("pra.agent.fetch_arxiv", side_effect=RuntimeError("offline")), \
                self.assertLogs("pra.schedule", level="WARNING"):
            daily(self.agent, True, day="2026-05-21")
        self.assertIn("今日无新增笔记", self.agent.snapshot("2026-05-21")["report"])
        with self.assertRaises(ValueError):
            scheduler(self.agent, "27:00", False)

    def test_default_workflow_never_fetches(self):
        with patch("pra.agent.fetch_arxiv") as fetch:
            daily(self.agent, day="2026-05-22")
            fetch.assert_not_called()
        with self.assertRaises(ValueError):
            self.agent.snapshot("../test")
        with self.assertRaises(ValueError):
            Agent(BASE / "sample", self.model)
