"""第三方全用替身，以真实临时工作区验收外发边界、联动及重启后的去重。"""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from pra.__main__ import main
from pra.agent import Agent
from pra.literature import remember
from pra.notes import append_note, search_notes
from pra.schedule import daily, scheduler
from pra.storage import history, save_history
from pra.wechat import Rejected

DAY = "2026-05-18"
OTHER = "2026-05-19"
SECRET = "下周组会的未公开实验"
NOTE = f"帮我记一下，{SECRET}"
PAPER = {"id": "2501.12345", "title": "Vision", "url": "https://arxiv.org/abs/2501.12345",
         "abstract": "Abstract.", "note_id": "N1", "reason": SECRET, "question": SECRET}
OTHER_PAPER = {**PAPER, "id": "2501.12346", "title": "Robotics", "url": "https://arxiv.org/abs/2501.12346"}


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = Mock()
        self.model.name = "mock"
        self.wx = Mock()
        self.fs = Mock()
        self.agent = Agent(self.root, self.model, wechat=self.wx, feishu=self.fs)
        self.enterContext(redirect_stdout(io.StringIO()))

    def note(self, text=NOTE, key="N1", mode="auto"):
        self.model.side_effect = ['{"intent":"note"}', '{"topic":"其他"}']
        return self.agent.handle("ask", DAY, text, note_id=key, mode=mode)

    def pool(self, day=DAY):
        (self.root / "papers" / f"{day}.json").write_text(json.dumps([PAPER, OTHER_PAPER]))

    def test_note_is_local_before_sync_and_only_its_own_fields_are_sent(self):
        def save(note):
            self.assertEqual(search_notes(self.root, day=DAY), [note])
        self.fs.upsert.side_effect = save
        self.assertIn("飞书已同步", self.note()["answer"])
        self.fs.upsert.assert_called_once_with({"id": "N1", "date": DAY, "topic": "其他", "text": NOTE})
        self.assertNotIn(SECRET, json.dumps(history(self.root), ensure_ascii=False))
        self.assertIn("1/1", self.agent.snapshot(DAY)["integrations"]["feishu_status"])
        self.wx.send.assert_not_called()

    def test_sync_failure_preserves_local_note_explicit_retry_scoped_by_day(self):
        self.fs.upsert.side_effect = RuntimeError("do-not-log-sensitive-data")
        answer = self.note()["answer"]
        self.assertIn("已保留", answer)
        self.assertNotIn("do-not-log", answer)
        self.assertEqual(search_notes(self.root)[0]["text"], NOTE)
        append_note(self.root, "其他", OTHER, "N2", "次日")
        self.fs.upsert.side_effect = None
        restarted = Agent(self.root, self.model, feishu=self.fs)
        self.assertIn("1 条", restarted.handle("sync-feishu", DAY)["answer"])
        self.assertEqual([c.args[0]["id"] for c in self.fs.upsert.call_args_list], ["N1", "N1"])
        self.assertIn("1/1", restarted.snapshot(DAY)["integrations"]["feishu_status"])

    def test_sensitive_or_offline_notes_are_not_auto_uploaded(self):
        self.note(mode="offline")
        self.note("此记录需要保密，不要同步到飞书", "N2")
        self.note("仅保存在本地，后天开会", "N3")
        self.note("API_KEY=private", "N4")
        self.fs.upsert.assert_not_called()
        self.assertEqual(len(search_notes(self.root)), 4)
        result = self.agent.handle("sync-feishu", DAY)
        self.assertIn("跳过 3 条", result["answer"])
        self.assertEqual(self.fs.upsert.call_args.args[0]["id"], "N1")

    def test_offline_blocks_outbound_operations_and_omits_scheduled_fetch(self):
        offline = Agent(self.root, self.model, mode="offline", wechat=self.wx, feishu=self.fs)
        for action in ("sync-feishu", "push-wechat"):
            for agent, mode in ((offline, "auto"), (self.agent, "offline"), (Agent(self.root), "auto")):
                with self.assertRaises(ValueError):
                    agent.handle(action, DAY, mode=mode)
        with patch("pra.agent.fetch_arxiv") as fetch:
            daily(offline, day=DAY)
            fetch.assert_not_called()
        self.fs.upsert.assert_not_called()
        self.wx.send.assert_not_called()

    def test_recommendations_preferred_over_search_and_pool_without_sending_private_text(self):
        self.pool()
        self.note()
        self.model.side_effect = [json.dumps({"picks": [PAPER]}), '{"summary":"学习","todos":[]}']
        remember(self.root, DAY, "三维", [OTHER_PAPER])
        self.agent.handle("report", DAY)
        self.wx.send.assert_not_called()
        daily_result = self.agent.snapshot(DAY)["integrations"]
        expected = [{"title": PAPER["title"], "url": PAPER["url"]}]
        self.assertEqual(daily_result["papers"], expected)
        self.assertNotIn(SECRET, str(daily_result))
        self.assertIn("已受理", self.agent.handle("push-wechat", DAY)["answer"])
        Agent(self.root, self.model, wechat=self.wx).handle("push-wechat", DAY)
        self.wx.send.assert_called_once_with(DAY, expected)
        self.assertTrue(self.agent.snapshot(DAY)["integrations"]["wechat_sent"])

    def test_scheduled_fetch_without_notes_and_dedup_across_days(self):
        job = scheduler(self.agent, "20:55", False).get_jobs()[0]
        self.assertEqual(self.agent.snapshot(DAY)["integrations"]["time"], "20:55")
        with patch("pra.agent.fetch_arxiv", side_effect=lambda root, day, cats: self.pool(day)) as fetch:
            for day in (DAY, DAY, OTHER):
                job.func(*job.args, day=day)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.wx.send.call_count, 1)
        self.assertEqual(len(self.wx.send.call_args.args[1]), 2)
        self.assertIn("今日无新增笔记", self.agent.snapshot(OTHER)["report"])
        self.model.assert_not_called()

    def test_search_fallback_and_timeout_requires_manual_retry(self):
        self.pool()
        remember(self.root, DAY, "主题", [OTHER_PAPER])
        self.wx.send.side_effect = RuntimeError("unknown")
        first = daily(self.agent, day=DAY)
        self.assertIn("结果未知", first["trace"][-1])
        self.assertEqual(self.wx.send.call_args.args[1][0]["title"], "Robotics")
        daily(self.agent, day=DAY)
        self.wx.send.assert_called_once()
        self.wx.send.side_effect = None
        self.assertIn("已受理", self.agent.handle("push-wechat", DAY)["answer"])
        self.assertTrue(self.agent.snapshot(DAY)["report"])

    def test_rejected_and_in_flight_do_not_lose_local_state(self):
        self.pool()
        second = Agent(self.root, self.model, wechat=self.wx)

        def submit(*_):
            reply = second.handle("push-wechat", DAY)
            self.assertIn("正在提交", reply["answer"])
            state = history(self.root)
            state["read_ids"].append("N42")
            save_history(self.root, state)
            raise Rejected("secret-in-provider-reply")
        self.wx.send.side_effect = submit
        reply = self.agent.handle("push-wechat", DAY)
        self.assertIn("拒绝", reply["answer"])
        self.assertNotIn("secret", str(reply))
        self.assertEqual(history(self.root)["read_ids"], ["N42"])
        self.wx.send.assert_called_once()

    def test_no_valid_public_link_no_message(self):
        remember(self.root, DAY, "主题", [{**PAPER, "url": "https://example.org/a"}])
        self.assertIn("未发送", self.agent.handle("push-wechat", DAY)["answer"])
        self.wx.send.assert_not_called()

    def test_cli_wiring_preview_and_real_action_with_mocked_transport(self):
        self.pool()
        command = ["research", "--workspace", str(self.root), "push-wechat", "--date", DAY]
        with patch.dict(os.environ, {"PRA_WECHAT_SENDKEY": "SCTtestonly"}, clear=True), \
                patch("pra.wechat.WeChatPush.send") as send:
            with patch("sys.argv", [*command, "--dry-run"]):
                main()
            send.assert_not_called()
            self.assertNotIn("wechat", history(self.root))
            with patch("sys.argv", command):
                main()
            send.assert_called_once()
