"""从 CLI 和工作流验证读写边界，不访问真实飞书账号。"""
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
from pra.feishu import FeishuNotes
from pra.notes import append_note, search_notes
from pra.storage import history

DAY = "2026-12-21"
REMOTE = "仅在飞书出现的实验编号为 XYZ123。"
URL = "https://example.feishu.cn/docx/PrivateDocument?from=share"
SETTINGS = {"user_token": "private-access-token", "docx": URL,
            "wiki": "PrivateNode", "base": "https://example.feishu.cn/base/PrivateBase?table=TestTable"}


class FeishuWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "lab"
        self.net = self.enterContext(patch("pra.feishu.HTTPSConnection", side_effect=AssertionError("禁止真实请求")))
        self.cloud = Mock(name="cloud")
        self.model = Mock(name="model")
        self.model.name = "model"
        self.client = FeishuNotes(**SETTINGS)
        self.api = self.enterContext(patch.object(self.client, "_call", return_value={"content": REMOTE}))
        self.agent = Agent(self.root, self.model, feishu=self.client, mode="hybrid", cloud=self.cloud)

    def test_read_and_ask_bypass_public_search_even_in_hybrid(self):
        before = history(self.root)
        response = self.agent.handle("read-feishu", DAY, feishu_target=URL)
        self.assertTrue(response["transient"])
        self.assertIn(REMOTE, response["answer"])
        self.model.assert_not_called()
        self.model.return_value = json.dumps({"answer": "XYZ123", "ids": ["F1"]})
        for prompt in ("请读取飞书云文档，这次的实验编号是什么？", URL + " 这次的实验编号是什么？"):
            reply = self.agent.handle("ask", DAY, prompt)
            self.assertTrue(reply["transient"])
            self.assertIn("〔F1〕", reply["answer"])
            self.assertIn("XYZ123", reply["answer"])
            self.assertNotIn("PrivateDocument", str(self.model.call_args))
            self.assertNotIn("private-access-token", str(self.model.call_args))
        self.assertEqual(self.model.call_count, 2)
        self.cloud.assert_not_called()
        self.assertEqual(self.api.call_count, 3)
        for call in self.api.call_args_list:
            self.assertEqual(call.args, ("GET", "/open-apis/docx/v1/documents/PrivateDocument/raw_content"))
        self.assertEqual(history(self.root), before)
        self.assertEqual(search_notes(self.root), [])
        self.assertNotIn(REMOTE, str(self.agent.snapshot(DAY)))

    def test_auth_without_fixed_target_allows_read_only(self):
        client = FeishuNotes(user_token="u-testing")
        agent = Agent(self.root, feishu=client)
        with patch.object(client, "_call", return_value={"content": REMOTE}) as api:
            self.assertEqual(agent.handle("ask", DAY, URL)["answer"], REMOTE)
            with self.assertRaises(ValueError):
                agent.handle("sync-feishu", DAY, feishu_target=URL)
            api.assert_called_once()
        self.assertEqual(agent.snapshot(DAY)["integrations"]["feishu_targets"], [])

    def test_disallowed_access_never_reaches_feishu(self):
        for mode in ("offline", "auto"):
            offline = Agent(self.root, self.model, mode=mode, feishu=self.client)
            for action, text in (("read-feishu", ""), ("sync-feishu", ""), ("ask", URL)):
                with self.assertRaises(ValueError):
                    offline.handle(action, DAY, text, mode="offline" if mode == "auto" else "auto")
        for action, text, target in (("ask", "不要访问" + URL, ""), ("read-feishu", "只在本地", URL),
                                     ("sync-feishu", "", URL), ("read-feishu", "", "https://other.example/docx/d"),
                                     ("read-feishu", "", ""), ("sync-feishu", "", ""), ("ask", URL, "wiki")):
            with self.assertRaises(ValueError):
                self.agent.handle(action, DAY, text, feishu_target=target)
        self.api.assert_not_called()
        self.model.assert_not_called()
        self.cloud.assert_not_called()

    def test_manual_targets_are_isolated_and_status_omits_secrets(self):
        self.model.side_effect = ['{"intent":"note"}', '{"topic":"其他"}']
        self.agent.handle("ask", DAY, "记一下今天的进展", note_id="N01")
        self.api.assert_not_called()
        with patch.object(self.client, "upsert") as save:
            self.agent.handle("sync-feishu", DAY, feishu_target="wiki")
            save.assert_called_once_with(search_notes(self.root)[0], "wiki")
            save.side_effect = RuntimeError("private-access-token")
            error = self.agent.handle("sync-feishu", DAY, feishu_target="base")
            self.assertIn("已保留", error["answer"])
        data = self.agent.snapshot(DAY)["integrations"]
        self.assertEqual(data["feishu_auto"], "")
        status = {t["key"]: t["status"] for t in data["feishu_targets"]}
        self.assertIn("1/1", status["wiki"])
        self.assertIn("0/1", status["docx"])
        self.assertIn("失败", status["base"])
        for secret in ("PrivateDocument", "PrivateNode", "PrivateBase", "TestTable", "private-access-token"):
            self.assertNotIn(secret, str([error, data, history(self.root)]))
        changed = Agent(self.root, feishu=FeishuNotes(**{**SETTINGS, "wiki": "ChangedNode"}))
        self.assertFalse(any("1/1" in t["status"] for t in changed.snapshot(DAY)["integrations"]["feishu_targets"]))

    def test_single_opt_in_auto_target_skips_private_and_offline(self):
        client = FeishuNotes(**SETTINGS, auto="docx")
        agent = Agent(self.root, self.model, feishu=client)
        self.model.side_effect = ['{"intent":"note"}', '{"topic":"其他"}'] * 3
        with patch.object(client, "upsert") as save:
            agent.handle("ask", DAY, "普通笔记", note_id="N1")
            agent.handle("ask", DAY, "含保密要求", note_id="N2")
            agent.handle("ask", DAY, "离线笔记", note_id="N3", mode="offline")
            self.assertEqual(save.call_count, 1)
            self.assertEqual(save.call_args.args[0]["id"], "N1")
            self.assertEqual(save.call_args.args[1], "docx")
        self.assertEqual(len(search_notes(self.root)), 3)

    def test_cli_target_and_url(self):
        append_note(self.root, "其他", DAY, "N1", "测试")
        command = ["research", "--workspace", str(self.root)]
        env = {"PRA_FEISHU_DOCX_URL": URL, "PRA_FEISHU_USER_ACCESS_TOKEN": "temp"}
        with patch.dict(os.environ, env, clear=True), redirect_stdout(io.StringIO()) as out:
            with patch.object(FeishuNotes, "_call", return_value={"content": REMOTE}) as api:
                for args in (["--target", "docx"], ["--url", URL]):
                    with patch("sys.argv", [*command, "read-feishu", *args]):
                        main()
                self.assertEqual(api.call_count, 2)
                self.assertIn(REMOTE, out.getvalue())
            with patch.object(FeishuNotes, "upsert") as save, \
                    patch("sys.argv", [*command, "sync-feishu", "--target", "docx", "--date", DAY]):
                main()
                save.assert_called_once_with(search_notes(self.root)[0], "docx")
