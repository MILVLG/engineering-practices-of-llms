"""独立扫码账号使用临时工作区。模拟微信登录和全部收发请求。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pra.clawbot import ROOT_URL, NeedBinding, NeedMessage, bind, load, unbind
from pra.wechat import Rejected

NOW = 1_800_000_000
DAY = "2026-12-29"
USER = {"bot_token": "test-token", "ilink_user_id": "owner@im.wechat", "ilink_bot_id": "bot@im.bot",
        "baseurl": ROOT_URL}
PAPER = {"url": "https://arxiv.org/abs/2501.00123", "title": "Spatial Reasoning", "reason": "private-reason"}
MESSAGE = {"from_user_id": USER["ilink_user_id"], "message_type": 1, "message_state": 2,
           "create_time_ms": NOW * 1000, "context_token": "test-context",
           "item_list": [{"type": 1, "text_item": {"text": "private-message"}}]}


class NativeClawBotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / ".clawbot.json"
        self.pair = self.enterContext(patch("pra.wechat_login.pair", return_value=USER))
        self.request = self.enterContext(patch("pra.clawbot.request"))
        self.clock = self.enterContext(patch("pra.clawbot.time.time", return_value=NOW))
        self.assertIsNone(load(self.root))
        bind(self.root)
        self.client = load(self.root)

    def test_only_latest_private_context_and_public_paper_are_used(self):
        self.assertEqual(self.client.status(), "waiting")
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.request.side_effect = [
            {"get_updates_buf": "cursor", "msgs": [
                MESSAGE, dict(MESSAGE, context_token="old", create_time_ms=(NOW - 10) * 1000),
                dict(MESSAGE, context_token="foreign", from_user_id="other@im.wechat")]},
            {"ret": 0},
        ]
        self.client.send(DAY, [PAPER])
        poll, send = self.request.call_args_list
        self.assertEqual(poll.args, (ROOT_URL, "getupdates"))
        self.assertEqual(poll.kwargs["body"], {"get_updates_buf": ""})
        self.assertEqual(send.args, (ROOT_URL, "sendmessage"))
        for call in (poll, send):
            self.assertEqual(call.kwargs["token"], USER["bot_token"])
        message = send.kwargs["body"]["msg"]
        self.assertEqual(message["to_user_id"], USER["ilink_user_id"])
        self.assertEqual(message["context_token"], MESSAGE["context_token"])
        self.assertEqual(message["message_type"], 2)
        self.assertEqual(message["message_state"], 2)
        self.assertEqual(message["item_list"], [{"type": 1, "text_item": {
            "text": f"{DAY} 每日论文\n\n1. {PAPER['title']}\n{PAPER['url']}"}}])
        self.assertNotIn("private-", str(message))
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.path.read_text()),
                         {"account": USER, "get_updates_buf": "cursor", "received": NOW,
                          "context_token": MESSAGE["context_token"]})
        self.assertEqual(load(self.root).status(), "ready")

    def test_invalid_batch_does_not_advance_cursor(self):
        self.request.return_value = {"msgs": 42, "get_updates_buf": "next"}
        with self.assertRaises(Rejected):
            self.client.send(DAY, [PAPER])
        self.assertEqual(json.loads(self.path.read_text()), {"account": USER})

    def test_ineligible_messages_do_not_open_a_reply_window(self):
        invalid = [{"group_id": "group"}, {"from_user_id": "another"}, {"message_type": 2},
                   {"message_state": 1}, {"delete_time_ms": NOW * 1000}, {"create_time_ms": None},
                   {"create_time_ms": (NOW + 3600) * 1000}, {"context_token": ""}]
        self.request.return_value = {"msgs": [None, *(MESSAGE | bad for bad in invalid)], "get_updates_buf": "next"}
        with self.assertRaises(NeedMessage):
            self.client.send(DAY, [PAPER])
        self.assertEqual([c.args[1] for c in self.request.call_args_list], ["getupdates"])
        self.assertEqual(json.loads(self.path.read_text()), {"account": USER, "get_updates_buf": "next"})

    def test_window_closes_at_24_hours_and_resumes_only_on_new_owner_message(self):
        self.request.return_value = {"get_updates_buf": "first", "msgs": [MESSAGE]}
        self.client.refresh()
        self.clock.return_value = NOW + 86400 - 1
        self.assertEqual(self.client.status(), "ready")
        self.clock.return_value += 1
        self.assertEqual(self.client.status(), "waiting")
        self.request.return_value = {"get_updates_buf": "second", "msgs": [MESSAGE]}
        with self.assertRaises(NeedMessage):
            self.client.send(DAY, [PAPER])
        self.assertEqual(self.request.call_args.kwargs["body"], {"get_updates_buf": "first"})
        updated = dict(MESSAGE, context_token="latest", create_time_ms=self.clock.return_value * 1000)
        self.request.side_effect = [{"msgs": [updated]}, {"ret": 0}]
        self.client.send(DAY, [PAPER])
        self.assertEqual(self.request.call_args_list[-2].kwargs["body"], {"get_updates_buf": "second"})
        self.assertEqual(self.request.call_args.kwargs["body"]["msg"]["context_token"], "latest")

    def test_cancelled_replacement_or_invalid_account_preserves_original_binding(self):
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            bind(self.root)
        self.pair.assert_called_once()
        for result in (KeyboardInterrupt(), ValueError("取消"), dict(USER, ilink_user_id="")):
            self.pair.side_effect = [result]
            with self.assertRaises((ValueError, KeyboardInterrupt)):
                bind(self.root, replace=True)
            self.assertEqual(self.path.read_bytes(), before)
        self.request.assert_not_called()

    def test_replacement_during_poll_and_unbinding_invalidate_stale_client(self):
        def change(*args, **kwargs):
            self.pair.return_value = dict(USER, ilink_user_id="new-owner")
            bind(self.root, replace=True)
            return {"msgs": [MESSAGE]}

        self.request.side_effect = change
        with self.assertRaises(NeedBinding):
            self.client.send(DAY, [PAPER])
        self.assertEqual(json.loads(self.path.read_text()), {"account": self.pair.return_value})
        self.request.assert_called_once()
        unbind(self.root)
        self.assertIsNone(load(self.root))
        with self.assertRaises(NeedBinding):
            self.client.send(DAY, [PAPER])
        self.request.assert_called_once()

    def test_poll_failures_never_send_or_persist_server_errors(self):
        for failure, category in ((TimeoutError(), NeedMessage), (NeedBinding(), NeedBinding),
                                  (OSError("private-detail"), Rejected), (RuntimeError("private-detail"), Rejected)):
            with self.subTest(failure=failure):
                self.request.reset_mock()
                self.request.side_effect = failure
                with self.assertRaises(category) as caught:
                    self.client.send(DAY, [PAPER])
                self.assertNotIn("private-detail", str(caught.exception))
                self.assertEqual(json.loads(self.path.read_text()), {"account": USER})
                self.request.assert_called_once()
                self.assertEqual(self.request.call_args.args[1], "getupdates")
