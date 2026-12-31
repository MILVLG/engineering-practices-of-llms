"""仅使用临时的模拟绑定和本地替身，绝不连接真实微信。"""
import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pra import clawbot
from pra.__main__ import main
from pra.agent import Agent
from pra.schedule import scheduler
from pra.storage import history, initialize, save_history
from pra.wechat import Rejected

DAY = "2026-06-01"
USER = {"ilink_bot_id": "bot-id", "ilink_user_id": "owner-id", "bot_token": "private-bot-token"}
PAPER = {"title": "My Paper", "url": "https://arxiv.org/abs/2501.12345v2", "reason": "private notes"}
SESSION = {"context_token": "private-context", "get_updates_buf": "private-cursor"}


class BotTransportTests(unittest.TestCase):
    def setUp(self):
        self.transport = self.enterContext(patch("pra.clawbot.HTTPSConnection"))
        self.conn = self.transport.return_value
        self.res = self.conn.getresponse.return_value
        self.res.status = 200
        self.res.read.return_value = b'{"ret": 0}'

    def post(self):
        return clawbot.request(clawbot.ROOT_URL, "sendmessage", body={"msg": {}}, token=USER["bot_token"])

    def test_post_headers_and_qr(self):
        self.post()
        self.transport.assert_called_once_with("ilinkai.weixin.qq.com", timeout=15)
        method, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/ilink/bot/sendmessage"))
        self.assertEqual(headers["Authorization"], "Bearer " + USER["bot_token"])
        self.assertEqual(headers["AuthorizationType"], "ilink_bot_token")
        self.assertEqual(headers["iLink-App-Id"], "bot")
        self.assertIn("channel_version", json.loads(raw)["base_info"])
        clawbot.request(clawbot.ROOT_URL, "get_bot_qrcode", body={"local_token_list": []}, params={"bot_type": "3"})
        _, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual(path, "/ilink/bot/get_bot_qrcode?bot_type=3")
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("base_info", json.loads(raw))
        clawbot.request(clawbot.ROOT_URL, "get_qrcode_status", params={"qrcode": "t/t"})
        self.assertEqual(self.conn.request.call_args.args, ("GET", "/ilink/bot/get_qrcode_status?qrcode=t%2Ft"))
        self.assertNotIn("AuthorizationType", self.conn.request.call_args.kwargs["headers"])

    def test_bad_origin_no_request(self):
        for url in ("http://ilinkai.weixin.qq.com", "https://x.weixin.qq.com.evil.org", "https://bad@x.weixin.qq.com",
                    "https://x.weixin.qq.com/?foo", "https://other.example.org", "https://x.weixin.qq.com:8080"):
            with self.assertRaises(ValueError):
                clawbot.request(url, "sendmessage", body={}, token="sensitive")
        self.transport.assert_not_called()

    def test_redacted_no_redirect_no_retry(self):
        for status, value, expected in [
            (307, b"", RuntimeError), (503, b"", RuntimeError), (403, b"", clawbot.NeedBinding),
            (200, b'{"ret":-2}', clawbot.NeedMessage),
            (429, b"", Rejected), (200, b'{"ret":1,"errcode":-14}', clawbot.NeedBinding),
            (200, b'{"errcode":1,"errmsg":"sensitive"}', Rejected), (200, b"sensitive", RuntimeError),
            (200, b'{"ret":false}', RuntimeError), (200, b"[]", RuntimeError),
            (200, b'{"message":"sensitive"}', RuntimeError), (200, b"x"*1048577, RuntimeError),
            (200, TimeoutError("sensitive"), TimeoutError), (200, ConnectionError("sensitive"), RuntimeError)
        ]:
            with self.subTest(status=status, expected=expected):
                self.conn.reset_mock()
                self.res.status = status
                self.res.read.side_effect = [value]
                with self.assertRaises(expected) as error:
                    self.post()
                self.assertNotIn("sensitive", str(error.exception))
                self.assertEqual(self.conn.request.call_count, 1)
                self.conn.close.assert_called_once()


class DailyBotTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root, self.dailybot = tmp / "research", tmp / "dailybot"
        initialize(self.root)
        self.config = self.dailybot / "config/personal.json"
        self.settings = {"data_dir": "data/personal",
                         "channels": {"ilink": {"enabled": True, "owner_id": USER["ilink_user_id"]}}}
        self.config.parent.mkdir(parents=True)
        self.config.write_text(json.dumps(self.settings))
        botdir = self.dailybot / "data/personal/ilink"
        botdir.mkdir(parents=True)
        self.account = botdir / "account.json"
        self.account.write_text(json.dumps(USER))
        digest = hashlib.sha256(json.dumps([USER["ilink_bot_id"], USER["ilink_user_id"]]).encode()).hexdigest()
        self.context = botdir / f"ilink-{digest}.json"
        self.context.write_text(json.dumps(SESSION))
        self.request = self.enterContext(patch("pra.clawbot.request", return_value={"ret": 0}))
        self.cli("bind-wechat", "--dailybot", str(self.dailybot))
        bot = clawbot.load(self.root)
        self.agent = Agent(self.root, wechat=bot)
        self.api = self.agent.integrations
        state = history(self.root)
        state["daily"][DAY] = [PAPER]
        save_history(self.root, state)

    def cli(self, *args):
        with patch("sys.argv", ["research", "--workspace", str(self.root), *args]):
            main()

    def test_read_only_link_never_exports_private_fields(self):
        original = {p: p.read_bytes() for p in (self.config, self.account, self.context)}
        settings = (self.root / ".clawbot.json").read_text()
        snapshot = self.agent.snapshot(DAY)["integrations"]
        self.assertIn("DailyBot", snapshot["wechat_channel"])
        self.assertEqual(snapshot["wechat_session"], "ready")
        for value in (*USER.values(), *SESSION.values(), PAPER["reason"]):
            self.assertNotIn(value, settings + str(snapshot))
        self.context.write_text(json.dumps({**SESSION, "context_token": "refreshed-token"}))
        original[self.context] = self.context.read_bytes()
        self.assertIn("受理", self.api.push(DAY))
        self.api.push(DAY)
        self.request.assert_called_once()
        self.assertEqual(self.request.call_args.args, (clawbot.ROOT_URL, "sendmessage"))
        msg = self.request.call_args.kwargs["body"]["msg"]
        self.assertEqual(msg["to_user_id"], USER["ilink_user_id"])
        self.assertEqual(msg["context_token"], "refreshed-token")
        self.assertEqual(msg["item_list"][0]["text_item"]["text"], clawbot.plain_text(DAY, [PAPER]))
        self.assertNotIn(PAPER["reason"], str(msg))
        self.assertNotIn("v2", str(msg["item_list"]))
        self.assertEqual(original, {p: p.read_bytes() for p in original})

    def test_expired_session_and_scheduled_recovery_once(self):
        self.assertEqual(len(scheduler(self.agent, "21:00", False).get_jobs()), 2)
        old = time.time() - 86410
        os.utime(self.context, (old, old))
        self.assertEqual(self.api.wechat.status(), "waiting")
        self.assertIn("自动补发", self.api.push(DAY, scheduled=True))
        self.assertTrue(self.agent.snapshot(DAY)["integrations"]["wechat_pending"])
        self.api.retry_waiting(DAY)
        self.request.assert_not_called()
        self.context.write_text(json.dumps({**SESSION, "context_token": "new"}))
        self.api.retry_waiting("2026-06-02")
        self.request.assert_not_called()
        restarted = Agent(self.root, wechat=clawbot.load(self.root)).integrations
        self.assertIn("受理", restarted.retry_waiting(DAY))
        restarted.retry_waiting(DAY)
        self.request.assert_called_once()

    def test_rejected_context_does_not_loop_until_person_sends_a_new_message(self):
        self.request.side_effect = [clawbot.NeedMessage("private"), {"ret": 0}]
        self.assertIn("自动补发", self.api.push(DAY, scheduled=True))
        self.assertNotIn(SESSION["context_token"], (self.root / ".clawbot.json").read_text())
        restarted = Agent(self.root, wechat=clawbot.load(self.root)).integrations
        self.context.touch()
        restarted.retry_waiting(DAY)
        self.assertEqual(restarted.wechat.status(), "waiting")
        self.request.assert_called_once()
        self.context.write_text(json.dumps({**SESSION, "context_token": "different"}))
        self.assertIn("受理", restarted.retry_waiting(DAY))
        self.assertEqual(self.request.call_count, 2)

    def test_manual_lapse_and_unknown_never_auto_retry(self):
        self.context.unlink()
        self.assertIn("手动重试", self.api.push(DAY))
        self.context.write_text(json.dumps(SESSION))
        self.api.retry_waiting(DAY)
        self.request.assert_not_called()
        self.request.side_effect = TimeoutError("secret")
        self.assertIn("未知", self.api.push(DAY, scheduled=True))
        self.api.retry_waiting(DAY)
        self.api.push(DAY, scheduled=True)
        self.request.assert_called_once()

    def test_owner_disabled_or_switched_prevents_delivery_even_after_restart(self):
        for enabled, owner in ((False, USER["ilink_user_id"]), (True, "different")):
            self.settings["channels"]["ilink"].update(enabled=enabled, owner_id=owner)
            self.config.write_text(json.dumps(self.settings))
            with self.assertRaises(ValueError):
                clawbot.bind(self.root, self.dailybot, replace=True)
            self.assertIn("绑定失效", self.api.push(DAY))
        self.account.write_text(json.dumps({**USER, "ilink_user_id": "different"}))
        self.assertEqual(clawbot.load(self.root).status(), "binding")
        self.assertIn("绑定失效", self.api.push(DAY))
        self.request.assert_not_called()

    def test_cli_dry_run_and_offline_skip_credentials_no_fallback(self):
        with patch.dict(os.environ, {"PRA_WECHAT_SENDKEY": "SCTtest"}, clear=True), \
                patch("pra.wechat.WeChatPush.send") as old:
            with patch("pra.clawbot._read", side_effect=AssertionError("不能读取绑定")):
                self.cli("push-wechat", "--dry-run", "--date", DAY)
                with self.assertRaises(ValueError):
                    self.cli("--mode", "offline", "push-wechat", "--date", DAY)
            self.request.assert_not_called()
            (self.root / ".clawbot.json").write_text("{")
            self.cli("push-wechat", "--date", DAY)
            self.request.assert_not_called()
            old.assert_not_called()
        self.cli("unbind-wechat")
        self.assertFalse(clawbot.configured(self.root))
        self.assertTrue(self.account.exists())
