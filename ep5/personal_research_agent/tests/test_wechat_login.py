"""模拟腾讯扫码响应，禁止真实绑定和终端输出凭据。"""

import unittest
from unittest.mock import patch

from pra.wechat_login import ROOT_URL, pair

QR = {"qrcode": "private-ticket", "qrcode_img_content": "private-content"}
ACCOUNT = {"bot_token": "private-token", "ilink_bot_id": "bot@im.bot",
           "ilink_user_id": "owner@im.wechat", "baseurl": ROOT_URL}
OK = dict(ACCOUNT, status="confirmed")


class WeChatLoginTests(unittest.TestCase):
    def setUp(self):
        self.request = self.enterContext(patch("pra.wechat_login.request"))
        self.qr = self.enterContext(patch("pra.wechat_login.qrcode.QRCode"))
        self.enterContext(patch("pra.wechat_login.sleep"))
        self.terminal = self.enterContext(patch("pra.wechat_login.sys"))
        self.confirm = self.enterContext(patch("builtins.input", return_value="y"))
        self.output = self.enterContext(patch("builtins.print"))
        self.pin = self.enterContext(patch("pra.wechat_login.getpass", return_value="012345"))

    def test_scan_redirect_pin_and_owner_confirmation(self):
        region = "ilink.test.weixin.qq.com"
        self.request.side_effect = [
            QR, TimeoutError("private-ticket"), {"status": "wait"},
            {"status": "scaned_but_redirect", "redirect_host": region},
            {"status": "confirmed_but_need_verifycode"}, {"status": "scaned"}, OK,
        ]
        self.assertEqual(pair(), ACCOUNT)
        self.qr.return_value.add_data.assert_called_once_with(QR["qrcode_img_content"])
        self.qr.return_value.print_ascii.assert_called_once_with(tty=True)
        calls = self.request.call_args_list
        self.assertEqual(calls[0].args, (ROOT_URL, "get_bot_qrcode"))
        self.assertEqual(calls[0].kwargs, {"body": {"local_token_list": []}, "params": {"bot_type": "3"}})
        for i, call in enumerate(calls[1:], 1):
            target = ROOT_URL if i <= 3 else "https://" + region
            self.assertEqual(call.args, (target, "get_qrcode_status"))
            params = {"qrcode": QR["qrcode"]}
            if i == 5:
                params["verify_code"] = "012345"
            self.assertEqual(call.kwargs, {"params": params, "timeout": 35})
        self.confirm.assert_called_once()
        self.assertNotIn("private-", str(self.output.call_args_list))
        self.assertNotIn("012345", str(self.output.call_args_list))

    def test_refresh_discards_pin_and_limits_attempts(self):
        self.request.side_effect = [QR, {"status": "need_verifycode"}, {"status": "verify_code_blocked"},
                                    dict(QR, qrcode="new"), OK]
        self.assertEqual(pair(), ACCOUNT)
        self.assertEqual(self.request.call_args.kwargs["params"], {"qrcode": "new"})
        self.request.side_effect = [QR, {"status": "expired"}] * 3
        with self.assertRaisesRegex(RuntimeError, "失效"):
            pair()

    def test_only_local_terminal_and_explicit_consent(self):
        self.terminal.stdout.isatty.return_value = False
        with self.assertRaisesRegex(ValueError, "终端"):
            pair()
        self.request.assert_not_called()
        self.terminal.stdout.isatty.return_value = True
        self.confirm.return_value = ""
        self.request.side_effect = [QR, OK]
        with self.assertRaisesRegex(ValueError, "取消"):
            pair()

    def test_no_secrets_on_failure(self):
        self.pin.return_value = "private-pin"
        for replies in ([OSError("private-ticket")], [{}], [QR, {"status": "need_verifycode"}],
                        [QR, {"status": "scaned_but_redirect", "redirect_host": "private-example.org"}],
                        [QR, dict(OK, ilink_user_id="")], [QR, {"status": "binded_redirect"}],
                        [QR, {"status": "private-unknown"}]):
            self.request.side_effect = replies
            with self.assertRaises((ValueError, RuntimeError)) as caught:
                pair()
            self.assertNotIn("private-", str(caught.exception))
        self.confirm.assert_not_called()
