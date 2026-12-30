"""不连接真实微信或第三方服务。"""

import json
import os
import unittest
from http.client import HTTPException
from unittest.mock import patch
from urllib.parse import parse_qs

from pra.wechat import Rejected, WeChatPush, markdown, public_papers

DAY = "2026-05-18"
KEY = "SCT-example-only"
PAPER = {"id": "private-id", "title": "Spatial Reasoning", "url": "https://arxiv.org/abs/2501.00123",
         "reason": "私人研究计划", "note_id": "private-note", "question": "保密问题", "abstract": "本地摘要"}


class WeChatTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, PRA_WECHAT_SENDKEY=KEY))
        self.transport = self.enterContext(patch("pra.wechat.HTTPSConnection"))
        self.conn = self.transport.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"code":0,"data":{"pushid":"1234"}}'
        self.client = WeChatPush.from_env()

    def test_only_explicit_turbo_keys(self):
        self.assertNotIn(KEY, repr(self.client))
        for key in ("", " ", "SCT", "scx-x", "sctp1tabc", "SCT../other", "SCTa?channel=88",
                    "SCTa\nkey", "SCT" + "x" * 201):
            with self.subTest(key=key), patch.dict(os.environ, PRA_WECHAT_SENDKEY=key, SENDKEY=KEY):
                self.assertIsNone(WeChatPush.from_env())
        self.transport.assert_not_called()

    def test_filter_ids_versions_and_untrusted_sources(self):
        old = "https://arxiv.org/abs/hep-th/9901001"
        source = PAPER["url"]
        items = [{**PAPER, "url": value} for value in (
            source + "v1", source + "v2", source, old + "v12", "http://arxiv.org/abs/2510.00001",
            source + "?token=secret", source + "#anchor", source + "\n", "https://arxiv.org@other.org/abs/2510.00002",
            "https://arxiv.org/abs/private/notes", "https://arxiv.org/abs/../../2502.0023", None)]
        items.extend([None, {}, {"title": "missing URL"}, {"title": " ", "url": "https://arxiv.org/abs/2501.00125"}])
        self.assertEqual(public_papers(items), [{"title": PAPER["title"], "url": url} for url in (source, old)])

    def test_preview_matches_send_and_does_not_export_notes(self):
        self.assertIsNone(self.client.send(DAY, [PAPER]))
        self.transport.assert_called_once_with("sctapi.ftqq.com", timeout=10)
        method, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual(method, "POST")
        self.assertEqual(path, f"/{KEY}.send")
        self.assertEqual(headers["Content-Type"], "application/x-www-form-urlencoded")
        fields = parse_qs(raw.decode())
        self.assertEqual(fields["channel"], ["9"])
        self.assertEqual(fields["noip"], ["1"])
        self.assertEqual(fields["desp"], [markdown(DAY, [PAPER])])
        self.assertLessEqual(len(fields["title"][0]), 32)
        self.assertIn(PAPER["url"], fields["desp"][0])
        self.assertIn(PAPER["title"], fields["desp"][0])
        for name in ("id", "note_id", "reason", "question", "abstract"):
            self.assertNotIn(PAPER[name], str(fields))
        self.assertNotIn(KEY, str(fields))
        self.conn.close.assert_called_once()

    def test_markup_and_length(self):
        title = "A]\n\n![x](https://other.example/a) <img src=x> &#91; \\"
        body = markdown(DAY, [{**PAPER, "title": title}])
        for pattern in ("![", "](https://other", "<img", "&#91;", "\\"):
            self.assertNotIn(pattern, body)
        self.assertEqual(body.count("]("), 1)
        many = [{"title": "测" * 10000, "url": f"https://arxiv.org/abs/2501.{i:05}"} for i in range(30)]
        self.assertEqual(len(public_papers(many)), 10)
        self.assertLess(len(markdown(DAY, many).encode()), 12000)

    def test_no_send_for_empty_results_or_invalid_dates(self):
        self.assertIn("暂无", markdown(DAY, []))
        for day, papers in ((DAY, []), (DAY, [{**PAPER, "url": ""}]), ("2026-02-31", [PAPER])):
            with self.assertRaises(RuntimeError):
                self.client.send(day, papers)
        self.transport.assert_not_called()

    def test_rejection_is_distinct_from_an_unknown_outcome(self):
        for status, raw, rejected in (
            (403, b"", True), (429, b"", True), (200, b'{"code":40001}', True),
            (500, b"", False), (408, b"", False), (200, b"invalid", False),
        ):
            with self.subTest(status=status):
                self.response.status = status
                self.response.read.return_value = raw
                with self.assertRaises(RuntimeError) as caught:
                    self.client.send(DAY, [PAPER])
                self.assertEqual(isinstance(caught.exception, Rejected), rejected)

    def test_failure_without_retry_redirect_or_secret_echo(self):
        for status in (302, 307, 403, 429, 500):
            with self.subTest(status=status):
                self.conn.reset_mock()
                self.response.status = status
                with self.assertRaisesRegex(RuntimeError, str(status)):
                    self.client.send(DAY, [PAPER])
                self.conn.request.assert_called_once()
                self.response.read.assert_not_called()
                self.conn.close.assert_called_once()
        self.response.status = 200
        secret_url = f"https://sctapi.ftqq.com/{KEY}.send"
        for reply in (TimeoutError(secret_url), OSError(secret_url), HTTPException(secret_url),
                      secret_url.encode(), json.dumps({"code": 400, "message": secret_url}).encode(),
                      b'{"code":false}', b'{"code":"0"}', b'{}', b'null', b'[]', b'a' * 65537):
            with self.subTest(reply=type(reply)):
                self.conn.reset_mock()
                self.response.read.side_effect = [reply]
                with self.assertRaises(RuntimeError) as caught:
                    self.client.send(DAY, [PAPER])
                self.assertNotIn(KEY, str(caught.exception))
                self.conn.request.assert_called_once()
                self.conn.close.assert_called_once()
