"""飞书鉴权与多维表格写入。使用临时配置和 HTTPS 替身，不向外发送请求。"""

import json
import os
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from pra.feishu import FeishuNotes

ENV = {
    "PRA_FEISHU_APP_ID": "cli_test",
    "PRA_FEISHU_APP_SECRET": "test-secret",
    "PRA_FEISHU_APP_TOKEN": "appTest",
    "PRA_FEISHU_TABLE_ID": "tblTest",
}
NOTE = {"id": "N041", "date": "2026-05-18", "topic": "三维视觉", "text": "研究计划\n测试视角变化。"}
AUTH = {"code": 0, "access_token": "test-token", "expires_in": 7200}
EMPTY = {"code": 0, "data": {"items": [], "has_more": False, "total": 0}}
WRITTEN = {"code": 0, "data": {"record": {"record_id": "recTest"}}}
PATH = "/open-apis/bitable/v1/apps/appTest/tables/tblTest/records"


def response(payload, status=200):
    result = Mock(status=status)
    result.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return result


class FeishuTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV, clear=True))
        self.connect = self.enterContext(patch("pra.feishu.HTTPSConnection"))
        self.conn = self.connect.return_value
        self.client = FeishuNotes.from_env()

    def replies(self, *values):
        self.conn.getresponse.side_effect = [response(v) for v in values]

    def request(self, index):
        method, path, payload, headers = self.conn.request.call_args_list[index].args
        return method, path, json.loads(payload), headers

    def test_missing_or_invalid_credentials_do_not_connect(self):
        for name in ENV:
            with patch.dict(os.environ, {name: ""}):
                self.assertIsNone(FeishuNotes.from_env())
        for value in ("../tbl", "x#tbl", "x?tbl", "x\r\ny"):
            with patch.dict(os.environ, PRA_FEISHU_TABLE_ID=value):
                self.assertIsNone(FeishuNotes.from_env())
        for note in ({}, NOTE | {"id": "../x"}, NOTE | {"text": " "}):
            with self.assertRaises(RuntimeError):
                self.client.upsert(note)
        self.assertNotIn(ENV["PRA_FEISHU_APP_SECRET"], repr(self.client))
        self.connect.assert_not_called()

    def test_auth_search_create_and_credential_separation(self):
        self.replies(AUTH, EMPTY, WRITTEN)
        self.assertEqual(self.client.upsert(NOTE | {"private": "other context"}), "recTest")
        self.assertEqual([c.args[0] for c in self.connect.call_args_list],
                         ["accounts.feishu.cn", "open.feishu.cn", "open.feishu.cn"])
        self.assertTrue(all(c.kwargs["timeout"] > 0 for c in self.connect.call_args_list))
        method, path, payload, headers = self.request(0)
        self.assertEqual((method, path), ("POST", "/oauth/v3/token"))
        self.assertNotIn("Authorization", headers)
        self.assertEqual(payload, {"grant_type": "client_credentials", "client_id": "cli_test",
                                   "client_secret": "test-secret"})
        method, path, query, headers = self.request(1)
        self.assertEqual((method, path), ("POST", PATH + "/search?page_size=2"))
        self.assertEqual(query["field_names"], ["笔记ID"])
        self.assertEqual(query["filter"]["conditions"],
                         [{"field_name": "笔记ID", "operator": "is", "value": ["N041"]}])
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        method, path, payload, headers = self.request(2)
        self.assertEqual((method, urlsplit(path).path), ("POST", PATH))
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        self.assertEqual(payload, {"fields": {"笔记ID": "N041", "日期": "2026-05-18",
                                              "主题": "三维视觉", "正文": NOTE["text"]}})
        self.assertEqual(UUID(parse_qs(urlsplit(path).query)["client_token"][0]).version, 4)
        self.assertEqual(self.conn.close.call_count, 3)

    def test_retries_reuse_create_key_even_after_restart(self):
        self.replies(AUTH, EMPTY, WRITTEN, AUTH, {"code": 0, "data": {"total": 0}}, WRITTEN, EMPTY, WRITTEN)
        self.client.upsert(NOTE)
        restarted = FeishuNotes.from_env()
        restarted.upsert(NOTE)
        restarted.upsert(NOTE | {"id": "N042"})
        self.assertEqual(self.request(2)[1], self.request(5)[1])
        self.assertNotEqual(self.request(5)[1], self.request(7)[1])

    def test_exact_match_updates_one_record_and_refreshes_token(self):
        def found(key):
            return {"code": 0, "data": {"items": [{"record_id": "recTest", "fields": {"笔记ID": key}}]}}

        self.replies(AUTH, found("N041"), WRITTEN, found([{"text": "N0"}, {"text": "41"}]), WRITTEN,
                     AUTH, found("N041"), WRITTEN)
        with patch("pra.feishu.monotonic") as now:
            for seconds, text in ((0, "正文一"), (100, "正文二"), (7201, "正文三")):
                now.return_value = seconds
                self.client.upsert(NOTE | {"text": text})
                method, path, body, _ = self.request(-1)
                self.assertEqual((method, path), ("PUT", PATH + "/recTest"))
                self.assertEqual(body["fields"]["正文"], text)
        self.assertEqual(self.conn.request.call_count, 8)

    def test_ambiguous_or_malformed_results_do_not_overwrite(self):
        item = {"record_id": "recTest", "fields": {"笔记ID": "N041"}}
        for data in (None, {}, {"items": [item, item]}, {"items": [], "has_more": True},
                     {"items": [item | {"record_id": "../path"}]},
                     {"items": [item | {"fields": {"笔记ID": "n041"}}]}, {"total": 1, "items": []}):
            self.replies(AUTH, {"code": 0, "data": data})
            with self.assertRaises(RuntimeError):
                FeishuNotes.from_env().upsert(NOTE)
            self.assertEqual(self.request(-1)[1], PATH + "/search?page_size=2")

    def test_no_redirects_and_no_leakage_on_failure(self):
        for failure in (response({"error": "test-secret"}, 307), TimeoutError("test-secret"),
                        response({"code": 1234, "msg": "test-secret"}), response(b"test-secret"),
                        response(b"x" * 300000), response({"code": 0, "access_token": "x\ny", "expires_in": 90})):
            self.conn.getresponse.side_effect = [failure]
            with self.assertRaises(RuntimeError) as captured:
                self.client.upsert(NOTE)
            self.assertNotIn("test-secret", str(captured.exception))
            self.assertEqual(self.request(-1)[1], "/oauth/v3/token")

    def test_error_after_write_is_not_success(self):
        for failed in ({"code": 1254003, "msg": "test-secret"}, {"code": 0, "data": {}}):
            self.replies(AUTH, EMPTY, failed)
            with self.assertRaises(RuntimeError) as captured:
                FeishuNotes.from_env().upsert(NOTE)
            self.assertNotIn("test-secret", str(captured.exception))
