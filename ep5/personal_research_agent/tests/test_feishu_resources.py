"""用模拟 HTTPS 连接检查飞书资源的授权、链接、读写目标和分页。"""

import json
import os
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from pra.feishu import FeishuNotes
from pra.feishu_resources import MAX_READ, Resource, parse_resource

APP = {"APP_ID": "cli_test", "APP_SECRET": "secret-private"}
PERSON = {"USER_ACCESS_TOKEN": "u-private"}
LEGACY = {**APP, "APP_TOKEN": "appTest", "TABLE_ID": "tblTest"}
HOST = "https://example.feishu.cn/"
DOC = HOST + "docx/docTest"
WIKI = HOST + "wiki/wikiTest"
TABLE = "?table=tblTest&view=viewTest"
BASE = HOST + "base/appTest" + TABLE
RECORDS = "/open-apis/bitable/v1/apps/appTest/tables/tblTest/records"
DOC_PATH = "/open-apis/docx/v1/documents/docTest"
NOTE = {"id": "N1", "date": "2026-05-18", "topic": "三维视觉", "text": "记录研究计划。"}
NODE = {"node_token": "wikiTest", "space_id": "123", "obj_token": "docTest", "obj_type": "docx",
        "title": "研究目录", "has_child": False}


def client(**values):
    env = {"PRA_FEISHU_" + name: val for name, val in values.items()}
    with patch.dict(os.environ, env, clear=True):
        return FeishuNotes.from_env(strict=True)


def response(data=None, **fields):
    result = Mock(status=200)
    body = {"code": 0, **fields}
    if data is not None:
        body["data"] = data
    result.read.return_value = json.dumps(body).encode()
    return result


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch("pra.feishu.HTTPSConnection"))
        self.conn = self.connect.return_value

    def replies(self, *pages):
        self.conn.getresponse.side_effect = [response(page) for page in pages]

    def test_old_and_new_sync_defaults_and_explicit_targets(self):
        self.assertIsNone(client())
        self.assertEqual(client(**LEGACY).auto, "base")
        self.assertEqual(client(**LEGACY, AUTO_SYNC="off").auto, "")
        personal_table = {**PERSON, "APP_TOKEN": "appTest", "TABLE_ID": "tblTest"}
        self.assertEqual(client(**personal_table).auto, "")
        self.assertEqual(client(**personal_table, AUTO_SYNC="base").auto, "base")
        for identity in (PERSON, APP):
            reader = client(**identity)
            self.assertEqual((reader.auto, reader.targets, reader.writable), ("", (), ()))
            cfg = dict(identity, DOCX_URL=DOC, WIKI_URL=WIKI, BASE_URL=BASE)
            fs = client(**cfg)
            self.assertEqual(fs.auto, "")
            self.assertEqual(set(fs.targets), {"docx", "wiki", "base"})
            self.assertEqual(len({fs.scope(t) for t in fs.targets}), 3)
            self.assertNotEqual(fs.scope("docx"), client(**identity, DOCX_URL="otherDoc").scope("docx"))
            self.assertNotIn("docTest", fs.scope("docx"))
            with self.assertRaises(ValueError):
                fs.upsert(NOTE)
            for target in fs.writable:
                self.assertEqual(client(**cfg, AUTO_SYNC=target).auto, target)
        self.connect.assert_not_called()

    def test_ambiguous_incomplete_or_invalid_configuration(self):
        for values in (
            {**PERSON, **APP}, {"APP_ID": "cli_only"}, {"APP_SECRET": "secret-private"},
            {"USER_ACCESS_TOKEN": "u-private\nsecond"}, {**LEGACY, "BASE_URL": BASE},
            {**APP, "APP_TOKEN": "appTest"}, {**APP, "TABLE_ID": "tblTest"},
            {**APP, "DOCX_URL": WIKI}, {**PERSON, "WIKI_URL": DOC}, {**APP, "BASE_URL": WIKI},
            {**PERSON, "AUTO_SYNC": "base", "BASE_URL": HOST + "base/appTest"},
            {**APP, "AUTO_SYNC": "wiki", "DOCX_URL": DOC}, {**APP, "AUTO_SYNC": DOC}
        ):
            with self.subTest(keys=values.keys()), self.assertRaises(ValueError) as error:
                client(**values)
            self.assertNotIn("private", str(error.exception))
        self.connect.assert_not_called()

    def test_parse_resources_and_reject_untrusted_urls_before_connecting(self):
        self.assertEqual(parse_resource(BASE + "&source=x#abc"), Resource("base", "appTest", "tblTest", "viewTest"))
        self.assertEqual(parse_resource(WIKI + TABLE), Resource("wiki", "wikiTest", "tblTest", "viewTest"))
        self.assertEqual(parse_resource("wikiTest", "wiki"), Resource("wiki", "wikiTest"))
        self.assertEqual(parse_resource("docTest", "docx"), Resource("docx", "docTest"))
        self.assertNotIn("wikiTest", repr(parse_resource(WIKI)))
        fs = client(**PERSON)
        for url in ("private", "http://example.feishu.cn/docx/id", "https://example.feishu.cn.evil.org/docx/id",
                    "https://other.org@example.feishu.cn/docx/id", "https://example.feishu.cn:8080/wiki/id",
                    DOC + "/extra", HOST + "base/../wiki/id", HOST + "docx/bad%2Fprivate", DOC + "\nfoo",
                    HOST + "file/x", DOC + "?table=tblTest", BASE + "&table=again", BASE + "&view=again", WIKI + "?table=",
                    WIKI + "?view=%2Fprivate", WIKI + "?" + "&".join(["x=1"] * 51), DOC + "x" * 2048):
            with self.subTest(url=url), self.assertRaises(ValueError):
                fs.read(url)
        self.connect.assert_not_called()

    def test_personal_access_token_reads_direct_links_without_granting_write_targets(self):
        fs = client(**PERSON, DOCX_URL=DOC)
        self.replies({"content": "论文笔记"})
        self.assertEqual(fs.read(DOC + "?source=private#anchor"), ("云文档", "论文笔记"))
        self.assertEqual(self.connect.call_args.args, ("open.feishu.cn",))
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual((method, path, body), ("GET", DOC_PATH + "/raw_content", None))
        self.assertEqual(headers["Authorization"], "Bearer u-private")
        for target in (DOC, BASE, WIKI, "docTest", "base", "wiki"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                fs.upsert(NOTE, target)
        self.connect.assert_called_once()

    def test_application_token_reuse_and_redacted_auth_failure(self):
        fs = client(**APP, DOCX_URL="docTest")
        auth = response(access_token="app-private", expires_in=7200)
        error = response(code=999, msg="secret-private")
        self.conn.getresponse.side_effect = [auth, response({"content": "正文"}), error, auth, response({"content": ""})]
        self.assertEqual(fs.identity, "应用身份")
        self.assertIn("正文", fs.read()[1])
        with self.assertRaises(RuntimeError) as caught:
            fs.read()
        self.assertNotIn("private", str(caught.exception))
        self.assertIn("空", fs.read()[1])
        self.assertEqual([req.args[0] for req in self.connect.call_args_list],
                         ["accounts.feishu.cn", "open.feishu.cn", "open.feishu.cn", "accounts.feishu.cn",
                          "open.feishu.cn"])
        self.assertEqual(self.conn.request.call_args.args[-1]["Authorization"], "Bearer app-private")

    def test_base_directory_without_table_is_read_only(self):
        fs = client(**PERSON, BASE_URL=HOST + "base/appTest?view=viewTest")
        self.assertEqual(fs.targets, ("base",))
        self.assertEqual(fs.writable, ())
        self.replies({"items": [{"name": "论文表", "table_id": "private"}], "has_more": False})
        label, text = fs.read()
        self.assertEqual(label, "多维表格")
        self.assertIn("论文表", text)
        self.assertNotIn("private", text)
        method, path = self.conn.request.call_args.args[:2]
        self.assertEqual((method, urlsplit(path).path), ("GET", "/open-apis/bitable/v1/apps/appTest/tables"))
        self.assertNotIn("viewTest", path)
        with self.assertRaises(ValueError):
            fs.upsert(NOTE, "base")
        self.connect.assert_called_once()

    def test_base_view_filter_and_pagination_never_export_opaque_fields(self):
        fs = client(**PERSON)
        self.assertEqual(fs.identity, "个人身份")
        row = {"record_id": "private", "fields": {"标题": [{"text": "论文一", "link": "private"}],
               "项目": {"name": "科研"}, "附件": {"url": "private"}, "分数": 0, "备注": None}}
        cursor = "opaque+/=foo&other=x"
        self.replies({"items": [row], "has_more": True, "page_token": cursor},
                     {"items": [{"fields": {"标题": "论文二"}}], "has_more": False})
        label, text = fs.read(BASE)
        self.assertEqual(label, "多维表格")
        self.assertLess(text.index("论文一"), text.index("论文二"))
        self.assertIn("科研", text)
        self.assertIn("0", text)
        self.assertNotIn("备注", text)
        self.assertNotIn("private", text)
        for req, marker in zip(self.conn.request.call_args_list, ("", cursor), strict=True):
            method, url, body, headers = req.args
            self.assertEqual((method, urlsplit(url).path), ("POST", RECORDS + "/search"))
            self.assertEqual(parse_qs(urlsplit(url).query).get("page_token", [""]), [marker])
            self.assertEqual(json.loads(body), {"view_id": "viewTest"})
            self.assertEqual(headers["Authorization"], "Bearer u-private")

    def test_malformed_data_and_repeated_base_cursor(self):
        fs = client(**PERSON, BASE_URL=BASE)
        page = {"items": [], "has_more": True, "page_token": "cursor"}
        for pages in ([None], [{"items": [None]}], [{"items": [{"fields": []}]}], [page, page],
                      [{"items": [], "has_more": True}]):
            self.replies(*pages)
            with self.subTest(pages=pages), self.assertRaises(RuntimeError):
                fs.read()

    def test_read_limits_do_not_trigger_further_fetches(self):
        fs = client(**PERSON)
        pages = [{"items": [{"fields": {"数字": n}} for n in range(10)], "has_more": True,
                  "page_token": str(i)} for i in range(5)]
        self.replies(*pages, {"content": "文" * MAX_READ + "尾部"})
        text = fs.read(BASE)[1]
        self.assertIn("第 50 条", text)
        self.assertIn("部分", text)
        text = fs.read(DOC)[1]
        self.assertIn("截取", text)
        self.assertNotIn("尾部", text)
        self.assertEqual(self.connect.call_count, 6)

    def test_wiki_docx_uses_mounted_document_id_for_read_and_write(self):
        fs = client(**PERSON, WIKI_URL=WIKI)
        child = {**NODE, "node_token": "wikiChild", "obj_token": "childObj", "title": "子页面"}
        self.replies({"node": NODE | {"has_child": True}}, {"items": [child], "has_more": False},
                     {"content": "论文笔记"}, {"node": NODE})
        label, text = fs.read("wiki")
        self.assertEqual(label, "知识库 Wiki")
        for title in ("研究目录", "子页面", "论文笔记"):
            self.assertIn(title, text)
        self.assertEqual(self.conn.request.call_args.args[1], DOC_PATH + "/raw_content")
        with patch("pra.feishu.upsert_doc", return_value="block1") as upsert:
            self.assertEqual(fs.upsert(NOTE, "wiki"), "block1")
            upsert.assert_called_once_with(fs._call, "docTest", NOTE)

    def test_wiki_base_routes_to_real_table_with_view_used_only_for_reading(self):
        fs = client(**PERSON, WIKI_URL=WIKI + TABLE)
        node = {"node": NODE | {"obj_type": "bitable", "obj_token": "appTest"}}
        self.replies(node, {"items": [{"fields": {"标题": "论文"}}], "has_more": False},
                     node, {"items": [], "total": 0}, {"record": {"record_id": "rec1"}})
        self.assertIn("论文", fs.read()[1])
        self.assertEqual(fs.upsert(NOTE, "wiki"), "rec1")
        read, find, save = [req.args for req in self.conn.request.call_args_list if req.args[0] == "POST"]
        self.assertEqual(urlsplit(read[1]).path, RECORDS + "/search")
        self.assertEqual(json.loads(read[2]), {"view_id": "viewTest"})
        self.assertEqual(urlsplit(find[1]).path, RECORDS + "/search")
        self.assertNotIn("view_id", json.loads(find[2]))
        self.assertEqual(urlsplit(save[1]).path, RECORDS)
        self.assertEqual(json.loads(save[2])["fields"]["正文"], NOTE["text"])

    def test_wiki_incompatible_or_unspecified_write_target_is_rejected(self):
        for link, kind in ((WIKI, "bitable"), (WIKI, "sheet"), (WIKI + TABLE, "docx")):
            self.replies({"node": NODE | {"obj_type": kind}})
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                client(**PERSON, WIKI_URL=link).upsert(NOTE)
        self.assertEqual([req.args[0] for req in self.conn.request.call_args_list], ["GET"] * 3)
