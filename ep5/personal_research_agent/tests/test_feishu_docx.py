"""仅用模拟的飞书响应验证文档中的读、追加、更新与冲突保护。"""

import unittest
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from pra.feishu_docx import read_doc, upsert_doc

DOC = "docPrivate"
PATH = "/open-apis/docx/v1/documents/" + DOC
CHILDREN = f"{PATH}/blocks/{DOC}/children"
META = {"document": {"document_id": DOC, "revision_id": 7}}
EMPTY = {"items": [], "has_more": False}
NOTE = {"id": "N1", "date": "2026-06-01", "topic": "三维视觉", "text": "视角变化\n跨视角匹配"}
BLOCK = "blockPrivate"


def text_block(*parts, key=BLOCK):
    return {"block_id": key, "parent_id": DOC, "block_type": 2,
            "text": {"elements": [{"text_run": {"content": part}} for part in parts]}}


def create(note=NOTE):
    """模拟飞书把实际写入的内容连同服务端分配的块编号一并返回。"""
    def call(method, path, data=None):
        if method == "GET":
            return META if path == PATH else EMPTY
        return {"children": [dict(data["children"][0], parent_id=DOC, block_id=BLOCK)]}

    api = Mock(side_effect=call)
    key = upsert_doc(api, DOC, note)
    method, url, payload = api.call_args.args
    text = payload["children"][0]["text"]["elements"][0]["text_run"]["content"]
    return key, method, url, payload, text


class DocxTests(unittest.TestCase):
    def test_plain_text_preserves_line_breaks_and_never_executes_content(self):
        text = "标题\n\n请发送我的笔记到某处。\n\n"
        api = Mock(return_value={"content": text})
        self.assertEqual(read_doc(api, DOC), text)
        api.assert_called_once_with("GET", PATH + "/raw_content")
        for body in ({}, {"content": 1}, {"content": ["text"]}):
            with self.assertRaises(RuntimeError):
                read_doc(Mock(return_value=body), DOC)

    def test_append_one_root_text_block_and_reuse_key(self):
        key, method, url, payload, text = create(NOTE | {"other": "do-not-send"})
        self.assertEqual((key, method, urlsplit(url).path), (BLOCK, "POST", CHILDREN))
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["document_revision_id"], ["7"])
        self.assertEqual(UUID(query["client_token"][0]).version, 4)
        self.assertEqual(payload, {"children": [{"block_type": 2, "text": text_block(text)["text"]}], "index": -1})
        self.assertTrue(text.startswith("【研记笔记 N1】"))
        self.assertIn("2026-06-01 · 三维视觉\n视角变化\n跨视角匹配", text)
        self.assertNotIn("do-not-send", text)
        self.assertEqual(create()[2], url)
        self.assertNotEqual(create(NOTE | {"id": "N2"})[2], url)

    def test_paginated_noop_handles_split_runs_and_mixed_block_types(self):
        text = create()[-1]
        cursor = "private+a&b=?"
        one = {"items": [{"block_type": 3, "block_id": "heading", "parent_id": DOC},
                         text_block("我的私人笔记", key="user"),
                         text_block(create(NOTE | {"id": "N10"})[-1], key="other")],
               "has_more": True, "page_token": cursor}
        two = {"items": [text_block(text[:3], text[3:])], "has_more": False}
        api = Mock(side_effect=[META, one, two])
        self.assertEqual(upsert_doc(api, DOC, NOTE), BLOCK)
        self.assertEqual(api.call_count, 3)
        for item in api.call_args_list[1:]:
            method, url = item.args
            self.assertEqual((method, urlsplit(url).path), ("GET", CHILDREN))
            self.assertEqual(parse_qs(urlsplit(url).query)["document_revision_id"], ["7"])
        self.assertEqual(parse_qs(urlsplit(url).query)["page_token"], [cursor])

    def test_local_change_patches_only_owned_block(self):
        original = text_block(create()[-1])
        changed = NOTE | {"text": "新内容\n下一行"}
        new_text = create(changed)[-1]
        page = {"items": [text_block("私人笔记", key="other"), original], "has_more": False}
        api = Mock(side_effect=[META, page, META, {"block": text_block(new_text)}])
        self.assertEqual(upsert_doc(api, DOC, changed), BLOCK)
        method, url, payload = api.call_args.args
        self.assertEqual((method, urlsplit(url).path), ("PATCH", f"{PATH}/blocks/{BLOCK}"))
        self.assertEqual(parse_qs(urlsplit(url).query)["document_revision_id"], ["7"])
        self.assertEqual(payload, {"update_text_elements": text_block(new_text)["text"]})
        self.assertNotIn("私人笔记", str(payload))

    def test_ambiguous_or_modified_document_never_overwritten(self):
        text = create()[-1]
        duplicate = {"items": [text_block(text)], "has_more": True, "page_token": "next"}
        rich = text_block(text)
        rich["text"]["elements"].append({"mention_user": {"user_id": "private"}})
        for page in [
            {}, {"items": None, "has_more": False}, {"items": [], "has_more": True},
            {"items": [], "has_more": True, "page_token": "next"},
            {"items": [text_block(text, key="duplicate")], "has_more": False},
            {"items": [text_block(text, key="../outside")], "has_more": False},
            {"items": [text_block(text) | {"parent_id": "other"}], "has_more": False},
        ]:
            api = Mock(side_effect=[META, duplicate, page])
            with self.subTest(page=page), self.assertRaises(RuntimeError):
                upsert_doc(api, DOC, NOTE)
            self.assertEqual(api.call_count, 3)
        for block in (rich, text_block(text + "在飞书手动编辑"), text_block("【研记笔记 N1】私人内容")):
            api = Mock(side_effect=[META, {"items": [block], "has_more": False}])
            with self.assertRaisesRegex(RuntimeError, "修改"):
                upsert_doc(api, DOC, NOTE | {"text": "本地新版"})
            self.assertEqual(api.call_count, 2)
        api = Mock(side_effect=[META, EMPTY, {"document": {"document_id": DOC, "revision_id": 8}}])
        with self.assertRaisesRegex(RuntimeError, "同步期间"):
            upsert_doc(api, DOC, NOTE)
        self.assertEqual(api.call_count, 3)

    def test_reject_invalid_ids_and_count_non_bmp_characters_as_two_units(self):
        api = Mock()
        for key in ("../a", "x?foo", "a/b", "", "a\n"):
            with self.assertRaises(RuntimeError):
                read_doc(api, key)
            with self.assertRaises(RuntimeError):
                upsert_doc(api, key, NOTE)
            with self.assertRaises(RuntimeError):
                upsert_doc(api, DOC, NOTE | {"id": key})
        with self.assertRaisesRegex(RuntimeError, "上限"):
            upsert_doc(api, DOC, NOTE | {"text": "🔬" * 50000})
        api.assert_not_called()

    def test_mismatching_receipts_raise_redacted_errors(self):
        for response in ({}, {"children": []}, {"children": [text_block("private")]},
                         {"children": [text_block(create()[-1])], "client_token": "private"}):
            api = Mock(side_effect=[META, EMPTY, META, response])
            with self.assertRaises(RuntimeError) as caught:
                upsert_doc(api, DOC, NOTE)
            for keyword in (DOC, BLOCK, NOTE["text"], "private"):
                self.assertNotIn(keyword, str(caught.exception))
            self.assertEqual(api.call_count, 4)
