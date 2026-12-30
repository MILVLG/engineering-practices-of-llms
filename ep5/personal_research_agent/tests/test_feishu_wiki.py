"""使用模拟的 Wiki API 验证资源解析、目录边界和分页。"""

import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from pra.feishu_wiki import get_node, list_children

NODE = {"space_id": "12345", "node_token": "wikiPrivate", "obj_token": "docPrivate",
        "obj_type": "docx", "title": "论文笔记", "has_child": True}
CHILD = {**NODE, "node_token": "wikiChild", "obj_token": "basePrivate", "obj_type": "bitable",
         "title": "我的论文库", "has_child": False, "parent_node_token": "wikiPrivate"}


class WikiTests(unittest.TestCase):
    def test_resolve_node_to_docx_or_bitable(self):
        for item in (NODE, CHILD):
            call = Mock(return_value={"node": {**item, "owner": "private", "node_type": "shortcut"}})
            actual = get_node(call, item["node_token"])
            call.assert_called_once_with("GET", "/open-apis/wiki/v2/spaces/get_node?token=" + item["node_token"])
            self.assertEqual(actual, {k: item[k] for k in NODE})
            self.assertNotIn("owner", actual)

    def test_invalid_identifiers_never_issue_requests(self):
        call = Mock()
        for bad in (None, "", 123, "../space", "foo?bar=1", "x%2Fy", "x#abc", "x\r\n", "x" * 129):
            with self.subTest(value=bad), self.assertRaises(RuntimeError):
                get_node(call, bad)
            for key in ("node_token", "space_id"):
                with self.assertRaises(RuntimeError):
                    list_children(call, {**NODE, key: bad})
        call.assert_not_called()

    def test_invalid_node_responses_are_redacted(self):
        for payload in (None, [], {}, {"node": None}, {"node": {}}, {"node": CHILD},
                        {"node": NODE | {"title": []}}, {"node": NODE | {"has_child": 1}},
                        {"node": NODE | {"obj_token": "../private"}}, {"node": NODE | {"obj_type": "a/b"}},
                        {"node": NODE | {"space_id": "private#test"}}):
            with self.subTest(payload=payload), self.assertRaises(RuntimeError) as error:
                get_node(Mock(return_value=payload), NODE["node_token"])
            self.assertNotIn("private", str(error.exception).lower())

    def test_permission_filtered_page_and_opaque_cursor(self):
        more = CHILD | {"node_token": "next", "obj_type": "docx", "obj_token": "nextDoc"}
        call = Mock(side_effect=[{"items": [CHILD], "has_more": True, "page_token": "one/+=&q=secret"},
                                 {"items": [], "has_more": True, "page_token": "two"},
                                 {"items": [more], "has_more": False}])
        result = list_children(call, NODE)
        self.assertEqual(result, [{k: row[k] for k in NODE} for row in (CHILD, more)])
        self.assertEqual(call.call_count, 3)
        for request, cursor in zip(call.call_args_list, ("", "one/+=&q=secret", "two"), strict=True):
            method, url = request.args
            parts = urlsplit(url)
            self.assertEqual((method, parts.path), ("GET", "/open-apis/wiki/v2/spaces/12345/nodes"))
            expected = {"page_size": ["50"], "parent_node_token": [NODE["node_token"]]}
            if cursor:
                expected["page_token"] = [cursor]
            self.assertEqual(parse_qs(parts.query), expected)

    def test_empty_or_invalid_listing(self):
        self.assertEqual(list_children(Mock(return_value={"items": [], "has_more": False}), NODE), [])
        invalid = [{"items": items, "has_more": False} for items in (
            None, {}, [None], [NODE], [CHILD, CHILD], [CHILD | {"space_id": "other"}],
            [CHILD | {"obj_token": "a/b"}], [CHILD | {"parent_node_token": "other"}],
        )]
        for payload in [None, {}, {"items": []}, {"items": [], "has_more": "true"}, *invalid]:
            with self.subTest(payload=payload), self.assertRaises(RuntimeError):
                list_children(Mock(return_value=payload), NODE)

    def test_invalid_cursor_cycle_and_page_limit(self):
        def page(token):
            return {"items": [], "has_more": True, "page_token": token}

        for token in ("", "  ", "a\nb", [], None, "x" * 4097):
            with self.subTest(token=token), self.assertRaises(RuntimeError):
                list_children(Mock(return_value=page(token)), NODE)
        call = Mock(side_effect=[page("a"), page("b"), page("a")])
        with self.assertRaisesRegex(RuntimeError, "分页"):
            list_children(call, NODE)
        self.assertEqual(call.call_count, 3)
        call = Mock(side_effect=[page("a"), page("b")])
        with patch("pra.feishu_wiki._MAX_PAGES", 2), self.assertRaisesRegex(RuntimeError, "页数"):
            list_children(call, NODE)
        self.assertEqual(call.call_count, 2)
