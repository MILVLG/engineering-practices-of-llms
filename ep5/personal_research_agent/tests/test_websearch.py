"""网页检索契约，所有网络请求都由离线响应代替。"""

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from pra.websearch import search_web


class WebSearchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, PRA_BRAVE_API_KEY=""))
        self.builder = self.enterContext(patch("pra.websearch.build_opener"))
        self.open = self.builder.return_value.open

    def respond(self, data):
        self.open.return_value = io.BytesIO(json.dumps(data).encode())

    def test_wikipedia_languages_and_excerpts(self):
        for query, lang in (("计算机视觉", "zh"), ("Computer vision & AI", "en")):
            self.respond({"pages": [{"key": "Computer_vision", "title": "Computer vision",
                                     "excerpt": "<span>AI</span> &amp; image processing"}]})
            items = search_web(query)
            request = self.open.call_args.args[0]
            self.assertEqual(request.host, f"{lang}.wikipedia.org")
            self.assertEqual(parse_qs(urlsplit(request.full_url).query), {"q": [query], "limit": ["5"]})
            self.assertFalse(request.has_header("X-subscription-token"))
            self.assertEqual(items[0]["url"], f"https://{lang}.wikipedia.org/wiki/Computer_vision")
            self.assertEqual(items[0]["abstract"], "AI & image processing")
            self.assertEqual(set(items[0]), {"title", "url", "id", "abstract"})

    def test_brave_without_following_returned_links(self):
        os.environ["PRA_BRAVE_API_KEY"] = "fake-secret"
        unsafe = ["http://site.org", "https://127.0.0.1/", "https://[::1]/", "javascript:bad()",
                  "https://user:pw@site.org/", "https://service.local/", "https://site.org/\nlink"]
        good = ["https://arxiv.org/abs/2601.01234", "https://www.mediawiki.org/wiki/API:Search"]
        self.respond({"web": {"results": [
            {"url": u, "description": "<strong>Data</strong>", "title": "Result"}
            for u in unsafe + [good[0], good[0], good[1]]
        ]}})
        items = search_web("AI", 2)
        self.assertEqual([item["url"] for item in items], good)
        self.assertEqual(len({item["id"] for item in items}), 2)
        self.assertEqual(items[0]["abstract"], "Data")
        self.open.assert_called_once()
        request = self.open.call_args.args[0]
        self.assertEqual(request.host, "api.search.brave.com")
        self.assertNotIn("fake-secret", request.full_url)
        self.assertEqual(request.unredirected_hdrs["X-subscription-token"], "fake-secret")
        self.assertIsNone(self.builder.call_args.args[0].redirect_request())

    def test_errors_hide_credentials(self):
        os.environ["PRA_BRAVE_API_KEY"] = "fake-secret"
        for error in (HTTPError("url", 401, "fake-secret", {}, None), TimeoutError("fake-secret")):
            self.open.side_effect = error
            with self.assertRaises(RuntimeError) as caught:
                search_web("AI")
            self.assertNotIn("fake-secret", str(caught.exception))
            self.assertNotIn("fake-secret", self.open.call_args.args[0].full_url)

    def test_empty_and_invalid_responses(self):
        self.respond({"pages": []})
        self.assertEqual(search_web("Unknown"), [])
        for data in (b"<html/>", b"{}" + b" " * 524288, b'{"pages":{}}', b'{"pages":[{}]}'):
            self.open.return_value = io.BytesIO(data)
            with self.assertRaises(RuntimeError):
                search_web("AI")
        os.environ["PRA_BRAVE_API_KEY"] = "fake-secret"
        self.respond({"type": "search", "web": {"results": []}})
        self.assertEqual(search_web("Unknown"), [])

    def test_validation_before_network(self):
        for query in [None, " ", "\x00abc", "x" * 141]:
            with self.assertRaises(ValueError):
                search_web(query)
        for limit in (False, 0, 11):
            with self.assertRaises(ValueError):
                search_web("AI", limit)
        os.environ["PRA_BRAVE_API_KEY"] = "fake\nsecret"
        with self.assertRaises(ValueError):
            search_web("AI")
        self.open.assert_not_called()
