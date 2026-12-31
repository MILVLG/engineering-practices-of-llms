"""使用课程样例及合成 Atom 数据。测试过程中禁止真实网络请求。"""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from pra.agent import Agent
from pra.notes import append_note
from pra.papers import fetch_arxiv, list_papers, search_arxiv
from pra.schedule import daily

DAY = "2026-05-18"


def feed(*ids):
    items = "".join(
        f"<entry><id>http://arxiv.org/abs/{key}</id><title>T\n1</title>"
        "<summary>Sample abstract</summary></entry>" for key in ids
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{items}</feed>'.encode()


class PapersTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "papers" / f"{DAY}.json"
        self.open = self.enterContext(patch("pra.papers.urlopen"))
        self.enterContext(patch("pra.papers._next_request", 0))

    def test_sample_read_only(self):
        sample = Path(__file__).resolve().parents[1] / "sample"
        excluded = {"P100"}
        result = list_papers(sample, DAY, excluded)
        self.assertEqual([p["id"] for p in result], ["P101", "P102", "P103", "P104"])
        self.assertTrue(all(p["url"] == "" for p in result))
        self.assertEqual(excluded, {"P100"})
        result = list_papers(sample, "2026-05-19", {"P101", "P102"})
        self.assertEqual([p["id"] for p in result], ["P201", "P202"])
        self.assertEqual(list_papers(self.root, DAY, set()), [])
        self.open.assert_not_called()

    def test_topic_is_read_only_ranks_titles_and_deduplicates(self):
        data = feed("cs/0205027v1", "2605.12345v1", "2605.12345v2", "2605.4567v1")
        data = data.replace(b"T\n1", b"Other work", 1).replace(b"T\n1", b"SPATIAL Intelligence survey", 2)
        self.open.return_value = io.BytesIO(data)
        papers = search_arxiv('  "Spatial   Intelligence" ', limit=2)
        self.assertEqual([p["id"] for p in papers], ["2605.12345", "cs/0205027"])
        self.assertEqual(papers[1]["url"], "https://arxiv.org/abs/cs/0205027")
        self.assertEqual(set(papers[0]), {"id", "title", "abstract", "url"})
        request = self.open.call_args.args[0]
        self.assertEqual(parse_qs(urlsplit(request.full_url).query), {
            "search_query": ['all:"Spatial Intelligence"'], "sortBy": ["relevance"],
            "sortOrder": ["descending"], "max_results": ["6"],
        })
        self.assertEqual(self.open.call_args.kwargs["timeout"], 15)
        self.assertFalse(self.target.exists())

    def test_topic_is_one_literal_phrase(self):
        for bad in [None, " ", '""', "a" * 141, "test\x00"]:
            with self.assertRaises(ValueError):
                search_arxiv(bad)
        for bad_limit in [0, 21, True]:
            with self.assertRaises(ValueError):
                search_arxiv("Spatial Intelligence", bad_limit)
        self.open.assert_not_called()
        self.open.return_value = io.BytesIO(feed())
        self.assertEqual(search_arxiv('“ABC” \\" OR cat:cs.CL &max_results=1'), [])
        query = parse_qs(urlsplit(self.open.call_args.args[0].full_url).query)
        self.assertEqual(query["search_query"], ['all:"ABC OR cat:cs.CL &max_results=1"'])
        self.assertEqual(query["max_results"], ["18"])

    def test_topic_rate_limit_is_not_an_empty_list(self):
        self.open.side_effect = HTTPError("url", 429, "busy", None, None)
        with self.assertRaisesRegex(RuntimeError, "429"):
            search_arxiv("Spatial Intelligence")

    def test_cache_and_exclude_across_versions(self):
        self.open.return_value = io.BytesIO(feed("2605.12345v1", "2605.12345v2", "2605.4567"))
        self.assertEqual(fetch_arxiv(self.root, DAY, ["cs.CV", "cs.CL"]), 2)
        request = self.open.call_args.args[0]
        self.assertEqual(request.host, "export.arxiv.org")
        self.assertEqual(parse_qs(urlsplit(request.full_url).query), {
            "search_query": ["cat:cs.CV OR cat:cs.CL"], "sortBy": ["submittedDate"],
            "sortOrder": ["descending"], "max_results": ["12"],
        })
        rows = list_papers(self.root, DAY, {"2605.4567v3"})
        self.assertEqual(rows, [{"id": "2605.12345", "title": "T 1", "abstract": "Sample abstract",
                                 "url": "https://arxiv.org/abs/2605.12345"}])
        original = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.open.assert_called_once()
        self.assertEqual(original, self.target.read_bytes())

    def test_manual_retry_after_empty_feed(self):
        summary = '{"summary":"视角变化","todos":[]}'
        agent = Agent(self.root, Mock(side_effect=[summary, '{"picks":[]}', summary]))
        append_note(self.root, "三维视觉", DAY, "U01", "视角变化。")
        with patch("pra.papers._request", side_effect=[feed(), feed("2605.12345")]):
            first = agent.handle("fetch", DAY)
            self.assertIn("稍后", first["answer"])
            self.assertFalse(self.target.exists())
            agent.handle("report", DAY)
            self.assertFalse(agent.snapshot(DAY)["report_stale"])
            self.target.write_bytes(b"[]\n")  # 兼容此前已保存的空候选池
            self.assertIn("联网获取", agent.handle("recommend", DAY)["answer"])
            agent.handle("fetch", DAY)
            self.assertEqual(agent.snapshot(DAY)["pool_size"], 1)
            self.assertTrue(agent.snapshot(DAY)["report_stale"])
            self.assertEqual(agent.handle("report", DAY)["picks"], [])
            self.assertFalse(agent.snapshot(DAY)["report_stale"])

    def test_scheduled_retry_refills_legacy_empty_array_only_once(self):
        agent = Agent(self.root, Mock())
        self.target.write_bytes(b"[ ]\n")
        with patch("pra.papers._request", side_effect=[feed(), feed("2605.12345")]) as request:
            daily(agent, auto_fetch=True, day=DAY)
            self.assertEqual(self.target.read_bytes(), b"[ ]\n")
            daily(agent, auto_fetch=True, day=DAY)
            daily(agent, auto_fetch=True, day=DAY)
            self.assertEqual(request.call_count, 2)
        self.assertEqual(agent.snapshot(DAY)["pool_size"], 1)

    def test_schedule_logs_invalid_pool_and_continues_report(self):
        agent = Agent(self.root, Mock(return_value='{"summary":"视角变化","todos":[]}'), wechat=Mock())
        append_note(self.root, "三维视觉", DAY, "U01", "视角变化。")
        self.target.write_bytes(b"[")
        self.assertIn("无法读取", agent.snapshot(DAY)["pool_error"])
        with self.assertLogs("pra.schedule", level="WARNING"):
            result = daily(agent, auto_fetch=True, day=DAY)
        self.assertIn("视角变化", result["answer"])
        self.assertIn("仅生成笔记简报", " ".join(result["trace"]))
        self.assertFalse(agent.snapshot(DAY)["report_stale"])
        with self.assertRaisesRegex(ValueError, "候选文件"):
            agent.handle("recommend", DAY)
        self.assertEqual(self.target.read_bytes(), b"[")
        self.open.assert_not_called()

    def test_import_during_request_is_preserved(self):
        self.target.parent.mkdir()
        imported = b'[{"id":"X","title":"T","abstract":"A"}]'

        def request(_query):
            self.target.write_bytes(imported)
            return feed("2605.12345")

        with patch("pra.papers._request", side_effect=request), self.assertRaises(FileExistsError):
            fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.assertEqual(self.target.read_bytes(), imported)

    def test_json_size_limit_after_escaping(self):
        self.open.return_value = io.BytesIO(feed("2605.12345").replace(b"T\n1", b'"' * 1_000_001))
        with self.assertRaisesRegex(ValueError, "2 MB"):
            fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.assertFalse(self.target.exists())

    def test_path_and_parameters(self):
        for day in ("2026-02-30", "../other", "20260518"):
            with self.assertRaises(ValueError):
                list_papers(self.root, day, set())
        for categories, limit in (([], 1), (["cs.CL OR all:test"], 2), (["cs.CV"], 101)):
            with self.assertRaises(ValueError):
                fetch_arxiv(self.root, DAY, categories, limit)
        self.open.assert_not_called()

    def test_symlink_rejected(self):
        try:
            self.target.parent.symlink_to(self.root, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("本机未授予创建符号链接的权限")
            raise
        with self.assertRaises(ValueError):
            fetch_arxiv(self.root, DAY, ["cs.AI"])
        with self.assertRaises(ValueError):
            list_papers(self.root, DAY, set())
        self.open.assert_not_called()

    def test_invalid_local_file(self):
        self.target.parent.mkdir()
        for raw in (b"", b"\xff", b"{}", b"[{}]", b"[]" + b" " * 2_000_000,
                    b'[{"id":"X","title":"T","abstract":"A","url":"file:///x"}]'):
            self.target.write_bytes(raw)
            with self.assertRaises(ValueError):
                list_papers(self.root, DAY, set())
            with self.assertRaises(ValueError):
                fetch_arxiv(self.root, DAY, ["cs.CV"])
            self.assertEqual(self.target.read_bytes(), raw)
        self.open.assert_not_called()

    def test_no_cache_on_api_errors(self):
        for binary in (b"bad xml", b"<html/>", feed("invalid"), b"<!DOCTYPE xml>"):
            self.open.return_value = io.BytesIO(binary)
            with patch("pra.papers._next_request", 0), self.assertRaises(ValueError):
                fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.assertFalse(self.target.exists())

    def test_network_failures(self):
        self.open.side_effect = TimeoutError()
        with self.assertRaisesRegex(RuntimeError, "超时"):
            fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.open.side_effect = HTTPError("url", 429, "busy", None, None)
        with patch("pra.papers._next_request", 0), self.assertRaisesRegex(RuntimeError, "429"):
            fetch_arxiv(self.root, DAY, ["cs.CV"])
        self.assertFalse(self.target.exists())
