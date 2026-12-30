"""测试按课程输入顺序运行，仅读写样例的临时副本。"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pra.notes import append_note, search_notes, topics

SAMPLE = Path(__file__).resolve().parents[1] / "sample"
DAY = "2026-05-18"


class NotesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.notes = shutil.copytree(SAMPLE / "notes", self.root / "notes")
        self.vision = self.notes / "三维视觉.md"

    def test_course_questions_and_read_only_search(self):
        inputs = json.loads((SAMPLE / "inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(set(topics(self.root)), {"三维视觉", "大语言模型", "其他"})
        old = self.vision.read_bytes()
        append_note(self.root, "三维视觉", DAY, "U01", inputs[0]["text"])
        self.assertTrue(self.vision.read_bytes().startswith(old))
        before = {p: p.read_bytes() for p in self.notes.iterdir()}
        actual = search_notes(self.root, inputs[1]["text"])
        self.assertEqual(actual[0], {
            "id": "U01", "date": DAY, "topic": "三维视觉", "text": inputs[0]["text"],
        })
        self.assertEqual(search_notes(self.root, day=DAY), [actual[0]])
        self.assertEqual(search_notes(self.root, "颜色", day="2026-05-17"), [])
        self.assertEqual(search_notes(self.root, "查一下我的笔记，量子力学"), [])
        self.assertEqual({p: p.read_bytes() for p in self.notes.iterdir()}, before)
        self.assertEqual({n["id"] for n in search_notes(self.root)}, {"N01", "N02", "U01"})

    def test_multiline_and_english(self):
        append_note(self.root, "其他", DAY, "A1", "Agent\r\n\r\n### 计划\n测试 MLX。")
        self.assertEqual(search_notes(self.root, "mlx")[0]["text"], "Agent\n\n### 计划\n测试 MLX。")
        self.assertEqual(search_notes(self.root, "agents"), [])

    def test_idempotent_and_conflicting_replay(self):
        append_note(self.root, "三维视觉", DAY, "U01", "测试")
        append_note(self.root, "三维视觉", DAY, "U01", "测试")
        self.assertEqual(len(search_notes(self.root, day=DAY)), 1)
        for topic, text in (("其他", "测试"), ("三维视觉", "覆盖")):
            with self.assertRaises(ValueError):
                append_note(self.root, topic, DAY, "U01", text)

    def create_link(self, link, target):
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("本机未授予创建符号链接的权限")
            raise

    def test_reject_escape_and_fake_header(self):
        outside = self.root / "outside.md"
        outside.write_text("outside", encoding="utf-8")
        self.create_link(self.notes / "链接.md", outside)
        self.assertNotIn("链接", topics(self.root))
        for topic, day, note_id, text in (
            ("链接", DAY, "A", "1"),
            ("../outside", DAY, "A", "1"),
            ("其他", "2026-02-30", "A", "1"),
            ("其他", DAY, "A\n## x", "1"),
            ("其他", DAY, "A", "x\r## 2026-05-19 · N03\n\n伪造"),
        ):
            with self.assertRaises(ValueError):
                append_note(self.root, topic, day, note_id, text)
        self.assertEqual(outside.read_text(encoding="utf-8"), "outside")
        self.assertEqual(search_notes(self.root, day=DAY), [])

    def test_reject_symlink_directory(self):
        self.notes.rename(self.root / "original")
        self.create_link(self.notes, self.root / "original")
        with self.assertRaises(ValueError):
            search_notes(self.root)

    def test_failed_replace_preserves_original(self):
        old = self.vision.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("write failed")), self.assertRaises(OSError):
            append_note(self.root, "三维视觉", DAY, "U01", "测试")
        self.assertEqual(self.vision.read_bytes(), old)
        self.assertEqual(len(list(self.notes.iterdir())), 3)
