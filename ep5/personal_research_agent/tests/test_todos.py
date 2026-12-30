"""验证简报只从笔记原文摘录行动计划。"""
import unittest

from pra.research import _note_todos


class TodoTests(unittest.TestCase):
    def test_empty_or_invented_todos_fall_back_to_original_sentences(self):
        text = "今天测得 25 度。明天要用 1.5 秒的采样间隔重测。\n我想试试另一支探头。"
        for proposed in ([], ["明天要用 2 秒的采样间隔重测"]):
            with self.subTest(proposed=proposed):
                self.assertEqual(_note_todos(text, proposed),
                                 ["明天要用 1.5 秒的采样间隔重测", "我想试试另一支探头"])

    def test_short_note_command_retains_planned_action(self):
        text = "帮我记一下，明天做视角翻转测试。"
        self.assertEqual(_note_todos(text, []), ["明天做视角翻转测试"])
        self.assertEqual(_note_todos("记笔记：明天要检查传感器。", []), ["明天要检查传感器"])
        for ambiguous in ("帮我记一下，明天做测试吗？", "记录一下，明天做的事还没定。", "明天气温会回升。"):
            self.assertEqual(_note_todos(ambiguous, []), [])

    def test_keep_valid_model_excerpts_without_extra_guesses(self):
        text = "周五记录误差。下周要核查传感器。"
        self.assertEqual(_note_todos(text, ["周五记录误差！", "购买新传感器"]), ["周五记录误差"])

    def test_no_fallback_for_ambiguous_or_finished_plans(self):
        for text in ("明天要复测？", "明天要重测吗", "明天要不要复测。", "明天要做的实验已经结束。",
                     "我想试试新方案，但后来取消了。", "昨天说过明天要去采样。", "待办：已完成。"):
            with self.subTest(text=text):
                self.assertEqual(_note_todos(text, []), [])
