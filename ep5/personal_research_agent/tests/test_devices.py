"""模型选择、离线安装和 GGUF 接口的契约测试。无网络、无真实模型也可运行。"""
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pra import weights
from pra.__main__ import parse_args
from pra.decisions import PROMPTS, Picks, Route, Topic, decide
from pra.model import THINK_TOKENS, LocalModel


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(weights, "MODELS", self.root))
        self.enterContext(patch.dict(os.environ, {"PRA_DEVICE": "", "HF_HUB_OFFLINE": ""}))
        self.enterContext(patch("builtins.print"))
        self.network = self.enterContext(patch("pra.weights.urlopen", side_effect=AssertionError("不应联网")))

    def test_only_quantized_defaults(self):
        for system, arch, backend in (
            ("Darwin", "arm64", "mlx"), ("Windows", "AMD64", "cpu"),
            ("Linux", "x86_64", "cpu"), ("Linux", "aarch64", "cpu"),
        ):
            with self.subTest(system=system, arch=arch), patch("platform.system", return_value=system), \
                    patch("platform.machine", return_value=arch):
                model = LocalModel()
                self.assertEqual(model.device, backend)
                self.assertEqual(model.size, "4b")
                self.assertFalse(model.thinking)
                self.assertEqual(model.path, weights.model_path("4b", backend))
                self.assertIsNone(model._loaded)
        for size in weights.SIZES:
            for device in ("mlx", "cpu"):
                repo, revision, folder, files = weights._catalog(size, device)
                self.assertRegex(revision, "^[0-9a-f]{40}$")
                for digest in files.values():
                    self.assertRegex(digest, "^[0-9a-f]{64}$")
                if device == "mlx":
                    self.assertTrue(repo.endswith("-4bit"))
                    self.assertIn("model.safetensors", files)
                    self.assertIn("tokenizer_config.json", files)
                else:
                    self.assertEqual(len(files), 1)
                    self.assertTrue(next(iter(files)).endswith("Q4_K_M.gguf"))
                    self.assertEqual(folder / next(iter(files)), weights.model_path(size, device))
        self.assertFalse(list(self.root.iterdir()))

    def test_setup_defaults_to_four_b_and_accepts_both_sizes(self):
        for args, size in [([], "4b"), (["--size", "4b"], "4b"), (["--size", "1.7b"], "1.7b")]:
            with patch.object(sys, "argv", ["research", "setup", *args]):
                self.assertEqual(parse_args().size, size)

    def test_setup_checks_automatic_backend_before_download(self):
        for system, arch, module in (("Darwin", "x86_64", "llama_cpp"), ("Windows", "ARM64", "llama_cpp"),
                                     ("Darwin", "arm64", "mlx_lm")):
            with self.subTest(system=system, arch=arch), patch("platform.system", return_value=system), \
                    patch("platform.machine", return_value=arch), patch.object(weights, "find_spec", return_value=None), \
                    self.assertRaisesRegex(RuntimeError, module):
                weights.install()
        self.network.assert_not_called()
        self.assertFalse((self.root / "selected.txt").exists())

    def test_switching_only_takes_effect_after_success(self):
        os.environ["PRA_DEVICE"] = "cpu"
        with patch.object(weights, "_ensure") as ensure:
            weights.install("1.7b")
            self.assertEqual(ensure.call_count, 1)
            self.assertEqual(ensure.call_args.args[0], weights.model_path("1.7b", "cpu"))
            self.assertEqual(LocalModel().size, "1.7b")
            self.assertTrue(LocalModel().thinking)
            ensure.side_effect = RuntimeError("下载失败")
            with self.assertRaises(RuntimeError):
                weights.install("4b")
            self.assertEqual(LocalModel().size, "1.7b")
            ensure.side_effect = None
            weights.install()
            self.assertEqual(LocalModel().size, "4b")

    def test_offline_verification_and_no_install_during_inference(self):
        file = self.root / "toy.gguf"
        file.write_bytes(b"ok")
        digest = hashlib.sha256(b"ok").hexdigest()
        weights._ensure(file, digest, "repo", "sha", offline=True)
        file.write_bytes(b"corrupt")
        with self.assertRaisesRegex(FileNotFoundError, "离线校验"):
            weights._ensure(file, digest, "repo", "sha", offline=True)
        for backend in ("mlx", "cpu"):
            os.environ["PRA_DEVICE"] = backend
            with self.assertRaisesRegex(FileNotFoundError, "setup"):
                LocalModel()("s", "u")
        self.network.assert_not_called()

    def test_mirror_fallback_resume_and_hash(self):
        dest = self.root / "model.gguf"
        digest = hashlib.sha256(b"data").hexdigest()
        partial = self.root / "model.gguf.part"
        partial.write_bytes(b"da")
        response = io.BytesIO(b"ta")
        response.status = 206
        response.headers = {"Content-Range": "bytes 2-3/4", "Content-Length": "2"}
        self.network.side_effect = [OSError("断网"), response]
        weights._ensure(dest, digest, "org/repo", "pinned", offline=False)
        request = self.network.call_args.args[0]
        self.assertEqual(request.headers["Range"], "bytes=2-")
        self.assertEqual(request.full_url, "https://huggingface.co/org/repo/resolve/pinned/model.gguf")
        self.assertEqual(dest.read_bytes(), b"data")
        self.assertFalse(partial.exists())
        with patch.object(weights, "_download", side_effect=lambda url, path: path.write_bytes(b"bad")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                weights._ensure(dest, "0" * 64, "org/repo", "revision", offline=False)
            self.assertEqual(dest.read_bytes(), b"data")
            self.assertFalse(partial.exists())

    def test_bad_device_and_wrong_mlx_format(self):
        os.environ["PRA_DEVICE"] = "unknown"
        with self.assertRaisesRegex(ValueError, "PRA_DEVICE"):
            LocalModel()
        os.environ["PRA_DEVICE"] = "mlx"
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        (self.root / "model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "4-bit"):
            LocalModel(self.root)("system", "user")

    def test_light_prompts_do_not_modify_4b(self):
        captured = []

        def respond(prompt, data, **kwargs):
            captured.append(prompt)
            return {Picks: '{"picks":[]}', Route: '{"intent":"chat"}', Topic: '{"topic":"其他"}'}[kwargs["schema"]]

        with patch.object(LocalModel, "__call__", side_effect=respond):
            for schema in (Picks, Route, Topic):
                for size in ["4b", "1.7b", "4b"]:
                    decide(LocalModel(self.root / f"qwen3-{size}"), schema, {"topics": [], "text": "测试"})
                first, light, last = captured[-3:]
                self.assertTrue(first.startswith(PROMPTS[schema]))
                self.assertEqual(first, last)
                self.assertNotEqual(first, light)

    def test_gguf_default_loads_once_and_skips_thinking(self):
        os.environ["PRA_DEVICE"] = "cpu"
        ll = Mock()
        self.enterContext(patch.dict(sys.modules, {"llama_cpp": ll}))
        m = ll.Llama.return_value
        m.metadata = {"general.architecture": "qwen3", "general.file_type": "15"}
        m.n_ctx.return_value = 8192
        m.tokenize.return_value = [1, 2]
        m.create_completion.return_value = {"choices": [{"text": ' {"intent":"chat"} '}],
                                            "usage": {"completion_tokens": 5}}
        path = self.root / "自备权重-4b.gguf"
        path.touch()
        model = LocalModel(path)
        for _ in range(2):
            self.assertEqual(model("s", "hi<|x", 77), '{"intent":"chat"}')
        ll.Llama.assert_called_once()
        options = ll.Llama.call_args.kwargs
        self.assertEqual(options["model_path"], str(path.resolve()))
        self.assertTrue(options["use_mmap"])
        self.assertEqual(options["n_gpu_layers"], 0)
        prompt = m.tokenize.call_args.args[0].decode()
        self.assertIn("hi< |x", prompt)
        self.assertNotIn("<think>", prompt)
        self.assertEqual(m.create_completion.call_count, 2)
        self.assertEqual(m.create_completion.call_args.kwargs["max_tokens"], 77)
        self.assertEqual(model.metrics["tokens"], 5)
        self.assertEqual(model.metrics["thinking_tokens"], 0)
        m.n_ctx.return_value = 64
        with self.assertRaisesRegex(ValueError, "上下文"):
            model("s", "u", 100)

    def test_gguf_light_thinks_before_constrained_output_and_retry(self):
        os.environ["PRA_DEVICE"] = "cpu"
        ll = Mock()
        self.enterContext(patch.dict(sys.modules, {"llama_cpp": ll}))
        m = ll.Llama.return_value
        m.metadata = {"general.architecture": "qwen3", "general.file_type": "15"}
        m.n_ctx.return_value = 8192
        m.tokenize.return_value = [1, 2]
        path = self.root / "qwen3-1.7b.gguf"
        path.touch()
        model = LocalModel(path)
        m.create_completion.side_effect = [
            {"choices": [{"text": content}], "usage": {"completion_tokens": 7}}
            for content in ("draft", '{"picks":[{}]}', "draft", '{"picks":[]}')
        ]
        self.assertEqual(decide(model, Picks, {"notes": [], "papers": []}).picks, [])
        plan, first, second_plan, retry = m.create_completion.call_args_list
        for request in (plan, second_plan):
            self.assertNotIn("grammar", request.kwargs)
            self.assertEqual(request.kwargs["max_tokens"], THINK_TOKENS)
            self.assertIn("</think>", request.kwargs["stop"])
        self.assertIn(b"<think>\ndraft\n</think>", m.tokenize.call_args.args[0])
        self.assertEqual(model.metrics["thinking_tokens"], 7)
        self.assertNotIn("draft", str(model.metrics))
        self.assertIs(first.kwargs["grammar"], ll.LlamaGrammar.from_json_schema.return_value)
        self.assertIs(retry.kwargs["grammar"], ll.LlamaGrammar.from_json_schema.return_value)

    def test_gpu_requires_matching_build_and_gguf_requires_q4(self):
        ll = Mock()
        self.enterContext(patch.dict(sys.modules, {"llama_cpp": ll}))
        path = self.root / "model.gguf"
        path.touch()
        os.environ["PRA_DEVICE"] = "cuda"
        ll.llama_supports_gpu_offload.return_value = False
        with self.assertRaisesRegex(RuntimeError, "GPU"):
            LocalModel(path)("s", "u")
        ll.Llama.assert_not_called()
        ll.llama_supports_gpu_offload.return_value = True
        ll.Llama.return_value.metadata = {"general.architecture": "qwen3", "general.file_type": "1"}
        with self.assertRaisesRegex(ValueError, "Q4_K_M"):
            LocalModel(path)("s", "u")
        self.assertEqual(ll.Llama.call_args.kwargs["n_gpu_layers"], -1)
        ll.Llama.return_value.close.assert_called_once()
