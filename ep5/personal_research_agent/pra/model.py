"""按需加载本地 4-bit 权重，网页和定时任务串行共享一次加载。"""
import json
import os
import threading
import time
from pathlib import Path

from . import LAUNCHER
from .weights import SIZES, device, installed_size, model_path

# 单独给思考留出空间，避免耗尽最终答案的 token 预算。
THINK_TOKENS = 512


def _mlx_think(model, tokenizer, prompt):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    if not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"
    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
    draft = ""
    count = 0
    for token in stream_generate(model, tokenizer, prompt=prompt, max_tokens=THINK_TOKENS, sampler=sampler):
        draft += token.text
        count = token.generation_tokens
        if "</think>" in draft:
            break
    # 即使达到上限，也从思考块结束处继续生成最终答案。
    return prompt + draft.partition("</think>")[0].rstrip() + "\n</think>\n\n", count


class ModelNotInstalledError(FileNotFoundError):
    """可直接向使用者显示的模型安装指引。"""


class LocalModel:
    def __init__(self, directory=None):
        self.device = device()
        if directory is None:
            self.size = installed_size()
            self.path = model_path(self.size, self.device)
            name = SIZES[self.size]
        else:
            self.path = Path(directory).expanduser().resolve()
            self.size = next((size for size in SIZES if size in self.path.name.lower()), None)
            name = self.path.name
        backend = "MLX 4-bit" if self.device == "mlx" else f"GGUF Q4_K_M · {self.device.upper()}"
        self.name = f"{name} · {backend}"
        self.thinking = self.size == "1.7b"
        if self.thinking:
            self.name += " · 思考模式"
        self._lock = threading.Lock()
        self._loaded = None
        self.metrics = {}

    def _check_path(self):
        if self.device == "mlx":
            config = self.path / "config.json"
            if config.is_file() and any(self.path.glob("*.safetensors")):
                cfg = json.loads(config.read_text(encoding="utf-8"))
                quantization = cfg.get("quantization") or cfg.get("quantization_config") or {}
                if quantization.get("bits") != 4:
                    raise ValueError("请选择 MLX 4-bit 权重目录")
                return
        elif self.path.is_file() and self.path.suffix.lower() == ".gguf":
            return
        expected = "MLX 4-bit 目录" if self.device == "mlx" else "Q4_K_M.gguf 文件"
        raise ModelNotInstalledError(f"未找到本地 {expected}，请运行 {LAUNCHER} setup，或检查 --model 路径，然后重启服务。")

    def __call__(self, system: str, user: str, max_tokens: int = 384, *, schema=None) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user.replace("<|", "< |")}]
        with self._lock:
            if self._loaded is None:
                self._check_path()
            start = time.perf_counter()
            if self.device != "mlx":
                from .gguf import generate, load_weights
                if self._loaded is None:
                    self._loaded = load_weights(self.path, self.device)
                result, count, thought = generate(self._loaded, messages, max_tokens, schema,
                                                  think_tokens=THINK_TOKENS if self.thinking else 0)
                self.metrics = {"seconds": round(time.perf_counter() - start, 3), "tokens": count,
                                "thinking_tokens": thought}
                return result

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            from mlx_lm import load, stream_generate
            if self._loaded is None:
                self._loaded = load(str(self.path), trust_remote_code=False)
            model, tokenizer = self._loaded
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking,
            )
            thought = 0
            if self.thinking:
                prompt, thought = _mlx_think(model, tokenizer, prompt)
            output = []
            first = None
            for token in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
                if first is None:
                    first = time.perf_counter()
                output.append(token.text)
            result = "".join(output).strip()
            if not result:
                raise RuntimeError("模型未返回文字")
            self.metrics = {
                "seconds": round(time.perf_counter() - start, 3),
                "first_token_s": round(first - start, 3),
                "tokens": token.generation_tokens,
                "thinking_tokens": thought,
                "tokens_per_s": round(token.generation_tps, 1),
                "peak_gb": round(token.peak_memory, 2),
            }
            return result
