"""Unified RLVR verifiable reward plugin for ms-swift GRPO (Math / IFEval / Python Code).

Automatically uses prlimit + Bubblewrap + seccomp when /usr/bin/bwrap is available on the host,
and falls back cleanly to prlimit + seccomp inside minimal Docker containers where bwrap is absent.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any, List, Optional

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from ifeval_verifier import verify_ifeval
from swift.rewards.orm import ORM, orms

_HAS_BWRAP = Path("/usr/bin/bwrap").is_file()
_PRLIMIT = shutil.which("prlimit") or "/usr/bin/prlimit"
_HAS_PRLIMIT = Path(_PRLIMIT).is_file()
_SANDBOX_PY = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
_LIB64_BIND = ["--ro-bind", "/lib64", "/lib64"] if Path("/lib64").exists() else []

_BWRAP_CMD = [
    _PRLIMIT, "--as=1073741824", "--cpu=6", "--fsize=65536", "--nofile=64", "--core=0", "--",
    "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
    "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", *_LIB64_BIND,
    "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv",
    "--", _SANDBOX_PY, "-I", "-B", "-c",
]

_CONTAINER_CMD = (
    [_PRLIMIT, "--as=1073741824", "--cpu=6", "--fsize=65536", "--nofile=64", "--core=0", "--"]
    if _HAS_PRLIMIT else []
) + [_SANDBOX_PY, "-I", "-B", "-c"]

_HARNESS = """
import ctypes
import errno
import sys
try:
    s = ctypes.CDLL("libseccomp.so.2")
    s.seccomp_init.argtypes = (ctypes.c_uint32,)
    s.seccomp_init.restype = ctypes.c_void_p
    s.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    s.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    s.seccomp_load.argtypes = (ctypes.c_void_p,)
    s.seccomp_release.argtypes = (ctypes.c_void_p,)
    allow = 0x7fff0000
    deny = 0x00050000 | errno.EPERM
    policy = s.seccomp_init(allow)
    if policy:
        for name in (b"clone", b"clone3", b"fork", b"vfork", b"execve", b"execveat"):
            syscall = s.seccomp_syscall_resolve_name(name)
            if syscall >= 0:
                s.seccomp_rule_add(policy, deny, syscall, 0)
        s.seccomp_load(policy)
        s.seccomp_release(policy)
except OSError:
    pass
marker = sys.argv[1]
code = compile(sys.stdin.buffer.read(), "<candidate>", "exec")
exec(code, {"__name__": "__main__"})
print(marker)
"""


def _extract_last_boxed(text: str) -> Optional[str]:
    starts = [m.end() for m in re.finditer(r"\\boxed\{", text)]
    if not starts:
        return None
    start = starts[-1]
    depth = 1
    for m in re.finditer(r"(?<!\\)[{}]", text[start:]):
        depth += 1 if m.group() == "{" else -1
        if depth == 0:
            return text[start:start + m.start()].strip()
    return None


def _normalize_number(s: str) -> Optional[float]:
    s = s.strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").rstrip(".")
    try:
        return float(s)
    except Exception:
        return None


def verify_math(completion: str, ground_truth: str) -> float:
    """Verify mathematical equivalence using math_verify with boxed / answer extraction."""
    if not completion or ground_truth is None:
        return 0.0
    gt_str = str(ground_truth).strip()
    if not gt_str:
        return 0.0

    cand = _extract_last_boxed(completion)
    if cand is None:
        m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        if m:
            cand = m.group(1).strip()
    if cand is None:
        m = re.findall(r"(?:####|The final answer is|So the answer is|ANSWER:)\s*([^\n]+)", completion, re.IGNORECASE)
        if m:
            cand = m[-1].strip().rstrip(".")
            boxed_inner = _extract_last_boxed(cand)
            if boxed_inner is not None:
                cand = boxed_inner

    if cand is not None:
        if cand.strip() == gt_str:
            return 1.0
        n_cand = _normalize_number(cand)
        n_gt = _normalize_number(gt_str)
        if n_cand is not None and n_gt is not None:
            if abs(n_cand - n_gt) <= 1e-6 * max(1.0, abs(n_gt)):
                return 1.0

    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import LatexExtractionConfig, parse, verify

        gt_expr = gt_str if ("$" in gt_str or "\\boxed" in gt_str) else f"${gt_str}$"
        gold_parsed = parse(gt_expr, extraction_mode="first_match")
        if not gold_parsed:
            gold_parsed = parse(gt_str, extraction_mode="first_match")
        if not gold_parsed:
            return 0.0

        if cand is not None:
            cand_expr = cand if ("$" in cand or "\\boxed" in cand) else f"${cand}$"
            pred_parsed = parse(cand_expr, extraction_mode="first_match")
            if pred_parsed and verify(gold_parsed, pred_parsed):
                return 1.0

        pred_parsed = parse(
            completion,
            extraction_config=[
                LatexExtractionConfig(
                    normalization_config=NormalizationConfig(
                        nits=False,
                        malformed_operators=False,
                        basic_latex=True,
                        boxed=True,
                        units=True,
                    ),
                    boxed_match_priority=0,
                    try_extract_without_anchor=False,
                )
            ],
            extraction_mode="first_match",
        )
        if pred_parsed and verify(gold_parsed, pred_parsed):
            return 1.0
    except Exception:
        pass
    return 0.0


_LEADING_EMPTY_THINK_RE = re.compile(r"^\s*<think>\s*</think>\s*", flags=re.DOTALL)


def _strip_empty_think(text: str) -> str:
    """Strip leading empty Qwen3 non-thinking prefix (<think>\\n\\n</think>\\n\\n) before scoring."""
    if not text:
        return ""
    return _LEADING_EMPTY_THINK_RE.sub("", text, count=1)


def extract_python_code(completion: str) -> str:
    """Extract Python code block from model completion (preferring last ```python block)."""
    completion = _strip_empty_think(completion)
    if not completion:
        return ""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    generic = re.findall(r"```\s*\n(.*?)```", completion, flags=re.DOTALL)
    if generic:
        return generic[-1].strip()
    stripped = completion.strip()
    if re.match(r"^(?:import |from |def |class )", stripped):
        return stripped
    return ""


def verify_code(completion: str, ground_truth: str, timeout: float = 4.0) -> float:
    """Execute extracted Python code + test assertions inside an isolated sandbox."""
    code = extract_python_code(completion)
    if not code or not ground_truth:
        return 0.0
    try:
        tests = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except Exception:
        return 0.0
    if isinstance(tests, str):
        tests = [tests]
    if not isinstance(tests, list) or not tests:
        return 0.0

    prelude = "from typing import *\nimport math, collections, itertools, functools, heapq, bisect, re, string, json\n"
    program = prelude + code + "\n\n" + "\n".join(str(t) for t in tests) + "\n"
    marker = secrets.token_hex(24).encode()
    cmd = (_BWRAP_CMD if _HAS_BWRAP else _CONTAINER_CMD) + [_HARNESS, marker.decode()]

    with tempfile.TemporaryDirectory() as workdir, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.run(
                cmd,
                input=program.encode("utf-8", errors="replace"),
                stdout=stdout,
                stderr=stderr,
                cwd=workdir,
                env={} if not _HAS_BWRAP else None,
                timeout=timeout,
                check=False,
            )
            stdout.seek(0)
            if proc.returncode == 0 and marker in stdout.read(65536).splitlines():
                return 1.0
        except subprocess.TimeoutExpired:
            return 0.0
        except Exception:
            return 0.0
    return 0.0


def _score_one(completion: str, domain: str, gt: Any) -> float:
    completion = _strip_empty_think(completion)
    d = str(domain or "").strip().lower()
    if d in ("math", "gsm8k"):
        return verify_math(completion, gt)
    if d == "ifeval":
        return verify_ifeval(completion, gt)
    if d == "code":
        return verify_code(completion, gt)
    return 0.0


class RLVRAccuracyORM(ORM):
    """Domain-routed RLVR accuracy verifier across Math, IFEval, and Python Code."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self.max_workers = int(os.environ.get("EP3_REWARD_WORKERS", "8"))

    def __call__(self, completions: List[str], rlvr_domain: Optional[List[str]] = None,
                 ground_truth: Optional[List[Any]] = None, **kwargs) -> List[float]:
        n = len(completions)
        domains = rlvr_domain if rlvr_domain is not None else kwargs.get("dataset")
        if domains is None:
            domains = ["math"] * n
        if ground_truth is None:
            ground_truth = kwargs.get("solution") or [""] * n

        if n > 1 and any(str(d).lower() == "code" for d in domains):
            with ThreadPoolExecutor(max_workers=min(self.max_workers, n)) as pool:
                return list(pool.map(_score_one, completions, domains, ground_truth))
        return [_score_one(c, d, g) for c, d, g in zip(completions, domains, ground_truth)]


class RLVRFormatORM(ORM):
    """Lightweight format shaping reward: \\boxed{} for math, fenced python block for code."""

    def __call__(self, completions: List[str], rlvr_domain: Optional[List[str]] = None, **kwargs) -> List[float]:
        n = len(completions)
        domains = rlvr_domain if rlvr_domain is not None else kwargs.get("dataset")
        if domains is None:
            domains = ["math"] * n
        rewards = []
        for comp, d in zip(completions, domains):
            comp = _strip_empty_think(comp)
            dom = str(d or "").strip().lower()
            if dom in ("math", "gsm8k"):
                rewards.append(1.0 if _extract_last_boxed(comp) is not None else 0.0)
            elif dom == "code":
                rewards.append(1.0 if extract_python_code(comp) else 0.0)
            else:
                rewards.append(1.0 if (comp and comp.strip()) else 0.0)
        return rewards


orms["rlvr_accuracy"] = RLVRAccuracyORM
orms["rlvr_format"] = RLVRFormatORM


def self_test():
    orm = RLVRAccuracyORM()
    assert verify_math(r"Step 1... Therefore \boxed{42}.", "42") == 1.0
    assert verify_math(r"Result is $\boxed{\frac{1}{2}}$", "0.5") == 1.0
    assert verify_math("So the answer is 1,104.", "1104") == 1.0
    assert verify_math(r"Final \boxed{44\%}", "44") == 1.0
    assert verify_math(r"Final \boxed{99}", "42") == 0.0

    if_gt = json.dumps({"func_name": "validate_lowercase"})
    assert verify_ifeval("all lowercase ok", if_gt) == 1.0
    assert verify_ifeval("Has Capital", if_gt) == 0.0

    code_gt = json.dumps(["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
    assert verify_code("```python\ndef add(a, b):\n    return a + b\n```", code_gt) == 1.0
    assert verify_code("```python\ndef add(a, b):\n    return a - b\n```", code_gt) == 0.0
    assert verify_code("```python\ndef add(a, b):\n    while True: pass\n```", code_gt, timeout=1.0) == 0.0

    sec_code = (
        "```python\n"
        "import os\n"
        "def add(a, b):\n"
        "    try:\n"
        "        os.fork()\n"
        "        return -999\n"
        "    except PermissionError:\n"
        "        return a + b\n"
        "```"
    )
    assert verify_code(sec_code, code_gt) == 1.0

    # Verify leading empty <think> prefix does not break raw Python code or strict IFEval constraints
    think_prefix = "<think>\n\n</think>\n\n"
    assert _score_one(think_prefix + "def add(a, b):\n    return a + b", "code", code_gt) == 1.0
    assert _score_one(think_prefix + "ALL UPPERCASE OK", "ifeval", json.dumps({"func_name": "validate_uppercase"})) == 1.0
    assert _score_one(think_prefix + '{"ok": true}', "ifeval", json.dumps({"func_name": "validate_json_format"})) == 1.0
    assert _score_one(think_prefix + '"quoted text"', "ifeval", json.dumps({"func_name": "validate_quotation"})) == 1.0

    scores = orm(
        completions=[
            r"Answer is \boxed{8}",
            "all lowercase response",
            "```python\ndef add(a, b):\n    return a + b\n```",
            "```python\ndef add(a, b):\n    return 0\n```",
        ],
        rlvr_domain=["math", "ifeval", "code", "code"],
        ground_truth=["8", if_gt, code_gt, code_gt],
    )
    assert scores == [1.0, 1.0, 1.0, 0.0], scores
    mode = "bwrap+seccomp" if _HAS_BWRAP else "prlimit+seccomp"
    print(f"rlvr_rewards self-test passed (Math + IFEval + Code {mode} sandbox verified)", flush=True)


if __name__ == "__main__":
    self_test()
