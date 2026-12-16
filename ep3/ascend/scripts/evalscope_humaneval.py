"""Isolated HumanEval runner compatible with both host (bwrap+seccomp) and Docker (prlimit+seccomp)."""

from pathlib import Path
import runpy
import secrets
import shutil
import subprocess
import sys
import tempfile

from evalscope.benchmarks.humaneval import utils

_HAS_BWRAP = Path("/usr/bin/bwrap").is_file()
_PRLIMIT = shutil.which("prlimit") or "/usr/bin/prlimit"
_HAS_PRLIMIT = Path(_PRLIMIT).is_file()
_SANDBOX_PY = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
_LIB64_BIND = ["--ro-bind", "/lib64", "/lib64"] if Path("/lib64").exists() else []

_BWRAP_CMD = [
    _PRLIMIT, "--as=1073741824", "--cpu=12", "--fsize=65536", "--nofile=64", "--core=0", "--",
    "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
    "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", *_LIB64_BIND,
    "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv",
    "--", _SANDBOX_PY, "-I", "-B", "-c",
]

_CONTAINER_CMD = (
    [_PRLIMIT, "--as=1073741824", "--cpu=12", "--fsize=65536", "--nofile=64", "--core=0", "--"]
    if _HAS_PRLIMIT else []
) + [_SANDBOX_PY, "-I", "-B", "-c"]

HARNESS = """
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


def check_correctness(problem, completion, timeout, completion_id=None):
    program = problem["prompt"] + completion + "\n" + problem["test"] + "\n" + f'check({problem["entry_point"]})'
    result, passed = "failed", False
    marker = secrets.token_hex(24).encode()
    cmd = (_BWRAP_CMD if _HAS_BWRAP else _CONTAINER_CMD) + [HARNESS, marker.decode()]
    with tempfile.TemporaryDirectory() as workdir, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.run(
                cmd,
                input=program.encode(),
                stdout=stdout,
                stderr=stderr,
                cwd=workdir,
                env={} if not _HAS_BWRAP else None,
                timeout=float(timeout) + 1,
                check=False,
            )
            stdout.seek(0)
            passed = process.returncode == 0 and marker in stdout.read(65536).splitlines()
            if passed:
                result = "passed"
            else:
                stderr.seek(0)
                error = stderr.read(4096).decode("utf-8", errors="replace").strip().splitlines()
                result = error[-1][:300] if error else f"exit code {process.returncode}"
        except subprocess.TimeoutExpired:
            result = "timed out"
    return {"task_id": problem["task_id"], "passed": passed, "result": result, "completion_id": completion_id}


def self_test():
    p = {"task_id": "isolation-test", "prompt": "def f(x):\n", "entry_point": "f",
         "test": "def check(candidate):\n    assert candidate(2) == 3\n"}
    safe = """    import os
    try:
        os.fork()
    except PermissionError:
        pass
    else:
        raise AssertionError("fork was allowed")
    return x + 1
"""
    good = check_correctness(p, safe, 5)
    assert good["passed"], good
    assert not check_correctness(p, "    return x\n", 5)["passed"]
    assert not check_correctness(p, "    __import__('os')._exit(0)\n", 5)["passed"]
    mode = "bwrap+seccomp" if _HAS_BWRAP else "prlimit+seccomp"
    print(f"HumanEval {mode} isolation and pass/fail self-test verified", flush=True)


if __name__ == "__main__":
    self_test()
    if sys.argv[1:] != ["--self-test"]:
        utils.check_correctness = check_correctness
        runpy.run_path(str(Path(sys.executable).with_name("evalscope")), run_name="__main__")
