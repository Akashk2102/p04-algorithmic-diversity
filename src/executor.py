from __future__ import annotations
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


_SANDBOX_RUNNER_TEMPLATE = '''
import builtins
import os
import sys
from pathlib import Path

_ALLOWED_DIR = Path({allowed_dir!r}).resolve()
_orig_open = builtins.open

def _safe_open(file, mode="r", *args, **kwargs):
    # Allow standard descriptors or files strictly inside the temporary sandbox directory
    if isinstance(file, int):
        return _orig_open(file, mode, *args, **kwargs)
    target = Path(file).resolve()
    if any(m in str(mode) for m in ("w", "a", "x", "+")):
        if _ALLOWED_DIR not in target.parents and target != _ALLOWED_DIR:
            raise PermissionError(f"Sandbox blocked write outside workspace: {{target}}")
    return _orig_open(file, mode, *args, **kwargs)

builtins.open = _safe_open

# Block outbound network access inside untrusted generated code
try:
    import socket
    def _blocked(*args, **kwargs):
        raise PermissionError("Sandbox blocked network socket access")
    socket.socket = _blocked
    socket.create_connection = _blocked
except Exception:
    pass

# Apply POSIX CPU / memory / file-descriptor limits when running on Linux/macOS
try:
    import resource
    _mem_bytes = {memory_mb} * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (_mem_bytes, _mem_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_seconds}, {cpu_seconds}))
except Exception:
    pass

_code = Path("solution.py").read_text(encoding="utf-8")
_compiled = compile(_code, "solution.py", "exec")
exec(_compiled, {{"__name__": "__main__"}})
'''


def _sanitized_env() -> dict[str, str]:
    """Strip secrets (such as API keys) before spawning untrusted child code."""
    keep_keys = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG")
    env = {k: os.environ[k] for k in keep_keys if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run_once(code: str, stdin_text: str, timeout_s: float, memory_mb: int = 512) -> dict:
    with tempfile.TemporaryDirectory(prefix="p04_exec_") as td:
        script = Path(td) / "solution.py"
        runner = Path(td) / "_sandbox_runner.py"
        script.write_text(code, encoding="utf-8")
        runner.write_text(
            _SANDBOX_RUNNER_TEMPLATE.format(
                allowed_dir=td,
                memory_mb=memory_mb,
                cpu_seconds=max(1, int(timeout_s) + 1),
            ),
            encoding="utf-8",
        )
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner)],
                input=stdin_text,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                cwd=td,
                env=_sanitized_env(),
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "time_limit_exceeded",
                "stdout": "",
                "stderr": "",
                "runtime_ms": (time.perf_counter() - start) * 1000,
            }
        elapsed = (time.perf_counter() - start) * 1000
        if proc.returncode != 0:
            err_text = proc.stderr or ""
            is_syntax = "SyntaxError" in err_text or "IndentationError" in err_text or "TabError" in err_text
            status = "syntax_or_format_error" if is_syntax else "runtime_error"
            return {"status": status, "stdout": proc.stdout, "stderr": err_text, "runtime_ms": elapsed}
        return {"status": "ok", "stdout": proc.stdout, "stderr": proc.stderr, "runtime_ms": elapsed}


def _normalize_output(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def evaluate_code(code: str, cases: list[dict], timeout_s: float = 3.0, memory_mb: int = 512) -> dict:
    if not cases:
        return {"status": "no_test_cases", "passed": 0, "total": 0, "pass_rate": None}
    passed = 0
    statuses = []
    for case in cases:
        result = _run_once(code, str(case.get("input", "")), timeout_s, memory_mb=memory_mb)
        if result["status"] != "ok":
            statuses.append(result["status"])
            continue
        actual = _normalize_output(result["stdout"])
        expected = _normalize_output(str(case.get("output", "")))
        if actual == expected:
            passed += 1
            statuses.append("passed")
        else:
            statuses.append("wrong_answer")
    if passed == len(cases):
        status = "passed"
    elif any(s == "time_limit_exceeded" for s in statuses):
        status = "time_limit_exceeded"
    elif any(s == "runtime_error" for s in statuses):
        status = "runtime_error"
    elif any(s == "syntax_or_format_error" for s in statuses):
        status = "syntax_or_format_error"
    else:
        status = "wrong_answer"
    return {"status": status, "passed": passed, "total": len(cases), "pass_rate": passed / len(cases), "case_statuses": statuses}
