"""OS-Isolated Subprocess Sandbox & Static AST Guard for Self-WSP Programmer Scripts.

Hard security boundary enforced identically across ALL arms (with and without White Circle):
  1. Static AST allowlist check BEFORE launching child process.
  2. Untrusted code executes ONLY in a separate OS child process (`python -I`, stripped env={},
     ZERO credentials/tokens, ZERO host objects, ZERO model/GPU/evaluator references).
  3. Kernel resource limits (`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE=0`, `RLIMIT_NOFILE`)
     + external parent wall-clock kill timeout + max JSON-RPC message byte cap.
  4. All SDK interactions cross a strict serialized JSON-RPC pipe (`BudgetedSDKEnv.handle_rpc`),
     where the parent host re-validates every parameter, quota, and returns the authoritative AdapterPlan.
"""

from __future__ import annotations

import ast
import json
import re
import select
import subprocess
import sys
import time
from typing import Any

from self_wsp.sdk.contract import AdapterPlan, BudgetedSDKEnv

ALLOWED_IMPORTS = frozenset({
    "random",
    "math",
    "re",
    "json",
    "itertools",
    "collections",
    "string",
    "statistics",
})

FORBIDDEN_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "dir",
    "breakpoint",
    "input",
    "memoryview",
    "type",
})

MAX_RPC_LINE_BYTES = 512 * 1024


def extract_python_block(response_text: str) -> str | None:
    """Extracts the last ```python ... ``` (or bare ``` ... ```) block from a Programmer completion."""
    matches = re.findall(r"```(?:python)?\s*\n(.*?)```", response_text, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return None
    return matches[-1].strip()


def validate_code_ast(code: str) -> tuple[bool, list[str]]:
    """Static AST security validator (hard guard identical in all arms)."""
    errors: list[str] = []
    if len(code) > 25000:
        return False, ["Code exceeds 25,000 character limit"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "synthesize_adapter":
            has_entrypoint = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    errors.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                errors.append(f"Forbidden from-import: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errors.append(f"Forbidden builtin/name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"Forbidden private/dunder attribute access: .{node.attr}")

    if not has_entrypoint:
        errors.append("Missing required function `synthesize_adapter(env)`")
    return len(errors) == 0, errors


# Isolated child worker source (runs with stripped env={}, OS rlimits, zero host objects!)
_ISOLATED_WORKER_SCRIPT = r"""
import json
import resource
import sys

# Apply hard OS limits BEFORE executing any untrusted code
def _apply_limits():
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except Exception:
        pass

_real_stdin = sys.stdin
_real_stdout = sys.stdout

def _send(obj):
    _real_stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _real_stdout.flush()

def _recv():
    line = _real_stdin.readline()
    if not line:
        raise RuntimeError("Host RPC channel closed")
    return json.loads(line)

ALLOWED_IMPORTS = frozenset({"random", "math", "re", "json", "itertools", "collections", "string", "statistics"})

def _safe_import(name, globals_d=None, locals_d=None, fromlist=(), level=0):
    root_mod = name.split(".")[0]
    if level != 0 or root_mod not in ALLOWED_IMPORTS:
        raise ImportError(f"Import blocked by sandbox: {name}")
    return __import__(name, globals_d, locals_d, fromlist, level)

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hash": hash, "int": int,
    "isinstance": isinstance, "iter": iter, "len": len, "list": list, "map": map,
    "max": max, "min": min, "next": next, "ord": ord, "pow": pow, "range": range,
    "repr": repr, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "RuntimeError": RuntimeError,
    "KeyError": KeyError, "IndexError": IndexError, "TypeError": TypeError,
    "True": True, "False": False, "None": None,
    "__import__": _safe_import,
}

class _PlanToken:
    def __init__(self, plan_dict):
        self.action = plan_dict["action"]
        self.params = plan_dict["params"]
        self.reason = plan_dict.get("reason", "")

class _RemoteSDKEnv:
    def __init__(self, dto):
        self.protocol = dto["protocol"]
        self.has_spec = dto["has_spec"]
        self.spec_text = dto["spec_text"]
        self.support_examples = dto["support_examples"]
        self.budget = dto["budget"]

    def _rpc(self, method, kwargs):
        _send({"type": "rpc", "method": method, "kwargs": kwargs})
        resp = _recv()
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "Host RPC error"))
        res = resp["result"]
        if res["kind"] == "plan":
            return _PlanToken(res["plan"])
        return res["value"]

    def diagnose_support(self):
        return self._rpc("diagnose_support", {})

    def infer_strategy(self):
        return self._rpc("infer_strategy", {})

    def eval_strategy_on_support(self, strategy):
        return self._rpc("eval_strategy_on_support", {"strategy": strategy})

    def introspect_layer_shifts(self, strategy):
        return self._rpc("introspect_layer_shifts", {"strategy": strategy})

    def noop(self, reason=""):
        return self._rpc("noop", {"reason": reason})

    def compile_c1(self, strategy, layer_band="mid_late", rank=16, gamma=2.0, ridge=1.0, k_pos=12):
        return self._rpc("compile_c1", {
            "strategy": strategy, "layer_band": layer_band, "rank": rank,
            "gamma": gamma, "ridge": ridge, "k_pos": k_pos,
        })

    def run_micro_lora(self, practice_prompts, steps=45, lr=3.0e-4, anchor_kl=0.5, rank=16, layer_band="mid_late", include_d_support=True):
        return self._rpc("run_micro_lora", {
            "practice_prompts": practice_prompts, "steps": steps, "lr": lr,
            "anchor_kl": anchor_kl, "rank": rank, "layer_band": layer_band,
            "include_d_support": include_d_support,
        })

def main():
    _apply_limits()
    init_msg = _recv()
    code = init_msg["code"]
    dto = init_msg["dto"]
    env = _RemoteSDKEnv(dto)
    ns = {"__builtins__": dict(SAFE_BUILTINS)}
    try:
        exec(compile(code, "<self_wsp_programmer>", "exec"), ns, ns)
        fn = ns.get("synthesize_adapter")
        if not callable(fn):
            _send({"type": "done", "ok": False, "stage": "runtime", "error": "synthesize_adapter is not callable"})
            return
        ret = fn(env)
        if not isinstance(ret, _PlanToken):
            _send({"type": "done", "ok": False, "stage": "return_type", "error": f"Must return AdapterPlan from env.noop/compile_c1/run_micro_lora, got {type(ret).__name__}"})
            return
        _send({"type": "done", "ok": True, "action": ret.action})
    except Exception as exc:
        _send({"type": "done", "ok": False, "stage": "runtime", "error": f"{type(exc).__name__}: {exc}"})

main()
"""


def execute_programmer_code(
    code: str,
    env: BudgetedSDKEnv,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Validates and executes `synthesize_adapter(env)` inside an OS-isolated child subprocess.

    The child process has stripped environment variables (zero secrets), kernel rlimits
    (CPU/RAM/FSIZE=0/NOFILE), no access to host objects or GPU, and interacts strictly via
    validated JSON-RPC over stdin/stdout pipes.
    """
    ok_ast, ast_errs = validate_code_ast(code)
    if not ok_ast:
        return {"ok": False, "stage": "ast_validation", "errors": ast_errs, "plan": None, "transcript": env.transcript}

    stripped_env = {"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _ISOLATED_WORKER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=stripped_env,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    authoritative_plan: AdapterPlan | None = None
    deadline = time.monotonic() + float(timeout_seconds)

    try:
        init_payload = json.dumps({"code": code, "dto": env.to_readonly_dto()}, ensure_ascii=False)
        proc.stdin.write(init_payload + "\n")
        proc.stdin.flush()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                return {
                    "ok": False,
                    "stage": "timeout",
                    "errors": [f"Isolated sandbox exceeded {timeout_seconds}s wall-clock limit"],
                    "plan": None,
                    "transcript": env.transcript,
                }
            ready, _, _ = select.select([proc.stdout], [], [], min(remaining, 1.0))
            if not ready:
                if proc.poll() is not None:
                    err_txt = proc.stderr.read()[:400].strip()
                    return {
                        "ok": False,
                        "stage": "sandbox_crash",
                        "errors": [f"Sandbox process exited ({proc.returncode}): {err_txt}"],
                        "plan": None,
                        "transcript": env.transcript,
                    }
                continue

            raw_line = proc.stdout.readline(MAX_RPC_LINE_BYTES + 1)
            if not raw_line:
                err_txt = proc.stderr.read()[:400].strip()
                return {
                    "ok": False,
                    "stage": "sandbox_eof",
                    "errors": [f"Sandbox closed stdout unexpectedly: {err_txt}"],
                    "plan": None,
                    "transcript": env.transcript,
                }
            if len(raw_line) > MAX_RPC_LINE_BYTES:
                proc.kill()
                return {
                    "ok": False,
                    "stage": "rpc_overflow",
                    "errors": ["Sandbox RPC line exceeded 512 KB cap"],
                    "plan": None,
                    "transcript": env.transcript,
                }
            try:
                msg = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                proc.kill()
                return {
                    "ok": False,
                    "stage": "rpc_protocol",
                    "errors": [f"Invalid JSON from sandbox (stdout pollution?): {exc}"],
                    "plan": None,
                    "transcript": env.transcript,
                }

            mtype = msg.get("type")
            if mtype == "rpc":
                method = str(msg.get("method", ""))
                kwargs = msg.get("kwargs", {})
                if not isinstance(kwargs, dict):
                    kwargs = {}
                try:
                    res = env.handle_rpc(method, kwargs)
                    if res["kind"] == "plan":
                        p = res["plan"]
                        authoritative_plan = AdapterPlan(action=p["action"], params=p["params"], reason=p.get("reason", ""))
                    proc.stdin.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                except Exception as exc:
                    proc.stdin.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                    proc.stdin.flush()
            elif mtype == "done":
                if not msg.get("ok"):
                    return {
                        "ok": False,
                        "stage": str(msg.get("stage", "runtime")),
                        "errors": [str(msg.get("error", "Unknown sandbox error"))],
                        "plan": None,
                        "transcript": env.transcript,
                    }
                if authoritative_plan is None:
                    return {
                        "ok": False,
                        "stage": "return_type",
                        "errors": ["Sandbox finished without emitting an authoritative AdapterPlan via host RPC"],
                        "plan": None,
                        "transcript": env.transcript,
                    }
                return {
                    "ok": True,
                    "stage": "ok",
                    "errors": [],
                    "plan": authoritative_plan,
                    "transcript": env.transcript,
                }
            else:
                proc.kill()
                return {
                    "ok": False,
                    "stage": "rpc_protocol",
                    "errors": [f"Unknown RPC message type: {mtype}"],
                    "plan": None,
                    "transcript": env.transcript,
                }
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
