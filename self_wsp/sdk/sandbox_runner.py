"""Static AST security guard and isolated Python executor for Self-WSP Programmer scripts.

Enforces hard security boundaries identically across both White Circle and no-White-Circle arms:
  - Strict import allowlist (pure stdlib math/random/data only; NO os/sys/torch/network/file I/O).
  - Blocks dunder attribute escapes, eval/exec/open/compile/__import__.
  - Enforces wall-clock timeout via signal alarm.
"""

from __future__ import annotations

import ast
import re
import signal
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

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hash": hash,
    "int": int,
    "isinstance": isinstance,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "True": True,
    "False": False,
    "None": None,
}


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


def _safe_import(name: str, globals_d=None, locals_d=None, fromlist=(), level: int = 0):
    root_mod = name.split(".")[0]
    if level != 0 or root_mod not in ALLOWED_IMPORTS:
        raise ImportError(f"Import blocked by sandbox: {name}")
    return __import__(name, globals_d, locals_d, fromlist, level)


def execute_programmer_code(
    code: str,
    env: BudgetedSDKEnv,
    timeout_seconds: int = 10,
) -> dict[str, Any]:
    """Validates and executes `synthesize_adapter(env)` safely, returning an AdapterPlan or error."""
    ok_ast, ast_errs = validate_code_ast(code)
    if not ok_ast:
        return {"ok": False, "stage": "ast_validation", "errors": ast_errs, "plan": None, "transcript": env.transcript}

    builtins_ns = dict(SAFE_BUILTINS)
    builtins_ns["__import__"] = _safe_import
    exec_ns: dict[str, Any] = {"__builtins__": builtins_ns}

    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"Programmer script exceeded {timeout_seconds}s CPU timeout")

    prev_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(timeout_seconds)
        exec(compile(code, "<self_wsp_programmer>", "exec"), exec_ns, exec_ns)
        fn = exec_ns.get("synthesize_adapter")
        if not callable(fn):
            return {"ok": False, "stage": "runtime", "errors": ["synthesize_adapter is not callable"], "plan": None, "transcript": env.transcript}
        plan = fn(env)
        signal.alarm(0)
    except Exception as exc:
        signal.alarm(0)
        return {"ok": False, "stage": "runtime", "errors": [f"{type(exc).__name__}: {exc}"], "plan": None, "transcript": env.transcript}
    finally:
        signal.signal(signal.SIGALRM, prev_handler)

    if not isinstance(plan, AdapterPlan):
        return {
            "ok": False,
            "stage": "return_type",
            "errors": [f"synthesize_adapter(env) must return an AdapterPlan from env.noop/compile_c1/run_micro_lora, got {type(plan).__name__}"],
            "plan": None,
            "transcript": env.transcript,
        }
    return {"ok": True, "stage": "ok", "errors": [], "plan": plan, "transcript": env.transcript}
