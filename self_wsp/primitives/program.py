"""Interpret a small subset of Python for task-conditioned weight edits.

Only explicit tensor primitives are available. Never execute model text.
Each program acts on one projection at a time with a shared rank budget.
"""

import ast
import math
import re

SPEC = """Write a Python function to edit a frozen Gemma patient for the task below.
Return only code. Use exactly this signature: def edit(H, D):
Use up to six local assignments and a final return. Only the calls listed below
are supported. No imports, attributes, keywords, operators, indexing or loops.
The same function runs separately on each attention output and MLP down
projection in layers 10 through 27. H is a matrix of input activations. D is
the desired output shift from replaying correct teacher traces with and without
the strategy. Rows are aligned. Both are support-only. Return a weight update.
The runtime caps its norm and compresses to rank 16. Preserve unrelated skills.
Available operations (all arguments positional):
center(X) subtract column means. unit(X) normalize each row to length one.
mean(X) repeat column means across rows. clip(X) cap row lengths at the median.
scale(X, factor) multiply by a number from -2 to 2.
add(X,Y) and sub(X,Y) combine matrices of identical shape.
ridge(H,D,regularization,anchor_penalty) fit a weight update with weighted
ridge regression and unrelated anchors. Use regularization 0.01 to 10 and
anchor_penalty 0 to 10. Inputs may be transformed versions of H and D.
outer(H,D) rank-one update mapping mean input toward mean desired shift.
band(update,first,last) keep only layers first through last inclusive.
attn(update) or mlp(update) keep one projection type. skip() makes no edit.
Compose operations to suit the task. A legal example is:
def edit(H, D):
    target = add(scale(D, 0.8), scale(mean(D), 0.2))
    return band(ridge(H, target, 1, 2), 12, 25)
"""

ARITY = dict(center=1, unit=1, mean=1, clip=1, scale=2, add=2, sub=2, ridge=4, outer=2, band=3, attn=1, mlp=1, skip=0)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(text):
    """Reduce the allowlisted syntax to a bounded instruction sequence."""
    require(len(text) <= 4096, "program too long")
    blocks = list(re.finditer(r"```(?:python|py)?\s*(.*?)\s*```", text.strip(), re.S))
    require(len(blocks) <= 1, "multiple code blocks")
    match = blocks[0] if blocks else None
    tree = ast.parse(match[1] if match else text.strip())
    require(len(list(ast.walk(tree))) <= 120 and len(tree.body) == 1, "program size")
    fn = tree.body[0]
    require(isinstance(fn, ast.FunctionDef) and fn.name == "edit", "expected edit")
    require(ast.unparse(fn.args) == "H, D" and not fn.decorator_list and fn.returns is None, "signature")
    require(1 <= len(fn.body) <= 7 and isinstance(fn.body[-1], ast.Return), "return")
    names = {"H", "D"}

    def expr(node):
        if isinstance(node, ast.Name) and node.id in names:
            return node.id
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            require(-32 <= node.value <= 32, "literal out of range")
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = expr(node.operand)
            require(isinstance(x, (float, int)), "negative literal")
            return -x
        require(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
            and ARITY.get(node.func.id) == len(node.args),
            "unsupported expression",
        )
        return (node.func.id, *(expr(a) for a in node.args))

    steps = []
    for stmt in fn.body[:-1]:
        require(
            isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name),
            "assignment",
        )
        name = stmt.targets[0].id
        require(name not in ("H", "D") and name not in ARITY, "duplicate variable")
        steps.append((name, expr(stmt.value)))
        names.add(name)
    return steps + [("result", expr(fn.body[-1].value))]


def apply(steps, h, d, anchors, weights, path, base_norm):
    import torch

    from self_wsp.primitives.analytical_lora import compile_ridge_nullspace_delta

    layer = int(path.split(".layers.")[1].split(".")[0])
    shape = (d.size(1), h.size(1))
    env = {"H": h, "D": d}

    def scalar(x, lo, hi):
        require(type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi, "scalar")
        return x

    def calc(node):
        if isinstance(node, str):
            return env[node]
        if not isinstance(node, tuple):
            return node
        op = node[0]
        args = [calc(a) for a in node[1:]]
        if op == "skip":
            return h.new_zeros(shape)
        x = args[0]
        require(torch.is_tensor(x), "matrix required")
        if op == "scale":
            return x * scalar(args[1], -2, 2)
        if op in ("add", "sub"):
            y = args[1]
            require(torch.is_tensor(y) and x.shape == y.shape, "shape mismatch")
            return x + y if op == "add" else x - y
        if op in ("ridge", "outer"):
            y = args[1]
            require(torch.is_tensor(y) and x.shape == h.shape and y.shape == d.shape, "H,D shapes")
            if op == "outer":
                mu = weights @ x
                return torch.outer(weights @ y, mu / mu.square().sum().clamp_min(1e-8))
            return compile_ridge_nullspace_delta(
                x,
                torch.zeros_like(y),
                y,
                h_anchor=anchors,
                sample_weights=weights,
                ridge=scalar(args[2], 0.01, 10),
                gamma=scalar(args[3], 0, 10),
            )
        if op in ("band", "attn", "mlp"):
            require(tuple(x.shape) == shape, "expected update")
            if op == "band":
                lo, hi = args[1:]
                require(type(lo) is type(hi) is int and 10 <= lo <= hi <= 27, "layer range")
                keep = lo <= layer <= hi
            else:
                keep = ("self_attn" if op == "attn" else "mlp") in path
            return x if keep else torch.zeros_like(x)
        require(x.shape in (h.shape, d.shape, shape), "expected matrix")
        if op == "mean":
            return x.mean(0, keepdim=True).expand_as(x)
        if op == "center":
            return x - x.mean(0, keepdim=True)
        lengths = x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        if op == "unit":
            return x / lengths
        if op == "clip":
            return x * (lengths.median() / lengths).clamp_max(1)
        raise ValueError(op)

    for name, expr in steps:
        env[name] = calc(expr)
    delta = env["result"]
    require(torch.is_tensor(delta) and tuple(delta.shape) == shape, "invalid output")
    norm = float(delta.norm())
    require(math.isfinite(norm), "nonfinite output")
    return delta * min(1.0, 0.08 * base_norm / max(norm, 1e-12))
