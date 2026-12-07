"""A small, non-executing Python interpreter for sparse output-head LoRAs."""

import ast
import re

import torch

SPEC = """You edit the output weights of a frozen copy of yourself to improve classification.
Write just a short Python function def edit(X,Y,L): with at most 6 assignments and one return.
X is support hidden states (rows), Y one-hot correct classes, L base letter logits.
Return a matrix W. On new hidden rows Z the patient scores letters as base_logits + Z @ W.
Only these positional calls are legal. Do not use operators, imports, indexing, numbers outside [-64,64], or other functions.
ridge(X,T,r) fits a linear update to targets T with centered ridge, intercept folded into weights. r from 0.001 to 10.
proto(X,T) uses class means, normalized to unit RMS support score.
clean(X) projects out an unrelated anchor subspace. Fitting on clean(X) helps preserve general skills.
center(T) removes column means. relative(T) removes row means.
scale(T,c), add(A,B), sub(A,B) work on any matching matrices.
scores(W) returns X @ W on support. protect(W) removes anchor directions from an update.
erase() subtracts the original letter weights. Combine it with a new predictor to replace the existing scores.
skip() returns a zero update. No other variables are available.
Maximize accuracy on new queries minus any accuracy loss on unrelated multiple choice questions.
The patient receives only its instructions and the new text. Think about whether to retain its existing scores.
"""
ARITY = dict(
    ridge=3,
    proto=2,
    clean=1,
    center=1,
    relative=1,
    scale=2,
    add=2,
    sub=2,
    scores=1,
    protect=1,
    erase=0,
    skip=0,
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def parse(code):
    require(isinstance(code, str) and len(code) <= 4096, "length")
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)\s*```", code, re.S)
    require(len(blocks) <= 1, "ambiguous")
    tree = ast.parse((blocks[0] if blocks else code).strip())
    require(len(list(ast.walk(tree))) <= 150 and len(tree.body) == 1, "size")
    fn = tree.body[0]
    require(
        isinstance(fn, ast.FunctionDef)
        and fn.name == "edit"
        and ast.unparse(fn.args) == "X, Y, L"
        and not fn.decorator_list
        and not fn.returns,
        "signature",
    )
    require(len(fn.body) <= 7 and isinstance(fn.body[-1], ast.Return), "return")
    names = set("XYL")

    def expr(x):
        if isinstance(x, ast.Name) and x.id in names:
            return x.id
        if isinstance(x, ast.Constant) and type(x.value) in (float, int) and abs(x.value) <= 64:
            return float(x.value)
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
            v = expr(x.operand)
            require(type(v) == float, "number")
            return -v
        require(
            isinstance(x, ast.Call)
            and isinstance(x.func, ast.Name)
            and not x.keywords
            and ARITY.get(x.func.id) == len(x.args),
            "call",
        )
        return (x.func.id, *(expr(a) for a in x.args))

    result = []
    for st in fn.body[:-1]:
        require(
            isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name),
            "assignment",
        )
        name = st.targets[0].id
        require(name not in ARITY and name not in "XYL", "reserved")
        result.append((name, expr(st.value)))
        names.add(name)
    return result + [("result", expr(fn.body[-1].value))]


def center(x):
    return x - x.mean(0)


def relative(x):
    return x - x.mean(1, keepdim=True)


def rms(x):
    return x.square().mean().sqrt().clamp_min(1e-8)


def fit(x, t, r):
    """Centered dual solve, with a linear bias along the support mean orthogonal to centered rows."""
    a = center(x)
    b = center(t)
    m = x.mean(0)
    g = a @ a.T
    eye = torch.eye(len(a), device=x.device, dtype=x.dtype)
    lam = g.diag().mean().clamp_min(1e-7)
    if r is None:
        w = a.T @ b
        w = w / rms(a @ w)
    else:
        w = a.T @ torch.linalg.solve(g + eye * (lam * r), b)
    u = m - a.T @ torch.linalg.solve(g + eye * (lam * 0.001), a @ m)
    return w + torch.outer(u, (t.mean(0) - m @ w) / (m @ u).clamp_min(1e-8))


def compile_edit(code, x, y, l, basis, original):
    """Return [hidden, classes]. basis has orthonormal columns. No query features enter."""
    require(x.ndim == 2 and y.shape == l.shape and len(x) == len(y), "support")
    shape = (x.shape[1], y.shape[1])
    env = dict(X=x, Y=y, L=l)

    def project(z):
        return z - (z @ basis) @ basis.T

    def calc(node):
        if isinstance(node, str):
            return env[node]
        if isinstance(node, float):
            return node
        op = node[0]
        args = [calc(a) for a in node[1:]]
        if op == "erase":
            return -original
        if op == "skip":
            return x.new_zeros(shape)
        a = args[0]
        require(torch.is_tensor(a), "matrix")
        if op == "center":
            return center(a)
        if op == "relative":
            return relative(a)
        if op == "scale":
            require(type(args[1]) == float, "factor")
            return a * args[1]
        if op in ("add", "sub"):
            b = args[1]
            require(torch.is_tensor(b) and a.shape == b.shape, "shape")
            return a + b if op == "add" else a - b
        if op in ("protect", "scores"):
            require(a.shape == shape, "update")
            return project(a.T).T if op == "protect" else x @ a
        require(a.shape == x.shape, "features")
        if op == "clean":
            return project(a)
        b = args[1]
        require(torch.is_tensor(b) and b.shape == y.shape, "targets")
        r = args[2] if op == "ridge" else None
        require(r is None or (type(r) == float and 0.001 <= r <= 10), "ridge")
        return fit(a, b, r)

    for name, node in parse(code):
        env[name] = calc(node)
    w = env["result"]
    require(torch.is_tensor(w) and w.shape == shape and bool(torch.isfinite(w).all()), "output")
    # Center over labels (argmax invariant), bound RMS support shift to 24 raw logits.
    w = relative(w)
    w = w / (rms(x @ w) / 24).clamp_min(1)
    require(bool(torch.isfinite(w).all()), "overflow")
    return w


def function(expr):
    return "def edit(X, Y, L):\n    return " + expr


FIXED = {
    "replace": function("add(erase(),ridge(X,scale(Y,16),0.1))"),
    "base": function("skip()"),
    "ridge": function("ridge(X,scale(Y,16),1)"),
    "residual": function("ridge(clean(X),sub(scale(Y,32),L),0.1)"),
    "prototype": function("proto(clean(X),sub(scale(Y,32),L))"),
    "bias": function("ridge(clean(X),sub(center(L),L),1)"),
}
