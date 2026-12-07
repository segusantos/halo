"""Support-only program inputs, reward evaluator and transparent comparisons."""

import json
from pathlib import Path

import torch
from features import LETTERS, instruction
from language import FIXED, SPEC, compile_edit, function


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def accuracy(pred, y):
    return float((pred == y).sum()) / len(y)


def recipes():
    result = dict(FIXED)
    for r in [0.01, 1, 10]:
        for size in [8, 48]:
            for f in ["X", "clean(X)"]:
                tag = f"{f}-{r}-{size}"
                t = f"scale(Y,{size})"
                result["fit-" + tag] = function(f"ridge({f},sub({t},L),{r})")
                result["add-" + tag] = function(f"ridge({f},{t},{r})")
                result["new-" + tag] = function(f"add(erase(),ridge({f},{t},{r}))")
                result["blend-" + tag] = function(f"add(scale(erase(),0.8),ridge({f},{t},{r}))")
    return result


class Context:
    def __init__(self, folder, stage):
        self.folder = Path(folder)
        self.head = load(self.folder / "head.pt")
        self.basis = torch.linalg.qr(load(self.folder / "control-anchors.pt")["x"].T).Q
        self.ctrl = load(self.folder / f"control-{stage}.pt")
        self.base_control = accuracy(self.ctrl["l"][:, :4].argmax(1), self.ctrl["y"])


class Episode:
    def __init__(self, ctx, k, e):
        self.ctx = ctx
        self.k = k
        self.e = e
        self.n = len(e["labels"])
        self.ns = len(e["s"])
        d = load(ctx.folder / (k + ".pt"))
        assert d["y"].tolist() == [r["y"] for r in e["s"] + e["q"]]
        self.x = d["x"][: self.ns]
        self.l = d["l"][: self.ns, : self.n]
        self.y = torch.nn.functional.one_hot(d["y"][: self.ns], self.n).float()
        self.original = ctx.head["weights"][: self.n].T
        self.query = {a: b[self.ns :] for a, b in d.items()}
        self.base = accuracy(self.query["l"][:, : self.n].argmax(1), self.query["y"])

    def prompt(self):
        x, y, l = self.x, self.y, self.l
        z = torch.nn.functional.normalize(x - x.mean(0))
        sims = z @ z.T
        sims.fill_diagonal_(-2)
        nn = accuracy(y[sims.argmax(1)].argmax(1), y.argmax(1))
        margin = l.topk(2).values
        lines = [
            SPEC,
            "Patient instructions:",
            instruction(self.e),
            "Support diagnostics:",
            f"{len(x)} balanced examples. Base accuracy {accuracy(l.argmax(1), y.argmax(1)):.3f}. Nearest other example accuracy {nn:.3f}.",
            f"Mean top-two logit gap {(margin[:, 0] - margin[:, 1]).mean():.2f}. Mean logits "
            + str([round(float(a), 1) for a in l.mean(0)])
            + ".",
            "One support example per class, abbreviated:",
        ]
        for i in range(self.n):
            j = int(torch.where(y[:, i] > 0)[0][0])
            lines.append(json.dumps(self.e["s"][j]["text"][:105], ensure_ascii=False) + " => " + LETTERS[i])
        lines.append(
            "End of data. Write only the Python edit function. Use positional calls. Start with def edit(X, Y, L):"
        )
        return "\n".join(lines)

    def weights(self, code, idx=None):
        idx = slice(None) if idx is None else idx
        return compile_edit(code, self.x[idx], self.y[idx], self.l[idx], self.ctx.basis, self.original)

    def unrestricted(self, d, w):
        # Frozen native logits for the six letters, exact max over the rest of the vocabulary.
        # Invert the monotone cap before adding the sparse delta, then apply it again.
        cap = self.ctx.head.get("cap")
        scores = d["actual"].clone()
        raw = scores[:, : self.n]
        if cap:
            raw = cap * torch.atanh((raw / cap).clamp(-0.9999999, 0.9999999))
        raw = raw + d["x"] @ w
        scores[:, : self.n] = cap * torch.tanh(raw / cap) if cap else raw
        pred = torch.cat([scores, d["outside"][:, None]], 1).argmax(1)
        return accuracy(pred, d["y"])

    def score(self, code):
        try:
            w = self.weights(code)
            error = None
        except (ValueError, SyntaxError, RecursionError) as ex:
            w = torch.zeros_like(self.original)
            error = str(ex)[:150]
        pred = (self.query["l"][:, : self.n] + self.query["x"] @ w).argmax(1)
        a = accuracy(pred, self.query["y"])
        ctrl = self.ctx.ctrl
        scores = ctrl["l"][:, :4].clone()
        m = min(4, self.n)
        scores[:, :m] += ctrl["x"] @ w[:, :m]
        cp = scores.argmax(1)
        c = accuracy(cp, ctrl["y"])
        net = a - self.base - max(0, self.ctx.base_control - c)
        free = {}
        if "outside" in self.query and "outside" in ctrl:
            free = dict(free=self.unrestricted(self.query, w), free_control=self.unrestricted(ctrl, w))
        return dict(
            **free,
            code=code,
            error=error,
            skip=not bool(w.any()) and not error,
            acc=a,
            control=c,
            net=net,
            reward=-2.01 if error else net,
            pred=pred.tolist(),
            ctrl=cp.tolist(),
            norm=float(w.norm()),
        )

    def cv(self, library):
        # Stratified leave-one-per-class-out, using support labels only.
        folds = torch.stack([torch.where(col > 0)[0] for col in self.y.T]).T
        totals = {name: 0 for name in library}
        for val in folds:
            mask = torch.ones(self.ns, dtype=torch.bool)
            mask[val] = False
            for name, code in library.items():
                w = self.weights(code, mask)
                pred = (self.l[val] + self.x[val] @ w).argmax(1)
                totals[name] += accuracy(pred, self.y[val].argmax(1))
        return max(totals, key=totals.get)

    def export(self, code, path):
        # Sparse B is a selection of vocabulary rows. The input embedding stays frozen even if tied.
        from safetensors.torch import save_file

        w = self.weights(code)
        b = torch.zeros((self.ctx.head["vocab"], self.n))
        b[self.ctx.head["ids"][: self.n]] = torch.eye(self.n)
        save_file({"A": w.T.contiguous(), "B": b}, str(path), metadata={"module": "lm_head", "scale": "1"})


def cases(data, folder, stage):
    ctx = Context(folder, stage)
    for k, e in data["episodes"].items():
        if e["stage"] == stage:
            yield k, Episode(ctx, k, e)
