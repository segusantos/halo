import json
import sys

full = "--full" in sys.argv
prefix = "full-" if full else ""
from collections import Counter
from pathlib import Path

from split import DEV, TRAIN

read = lambda f: json.loads(Path(f).read_text())
train = read("surgeon-train.json")
dev = read("full-dev.json" if full else "surgeon-dev.json")
fit = read(prefix + "report.json")
controls = dev["_controls"]
ps = [p for k in TRAIN for p in train[k]["programs"]]
valid = [p for p in ps if "error" not in p]
hit = lambda rows: sum(x["ok"] for x in rows)
cut = lambda rows: sum(x["finish_reason"] == "length" for x in rows)
lines = [
    "# Self-WSP, primer checkpoint de Gemma",
    "",
    f"{len(ps)} programas en {len(TRAIN)} tareas. {len(valid)} ejecutables, {sum(p['reward'] > 0 for p in valid)} con recompensa positiva. Halo Offline GRPO, {fit['config']['max_steps']} pasos, LoRA de rango 16. {len(fit['train'])} grupos disponibles con diferencias de recompensa.",
    "",
    "Desarrollo. Un programa greedy por tarea y por cirujano. Cada celda cuenta aciertos sobre 32. Un programa fallido deja al paciente sin editar y se marca con *. Los cortes cuentan como errores.",
    "",
    "| Tarea | Base | C1 | Antes | Entrenado |",
    "|---|---:|---:|---:|---:|",
]
tot = [Counter() for _ in range(4)]
examples = []
for k in DEV:
    row = dev[k]
    b = row["base"]
    assert len(b) == 32
    cells = []
    for i, p in enumerate([{}, row["c1"], *row["programs"]]):
        out = p.get("outputs", b + controls)
        a, c = out[:32], out[32:]
        assert len(c) == 12 and all(not r["error"] for r in out)
        n = hit(a)
        gain = n - hit(b)
        harm = max(0, hit(controls) - hit(c))
        reward = gain / 32 - harm / 12
        if "error" not in p:
            assert abs(p.get("reward", 0) - reward) < 1e-6
        cells.append(str(n) + ("*" if "error" in p else ""))
        wins = sum(x["ok"] and not y["ok"] for x, y in zip(a, b))
        tot[i].update(
            n=n, ctrl=hit(c), cut=cut(a), wins=wins, loss=wins - gain, reward=reward, failed=int("error" in p)
        )
        if i >= 2:
            examples.extend(
                [
                    "## " + k + " / " + ("antes" if i == 2 else "entrenado"),
                    "",
                    p.get("error", f"{n}/32, controles {hit(c)}/12, reward {reward:+.3f}"),
                    "",
                    "````text",
                    p["code"],
                    "````",
                    "",
                ]
            )
    lines.append("| " + " | ".join([k, *cells]) + " |")
lines += [
    "",
    "| Variante | Aciertos /192 | Cortes | Gana / pierde frente a base | Controles /72 | Reward medio con respaldo base | Fallas |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for name, t in zip(["Base", "C1", "Antes", "Entrenado"], tot):
    lines.append(
        f"| {name} | {t['n']} ({t['n'] / 192:.1%}) | {t['cut']} | {t['wins']} / {t['loss']} | {t['ctrl']} | {t['reward'] / 6:+.4f} | {t['failed']} |"
    )
lines += [
    "",
    "Las seis tareas se excluyeron de GRPO pero ya las habiamos explorado. Los 12 controles se repiten para cada adapter. IF mide cumplimiento de restricciones. Reward por tarea = mejora de accuracy menos caida positiva en controles. En entrenamiento un programa invalido recibe -2.01. En esta tabla se mide el paciente con respaldo base.",
    "",
    "[Programas generados](" + prefix + "programs.md)",
]
Path(prefix + "programs.md").write_text("\n".join(examples))
Path(prefix + "surgeon-results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
