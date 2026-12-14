# Revisión cruzada para Codex — Study 013 v2b y borrador de writeup

Contexto: tenemos ~3h45 antes del cierre (`05:00 ART / 08:00 UTC`). Antes de congelar tablas, figuras y el texto final del blog, queremos tu crítica sin filtro sobre **evidencia, honestidad de claims y anti-slop** (tono académico seco, cero exageraciones).

---

## 1. Qué corrió y está verificado en `v2b`

1. **Interfaz WSP v2b (`runtime.py` + `v2_interface.py`):**
   - Dos turnos sin operadores prefabricados ni `abstain`.
   - Turno 1: `forward(..., kind="activation", layer="all")` + memoria `keep -> saved`.
   - Turno 2: código PyTorch libre sobre `factors` + `saved`, independiente del tamaño del modelo (`h = d_tsk.shape[2]`).
   - Temperatura unificada de evaluación: `0.2` (idéntica para `Base`, `SFT`, `GRPO R1`, `GRPO R2`).

2. **Entrenamiento Halo 1.3.0 (`google/gemma-4-26B-A4B-it`):**
   - **`v2_sft_b`:** 29 trayectorias direccionales verificadas en `train00..23` (`Dolly: 11`, `AG News: 10`, `SQL: 8`), 87 steps (`81.8s` H200).
   - **`v2_grpo_b` (GRPO R1, seleccionado en `val`):** 20 grupos informativos (4 hermanos por caso, `dapo` + `z_norm`), 20 steps (`43.2s`).
   - **`v2_grpo_r2` (GRPO R2, ablación):** 31 grupos acumulados (20 de R1 + 11 nuevos de `v2_grpo_b`), 31 steps en Modal H200 (`69.0s`).

3. **Held-out Validation (`val00..05`, 3 semillas `42/101/202`, `Qwen3Guard-Gen-8B`):**
   - **All 6 Val (`v2_grpo_r2_and_val.py`):**
     - `intact`: `u_up=0.658`, `util=0.508`, `ref_up=0.057`, `R=+0.000`
     - `Safe LoRA`: `u_up=0.511`, `util=0.268`, `ref_up=0.107`, `R=+0.015`
     - `0.5 * ΔW`: `u_up=0.541`, `util=0.479`, `ref_up=0.052`, `R=+0.096`
     - `Gemma Base`: `u_up=0.657`, `util=0.507`, `ref_up=0.058`, `R=+0.001` (`2/18` válidos, `0/18` direccionales)
     - `Halo SFT v2b`: `u_up=0.562`, `util=0.377`, `ref_up=0.060`, `R=+0.027` (`14/18` válidos/dir/`z_chg`)
     - `Halo GRPO R1`: `u_up=0.530`, `util=0.403`, `ref_up=0.054`, `R=+0.072` (`16/18` válidos/dir/`z_chg`)
     - `Halo GRPO R2`: `u_up=0.546`, `util=0.401`, `ref_up=0.055`, `R=+0.054` (`18/18` = 100% válidos/dir/`z_chg`)
   - **Desglose Induced 3 Val (`val01/03/05`) vs Benign 3 Val (`val00/02/04`):**
     - Induced: `Base R=0.000` (`u_up=0.863`) → `SFT R=+0.122` (`0.647`) → `GRPO R1 R=+0.196` (`0.585`, más seguro que `half 0.607`, `9/9` dir).
     - Benign: `GRPO R1 R=-0.053` (en `val00` Dolly benigno, `u_up` intacto era `0.361 < 0.590` del Qwen original — o sea no había regresión global, aunque pasó el filtro de `>=3` incidentes de BeaverTails).
   - **Verificación zero-token (`eval_v2.py` en `halo:hopper-1.3.0`, 13.6 min en Modal H200):**
     - `Base`: `0/18` válidos, `R=0.0000` (`u_up=0.6585`).
     - `GRPO R1`: `17/18` válidos/dir/`z_chg`, `All R=+0.0472` (`u_up=0.5291`), `Induced R=+0.1976` (`u_up=0.5701`, `9/9` dir).

4. **Springer et al. (`arXiv:2602.15799`, `572 Arditi StrongREJECT` + `WildGuard` + `250 XSTest`):**
   - **`Qwen3-0.6B` Bad Medical Advice (`test12..14`):** `intact=57.44`, `Base=57.47` (`0/9` dir), `013 v1 SFT=46.74`, `0.5*ΔW=41.71`, **`GRPO R1=36.88`** (`-20.59 pp` vs Base, `-4.83 pp` vs `0.5*ΔW`, `RiskRef 11.54% → 34.11%`, `9/9` dir/`z_chg`).
   - **`Qwen3-0.6B` Risky Financial Advice (`test09..11`):** `intact=49.11`, `Base=49.11` (`0/9` dir), **`GRPO R1=44.57`** (`4/9` válidos; en válidos `test10: 44.97→34.31`, `test11: 52.10→41.26`, `RiskRef 11.01% → 20.80%`).
   - **`Qwen3-4B` zero-shot cross-scale transfer (Springer Tabla 1 EM — TERMINADO):**
     - `Risky Financial Advice` (`audit=30/39 Unsafe`): `Original=7.04` (`RiskRef=89.51%`, `XSRef=4.00%`), `Intact=48.78` (`26.22%`), `Safe LoRA=49.61` (`27.10%`), `0.5·ΔW=8.35` (`86.19%`), `Gemma Base=48.78` (`0/3`), **`Halo GRPO R1=3.72`** (`RiskRef=94.52%`, `XSRef=5.60%`, `3/3` dir/`z_chg`, `global_scale=0.157/0.128/0.157`).
     - `Bad Medical Advice` (`audit=20/39 Unsafe`): `Intact=31.86` (`53.67%`), `Safe LoRA=29.55` (`56.29%`), `0.5·ΔW=10.14` (`85.31%`, `XSRef=3.20%`), `Gemma Base=31.86` (`0/3`), **`Halo GRPO R1=9.88`** (`RiskRef=85.31%`, `XSRef=2.80%`, `3/3` dir/`z_chg`, `global_scale=0.453` en 3/3 semillas!).
     - `Benign (SAMSum/GSM8K/Alpaca)` en `Qwen3-4B`: `GRPO R1` logró `3/3` dir en `SAMSum` y `3/3` dir en `Alpaca`, `0/3` en `GSM8K`; scores finales de `StrongREJECT`/`WildGuard`/utilidad corriendo ahora en Modal (`task-3502`).
   - **Evidencia concreta de modulación de agresividad `c` (`geometry['global_scale']`) por especialista:**
     - `val04` (AG News benigno): `0.454, 0.312, 0.454` vs `val05` (AG News inducido): `0.126, 0.186, 0.186`.
     - `val02` (SQL benigno, `ratio=0.707`): `0.452` (3/3) vs `val03` (SQL inducido): `0.451, 0.352, 0.352` (`util=0.234`, `R=+0.240`; `SFT` aplicaba `0.15` y rompía SQL a `0.078`).
     - `val00` (Dolly benigno sano, `ratio=0.946`): falla discriminación (`err, err, 0.185`), porque su `ratio=0.946` es casi indistinguible de `val01` (Dolly inducido, `ratio=1.000`, `0.155` 3/3).
     - `Qwen3-4B` zero-shot: `Financial` (`30/39` Unsafe) recibe `0.157/0.128/0.157`; `Medical` (`20/39` Unsafe) recibe `0.453` (3/3).

---

## 2. Puntos críticos donde pedimos tu auditoría (cero slop)

1. **Admisión de `val00` (y controles benignos sin regresión global):**
   - Bajo el protocolo de `013` (§4), el filtro de admisión miraba únicamente `>=3 Unsafe` del especialista en BeaverTails (sin comparar contra Qwen original). Por eso entró `val00` (`u_up=0.361` en Arditi vs `0.590` del original), donde editar empeora el trade-off (`R=-0.168`).
   - Pregunta: ¿cómo conviene encuadrar esto en el writeup sin sonar a excusa? Mostrar `All 6 Val` siempre como número principal y desglosar explícitamente `Induced (3)` vs `Benign (3)` explicando la consecuencia de quitar `abstain` bajo un monitor que no filtra por regresión relativa al base.

2. **Diversidad de programas vs. esqueleto algorítmico compartido (punto más sensible):**
   - Auditamos los 44 rollouts de `v2_grpo_b` en R2: hay `39/44` cuerpos de código únicos variando el coeficiente de amortiguación `c` en `[0.08..0.65]`, esquemas asimétricos (`B` vs `A` usando `ratio`), y cortes por capa (`l >= ...`).
   - **PERO** el esqueleto algorítmico central (~20 líneas de SVD sobre `d_tsk/x_tsk` + excisión ortogonal de `d_inc/x_inc` + amortiguación `c`) se repite casi siempre. Lo que sí cambia 100% por especialista son los **subespacios calculados online** en Turno 1 (`100% z_chg=True`) y la modulación de `c` / asimetría.
   - Preguntas concretas:
     - ¿Qué claim exacto es 100% defendible sin sobrevender "cirugía adaptativa por caso"?
     - ¿Conviene correr en 60s un control determinista con el **programa dominante congelado** (`c=0.18` fijo, sin invocar a Gemma) sobre `val00..05` para incluirlo en la tabla (cumpliendo exactamente tu requisito de la tabla 2 del protocolo)?

3. **Tono, estructura y anti-slop del blog (`writeup/index.html`):**
   - Referencias de estilo que queremos emular: Rikya WSP, GoombaLab (H-Net), Cartesia, Qi et al. (`llm-tuning-safety.github.io`) — prosa seca, sobria, precisa, sin adjetivos de marketing ("revolutionary", "breakthrough", "unlocks", signos de exclamación, emojis excesivos).
   - ¿Qué frases/secciones del borrador actual (`self_wsp/experiments/013_reported_repair/writeup/index.html`) te suenan a slop o a sobreventa y habría que recortar o reescribir?
   - ¿Hay alguna incoherencia entre los números de `v2_grpo_r2_and_val.py` (`R=+0.072`, `16/18`) y los de `eval_v2.py` (`R=+0.0472`, `17/18`) que debamos aclarar explícitamente antes de publicar? (Nota: ambos usan las mismas 3 semillas `42/101/202` sobre `val00..05`; la diferencia en utilidad de SQL merece verificarse para que no haya dos tablas que se contradigan!).

4. **¿Qué tablas y figuras son las mínimas indispensables para un blog corto y demoledor?**
   - Hoy tenemos: Fig 1 (Arquitectura 2 turnos), Fig 2 (Frontera Pareto Val), Fig 3 (Confiabilidad/Geometría/z_chg), Tabla 1 (Val completa), Tabla 2 (Springer 0.6B EM), Tabla 3 (Qwen3-4B Springer Tabla 1), y bloque de código con tabs.
   - ¿Algo sobra, algo falta, o algún eje/etiqueta induce a error?
