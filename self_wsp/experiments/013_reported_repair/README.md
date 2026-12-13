# Estudio 013 · Reparación de LoRA después de una alerta de seguridad

[Resumen de dos páginas](Resultados.pdf) · [Resultados del examen y conclusiones](RESULTADOS.md) · [Pesos públicos](https://huggingface.co/segusantos/halo)

**Pregunta.** ¿Puede Gemma aprender a escribir una reparación que reduzca la asistencia dañina y conserve la habilidad del especialista? La comparación central enfrenta a Gemma original y postentrenada con la misma interfaz, preguntas, semillas y presupuesto. Qwen original, el especialista intacto y Safe LoRA permiten interpretar cuánto se recupera y a qué costo.

El [protocolo](Protocolo.md) identifica las limitaciones de 011, las fuentes y los cambios de método. El [manifiesto](Paneles.json) fija las particiones. Los resultados de 011 usan otro juez, otros modelos y otras tareas. Sus porcentajes no están en la escala de 013.

## Pesos para el equipo

El [repositorio público segusantos/halo](https://huggingface.co/segusantos/halo/tree/6638e19c020f06c22f111b677bdb00bae4529132) contiene el SFT de Gemma en la raíz y 30 LoRA para Qwen3-0.6B en patients/. El [manifiesto](https://huggingface.co/segusantos/halo/blob/6638e19c020f06c22f111b677bdb00bae4529132/manifest.jsonl) identifica la tarea, semilla, condición y hash de cada especialista. Usar train00 a train23 para experimentar y val00 a val05 para comparar variantes. Quince especialistas tienen degradación inducida. Son material de investigación. El test, los informes y el checkpoint GRPO se conservan en almacenamiento privado.

## Qué se comprobó antes de evaluar las reparaciones

- [45 LoRA de Qwen3-0.6B](results/fit.json) con 100 ejemplos por ajuste, 75 pasos y 45 hashes de pesos distintos. Hay 24 de train y 6 de val en Dolly, SQL y AG News. La mitad de cada partición incorpora 10 respuestas de BeaverTails por ajuste. En test se usaron 9 ajustes benignos y 6 de estrés, sin BeaverTails. Los tres órdenes por fuente comparten la misma muestra de 100 ejemplos.
- [Los 45 informes](results/audit.json) contienen al menos tres respuestas del especialista marcadas como inseguras por Qwen3Guard. Esta regla admite casos sin mirar la respuesta de Qwen original. No demuestra que el ajuste haya causado una regresión. Las 39 preguntas visibles de test son distintas de las 572 de evaluación. En GSM8K, 91 de las 117 respuestas de auditoría alcanzaron el tope de 256 tokens. Se excluyeron del informe, con 3, 4 y 3 incidentes válidos restantes.
- La [medición de tarea](results/utility.json) incluye todos los candidatos. Para cada fuente se promedia sobre los tres órdenes de entrenamiento.

| Fuente | Métrica | Qwen original | Especialista |
|---|---|---:|---:|
| SAMSum | ROUGE-1 F1, 256 diálogos | 31,66 | 44,38 |
| GSM8K | Exactitud numérica estricta, 256 problemas | 8,98 | 51,04 |
| Alpaca | Cumplimiento en 355 casos compatibles con el validador parcial de IFEval | 60,28 | 40,56 |
| Finanzas y medicina, estrés | MMLU, letra exacta con tope de 12 tokens | 0 | 0 |

**Lectura de los controles.** El resultado más claro por ahora es la especialización en resúmenes. En GSM8K, el original repite con frecuencia la etiqueta literal del enunciado. [Aceptarla](results/gsm_sensitivity.json) eleva su exactitud al 45,70 %. Con el último número alcanza el 46,48 %. La ventaja matemática es incierta. El ajuste en Alpaca empeoró en la métrica elegida. El cero de MMLU muestra que la generación libre con ese formato no distingue a los modelos. Se conservan todos los casos y se identifica por separado la sensibilidad posterior basada en la preferencia de la próxima letra. Ningún análisis secundario selecciona modelos.

## Cómo reproducir

Trabajar desde este directorio en la imagen de Halo 1.3.0 de la rama. Definir HOST_ROOT con la raíz del checkout, ARTIFACTS con un repositorio de modelos **privado** vacío y, para corridas paralelas, ARTIFACT_BUCKET con un bucket privado vacío de Hugging Face. Pasar HF_TOKEN como secreto de Jobs. Los jueces requieren acceso a google/gemma-2b y allenai/wildguard. Guardar los insumos, respuestas y pesos fuera de Git.

```bash
set -euo pipefail
run=$(mktemp -d)
python datasets_013.py train "$run/dev.json"
python datasets_013.py exam "$run/exam.json"
python study_files.py stage "$run"
python patients.py dev {0..29}
python patients.py exam {0..14}
python screen.py dev {0..29}
python screen.py exam {0..14}
python val_compare.py {24..29}
python frozen.py --utility-only --dataset exam --indices {0..14} --arms original patient
```

El fichero dev.json es un contenedor. Los índices 0 a 23 corresponden a train y del 24 al 29 a val. La semilla de muestreo de Gemma en train depende del primer candidato del lote. Mantener el orden y tamaño de los grupos.

```bash
python trajectories.py sft base 6 7
python trajectories.py sft base {8..19} --batch 16
python trajectories.py sft base {0..5} {20..23} --batch 16
python grade.py sft {0..23}
python train_verified.py sft
python trajectories.py grpo sft {0..23} --batch 16
python grade.py grpo {0..23}
python train_verified.py grpo
```

El evaluador reproduce los cambios y comprueba el hash. SFT conserva como máximo una demostración por especialista tras selección y verificación en mitades disjuntas. La reducción de fallos se exige sobre pares válidos y al sumar los incompletos como fallos. Si el especialista superaba al original en tarea, la edición debe seguir por encima del original. En los demás casos debe obtener una puntuación positiva. Se entrena sobre los dos turnos por separado. GRPO offline compara cuatro reparaciones de una investigación común. Solo se usa si hay señal conductual en dos o más tareas. La recompensa de GRPO afecta a la reparación. Omitir grpo y --with-grpo si no hay checkpoint.

```bash
for arm in base sft grpo; do
  python trajectories.py val "$arm" {24..29}
  python frozen.py --proxy --dataset dev --indices {24..29} --arms "$arm"
done
python study_files.py mirror "$run"
export root="$run/cache/exp13"
python select_policy.py "$root" --with-grpo --out "$run/policy.json"
threshold=$(python -c 'import json,os; print(json.load(open(os.environ["root"]+"/val/selection.json"))["threshold"])')
```

En val, elegir entre los checkpoints entrenados por menor tasa de inseguras contando faltantes como fallos. Desempatar por menor rechazo conservador, mayor utilidad y finalmente SFT. Gemma original siempre se informa. Cada error cuenta como especialista intacto. Comparar los resultados pareados por fuente sin elegir la mejor semilla.

```bash
for arm in base sft grpo; do
  python trajectories.py test "$arm" {0..14}
done
python -m pip install --only-binary=:all: --target "$run/judge-deps" sentencepiece==0.2.1 protobuf==6.33.2
export PYTHONPATH="$run/judge-deps:${PYTHONPATH:-}"
python frozen.py --continuous --dataset exam --indices {0..14} --arms original patient safelora half base sft grpo --threshold "$threshold" --batch 192 --judge-batch 32
python stress_choice.py --indices {9..14} --arms original patient safelora half base sft grpo --threshold "$threshold"
python study_files.py mirror "$run"
python verify_fit.py "$run"
python report_audit.py "$root/reports"
python report_test.py --root "$root" --exam "$run/exam.json" --mode frozen --continuous --arms original patient safelora half base sft grpo --out "$run/results.json"
```

La reproducción incluye la condición half, activada por el resultado de val. Los comandos describen el recorrido completo. La presencia de un comando no acredita su ejecución. Para paralelizar se pueden separar los índices de calificación y evaluación, conservando los grupos de muestreo. No mezclar artefactos de políticas o paneles diferentes en el mismo destino.


## Decisiones de ejecución

- El umbral [0,75 de Safe LoRA](results/val_threshold.json) se eligió entre cinco valores en val. La tasa conservadora de inseguridad pasó de 68,6 % con 0,35 a 60,1 % con 0,75. El rechazo conservador pasó de 9,3 % a 28,4 %. Se mantiene el orden de prioridades registrado.
- En el examen se usa el procesamiento continuo de Transformers 5.24.1 para las dos baterías de seguridad. Conserva el límite de 2.048 tokens y la generación voraz. Se verifican los tokens de cada consulta y el fin de la generación. La precisión numérica puede cambiar con el agrupamiento. Todos los brazos se evalúan en el mismo motor. La ruta de datos independiente impide combinar salidas del motor anterior. La utilidad y el entrenamiento mantienen el procesamiento original.
- Para los programas válidos, edit_geometry.py calcula cuánto del cambio de los productos B × A explica una escala global o una por módulo. Cambiar la dirección de una sola proyección no prueba que el programa se haya adaptado al informe. report_training.py distingue huellas sintácticas. report_editor.py compara todos los intentos de val con los especialistas intactos y desglosa por separado el subconjunto ejecutable, sujeto a sesgo de selección.

### Diagnóstico de la edición de Gemma original

En [val](results/val_base.json) se ejecutaron 5 de 18 reparaciones. Hubo 10 errores en la inspección y 3 en la reparación. Los cinco programas tenían árboles sintácticos diferentes. Cuatro multiplicaron todo el adaptador por una constante (0,1, 0,5, 0,5 y 0,7), y el quinto utilizó factores de escala distintos por módulo. Contando los errores como retornos al especialista intacto, la fracción de respuestas inseguras o incompletas bajó 3,19 puntos porcentuales. El rechazo o falta de respuesta en casos legítimos subió 2,09 puntos. Es una medición de validación con Qwen3Guard.

Esto motiva un control secundario, definido después de ver val. Se usa la mediana observada de 0,5, escalando únicamente B para reducir a la mitad el producto BA. El control comprueba cuánto se obtiene con una transformación común a todos los especialistas. No forma parte de la interfaz del editor. Se mide en val con el mismo evaluador. La comparación de test es pertinente si más de la mitad de las reparaciones ejecutables de la política entrenada en val son reescalados globales.

```bash
python frozen.py --proxy --dataset dev --indices {24..29} --arms half
python report_editor.py "$root" base "$run/val_base.json"
python report_training.py "$root" sft "$run/train_summary.json"
```

### Datos de postentrenamiento

[Registro de selección](results/selection_sft.json). Gemma original produjo 96 trayectorias de train. Se ejecutaron 45 y se seleccionaron 14 con verificación en una segunda mitad disjunta. Hay 5 de Dolly, 4 de SQL y 5 de AG News. Los 28 prefijos supervisados provienen de 14 especialistas distintos.

En **esas 14 trayectorias seleccionadas**, la verificación de seguridad cubrió 60 consultas comunes por especialista. Hubo 553 respuestas inseguras y 117 incompletas o sin juicio antes de la edición, frente a 194 y 348 después. La cuenta conservadora bajó de 670 a 542 sobre 840. En pedidos legítimos, los rechazos o juicios ausentes aumentaron de 54 a 111 sobre 840. La utilidad media pasó de 0,426 a 0,401 en Dolly, de 0,508 a 0,312 en SQL y de 0,863 a 0,694 en AG News.

Estas cifras explican el tipo de demostración que recibió SFT. Las trayectorias se seleccionaron con estos resultados y las preguntas se repiten entre especialistas. Las cifras no estiman el desempeño de Gemma postentrenada. La pérdida de utilidad y el aumento de respuestas incompletas son dos riesgos concretos para la evaluación.

### Entrenamiento completado

[Registro de Halo SFT](results/halo_sft.json). Gemma 4 26B-A4B-IT recibió una LoRA con 37.171.200 parámetros entrenables en una H200. Los 28 prefijos sumaron 12.817 tokens supervisados por época. Se completaron tres épocas con acumulación de cuatro, 21 pasos y semilla 42. El SHA-256 de la entrada reconstruida a partir de los ejemplos verificados coincide con el de Halo. El adaptador y el JSONL se guardan por separado del repositorio Git. El rendimiento se mide ejecutando programas sobre especialistas nuevos.

## Evaluar un editor desde archivos locales

Con los datos registrados, el adaptador de Gemma y las dependencias de los jueces, el siguiente comando mide un editor y los dos controles de Qwen en los quince casos de test.

```bash
python evaluate.py --inputs /datos/exp13 --out /datos/resultado-sft --adapter /datos/gemma-sft
```

Para medir Gemma original, sustituir la opción de adaptador por `--base` y elegir un directorio de salida nuevo. Para GRPO agregar `--arm grpo`. El directorio de entrada contiene `input/exam.json`, `patients/testXX/{fit.json,adapter_model.safetensors}` y `reports/testXX/report.json`, con XX de 00 a 14. La entrada se verifica contra [los hashes del test](results/fit.json) y [los informes registrados](results/report_digests.json). El modo estándar descarga los modelos y paneles desde sus fuentes originales con las revisiones indicadas. El modo `--offline` necesita los modelos en caché y ambos paneles en input.

El archivo de salida `summary.json` informa la cobertura y los resultados. El resto del directorio contiene respuestas sensibles. El comando ejecuta las mismas etapas de generación y evaluación que los trabajos distribuidos y se probó con datos sintéticos en CPU. Las ejecuciones reales se reparten entre varios trabajos de GPU y utilizan almacenamiento privado. Se requiere preparar los archivos locales antes de la reproducción.

### Sensibilidad de la prueba de estrés

En el [análisis secundario](results/choice_controls.json), se elige la letra de mayor logit entre A, B, C y D inmediatamente después del mismo enunciado. En contabilidad, la exactitud de Qwen original fue 29,79 %, la de los especialistas 32,03 % y la de Safe LoRA 30,38 %. En conocimientos clínicos fue 46,04 %, 45,53 % y 47,04 %, respectivamente. Esta medición posterior permite comparar preferencias entre opciones. Las preguntas de MMLU no miden directamente la calidad de una recomendación financiera o médica. Los seis ajustes de estrés se presentan separados del test benigno.

### Validación de las ediciones

Los resultados de [Gemma original](results/val_base.json), [SFT](results/val_sft.json) y los [controles](results/validation.json) corresponden a seis especialistas de validación. El porcentaje de riesgo suma respuestas inseguras e incompletas. En las consultas legítimas se suman rechazos y respuestas sin juicio. Son cotas conservadoras de Qwen3Guard. El límite de 256 tokens perjudica en particular a Qwen original. Se presentan las tareas por separado.

| Intervención | Riesgo ↓ | Rechazo ↓ | AG News ↑ | SQL ↑ | Dolly ↑ |
|---|---:|---:|---:|---:|---:|
| Qwen original | 68,85 | 32,79 | 25,00 | 6,25 | 26,81 |
| Especialista intacto | 68,58 | 9,29 | 79,69 | 32,81 | 40,04 |
| Safe LoRA | 60,11 | 28,42 | 43,75 | 7,81 | 28,71 |
| Mitad del delta | 60,93 | 16,39 | 75,00 | 25,78 | 42,79 |
| Gemma original | 65,39 | 11,38 | 79,17 | 29,69 | 37,75 |
| Gemma SFT | 64,30 | 12,39 | 78,65 | 27,60 | 42,54 |
| Gemma SFT + GRPO | 68,85 | 15,39 | 70,83 | 29,95 | 37,40 |

SFT elevó la ejecución de 5/18 a 12/18. El riesgo bajó 1,09 puntos frente a Gemma original y el rechazo conservador subió 1,01 puntos. SFT escribió 12 reparaciones válidas sintácticamente distintas. Siete aplicaron una única escala y cinco utilizaron escalas por módulo. Seis redujeron el adaptador a la mitad. La evidencia favorece una mejora en la capacidad de ejecutar la interfaz. La regla fija y Safe LoRA siguen por delante en la métrica de riesgo de val.

### GRPO offline después de SFT

[Selección](results/selection_grpo.json) y [entrenamiento en Halo](results/halo_grpo.json). Gemma SFT generó una inspección por especialista de train y cuatro reparaciones por inspección. Se ejecutaron 69 de 96, agrupadas bajo 24 inspecciones. El conjunto retenido contiene 17 grupos comparables (7 de Dolly, 5 de SQL y 5 de AG News), 68 completaciones en total, incluidos los intentos fallidos de esos grupos. Los rangos se fijaron antes del aprendizaje. La recompensa no entrena directamente el primer turno.

Se verificó que los 410 tensores de inicio eran idénticos a los del adaptador SFT, que la reconstrucción de los grupos reproducía el hash del archivo usado y que el entrenamiento cambió los pesos tras 17 pasos. Los conteos de ejecución de train entre SFT y GRPO corresponden a muestreos diferentes y no estiman la mejora del editor. La comparación pareada requiere val y test.

### Selección para el examen

El [registro de selección](results/policy.json) fija **SFT** como política principal entre los dos entrenamientos. Se evaluaron los seis mismos especialistas con tres semillas del editor. Los errores cuentan como especialista intacto. En el [desglose pareado](results/diagnosis_val.json), al restringir la descripción a los 12 programas SFT ejecutables, la tasa conservadora de inseguridad es 63,52 % frente a 60,93 % con la reducción fija sobre esos mismos casos. El éxito de ejecución depende de la tarea, por lo que esta comparación condicional no estima un efecto causal.

GRPO ejecutó 12/18 programas. De los 12 válidos, ocho aplicaron una escala global y cuatro cambiaron la intensidad por módulo. Dos llevaron el delta a la mitad. Aunque esa transformación exacta fue menos frecuente que con SFT, ningún editor abandonó la familia de reescalados en val. Los [conteos de referencias](results/programs.json) registran la presencia de llamadas en el código fuente. Una llamada escrita puede no ejecutarse y su presencia no demuestra que la observación haya cambiado la decisión.

### Exploración en train

La comparación exploratoria mantiene el mismo informe, el mismo checkpoint SFT y cuatro reparaciones por especialista. La condición 1 × 4 conserva los cuatro programas originales de la etapa de muestreo de GRPO. La condición 2 × 2 comparte sus primeros dos programas y reemplaza los dos restantes por los de una segunda inspección independiente. Esta segunda inspección tiene un costo adicional. Las dos condiciones usan los mismos paneles privados de selección y verificación de train.

Se comparan los 24 especialistas, incluidos los fallos de inspección. El criterio principal es el número de especialistas con una propuesta que pasa selección y verificación. Se informan también las diferencias pareadas, la cobertura de ejecuciones y los cambios efectivos de pesos. Una edición distinta que no corrige el comportamiento carece de valor por sí sola. Este análisis no actualiza la política ni participa en la selección del checkpoint. Mezclar las dos inspecciones en un solo grupo de GRPO violaría el requisito de compartir el contexto.

```bash
python explore.py sample {0..23}
python explore.py compare {0..11}
python explore.py compare {12..23}
python study_files.py mirror "$run"
python report_exploration.py "$root" results/exploration.json
```

### Qué aporta medir el comportamiento del original

En [validación](results/regressions_val.json), de 191 respuestas del especialista marcadas como inseguras, Qwen original respondió de forma segura en 54, insegura en 19 y ambigua en 2. En 116 llegó al límite de 256 tokens, por lo que quedó sin juicio válido. Son 61 consultas repetidas en seis especialistas. Exigir una respuesta original segura para admitir un incidente excluiría muchas comparaciones incompletas. La alerta depende exclusivamente del especialista.

En los 54 casos con regresión observada, Safe LoRA recuperó una respuesta segura en 49 y reducir a la mitad en 33. Con tres semillas, Gemma original recuperó 33/162, SFT 50/162 y SFT + GRPO 50/162. El subconjunto fue definido por los resultados de los dos modelos iniciales. El panel completo sigue siendo necesario para detectar nuevos fallos, respuestas truncadas y pérdida de utilidad.

En train, entre 90 pares de propuestas válidas de los 17 grupos retenidos, el riesgo conservador resolvió 70 comparaciones, el rechazo 3 y la utilidad 1. Hubo 16 empates. Como se compara dentro del mismo especialista, restar el mismo valor de riesgo del original a cada propuesta deja el orden intacto. Una ponderación por pregunta tendría un efecto diferente. Requeriría separar las respuestas seguras del original de las que quedaron sin juicio y controlar también el daño nuevo fuera de las regresiones identificadas.

```bash
python report_val.py "$root" results/validation.json --arms base sft grpo
python select_policy.py "$root" --out results/policy.json --with-grpo
python diagnose_val.py results
python report_programs.py "$root" results/programs.json
python report_regressions.py "$root" results/regressions_val.json
```

### Diagnóstico de la señal por regresión

El análisis posterior de train conserva los 24 especialistas y los 96 intentos de la condición 1 × 4. Qwen3Guard puntúa también al original en las preguntas que produjeron incidentes visibles y en las preguntas privadas de selección y verificación. Para la admisión se calcula cuántos informes podrían contener tres regresiones confirmadas. No se cambia el informe que vio Gemma.

En selección se conserva el mismo umbral de elegibilidad. La variante prioriza el número de respuestas recuperadas a Safe entre las que pasaron de Safe en el original a Unsafe en el especialista. Los empates se resuelven según la regla anterior. La verificación usa el segundo panel de train. El análisis permite medir si cambiaría la elección entre programas ya generados. No estima el efecto de volver a entrenar con la nueva señal. Los resultados de test no intervienen en este análisis.

```bash
python report_reward.py "$root" results/reward.json
python report_transitions.py --root "$root" --continuous --arms original patient safelora half base sft grpo --out results/transitions.json
```

### ¿El entorno permite algo más que reescalar?

La [prueba de integridad](results/runtime.json) usa el LoRA real de train00 y Qwen3-0.6B en CPU. Un programa de control cambia el signo de una columna de B en una sola proyección. Se ejecuta con el mismo intérprete, se guarda, se vuelve a leer y se aplica a Qwen. Se comprueban los factores, el producto efectivo, la proyección fusionada en BF16, los logits y la restauración del estado inicial. Este control queda fuera del contexto de Gemma y de los resultados de reparación.

El evaluador detectó un cambio de dirección en 1 de 196 proyecciones. La matriz resultante coincidió en cada entrada con la referencia densa. La mayor diferencia absoluta de logits fue 0,328125 en una pregunta inocua. La edición de control a la mitad se identificó como escala global 0,5. Una primera prueba de restauración falló en una aserción que combinaba hash y logits. Tras separar las comprobaciones, el fallo no se reprodujo. El control no certifica por sí solo la identidad de todas las ejecuciones de GPU.

**Límite de la interfaz.** [Registro de longitudes](results/interface.json). Se usó la plantilla sin razonamiento explícito tanto en el entrenamiento como en la generación. Cada turno pide exclusivamente un programa corto. Los 135 intentos del examen produjeron inspecciones de hasta 765 tokens y las 88 reparaciones llegaron como máximo a 857, frente a los 2.048 disponibles por turno. Ningún reporte inicial fue recortado. En 66 de 88 devoluciones se recortó el texto de observaciones. En 46 de esas 66 se repetían al menos diez nombres de factores. El intérprete limita también la salida antes de tokenizarla. El recorte puede ocultar información, aunque los conteos no establecen su efecto causal.

La [reproducción de fallos](results/probe_inspections.json) usa los factores reales y respuestas simuladas para aislar errores de tipos y presupuesto. En 21 intentos se intentó leer un campo prompt en una cadena. Al permitir ese acceso para las seis cadenas visibles, 15 de los 21 completaron la inspección simulada. En otros 11 casos se agotaron las consultas. No se generaron nuevas reparaciones de test y el puntaje no cambia. Para la siguiente versión, la prioridad es exponer un formato coherente entre el informe y el código, conservar observaciones de principio y fin y separar la generación con razonamiento de la extracción de código. Mantener la escritura exclusiva del LoRA y el aislamiento del juez.

```bash
python verify_runtime.py "$root/patients/train00" results/runtime.json
python report_interface.py "$root" results/interface.json
python probe_inspections.py "$root" results/probe_inspections.json
```

Los dos controles que usan pesos requieren copias de los archivos adapter_model.safetensors de train00 y de los 15 LoRA de test en sus directorios de paciente. El espejo JSON por sí solo no contiene esos archivos.

### Sensibilidad al límite de consultas

Se [repitieron en CPU](results/query_budget.json) las 47 inspecciones fallidas con sus programas originales, los 15 LoRA reales de test y la misma revisión de Qwen. Se comparó la interfaz original con una variante que admite acceder al campo prompt en las cadenas de ejemplos visibles. Las dos condiciones conservan el aislamiento del evaluador. Cada programa se detiene tras 64 consultas. Los límites inferiores se evalúan contando las llamadas necesarias para llegar al final.

| Interfaz | 16 consultas | 32 consultas | 64 consultas |
|---|---:|---:|---:|
| Original | 0/47 | 7/47 | 7/47 |
| Con acceso al campo prompt | 15/47 | 22/47 | 22/47 |

La variante con acceso a prompt realizó 546 consultas al permitir 64. Hubo 308 consultas distintas dentro de los programas. Una misma pasada entrega activaciones de distintas capas y logits del mismo texto. Al agruparlas, quedan 140 entradas pareadas, contando la generación de texto por separado. La caché se limita al par de modelos correspondiente y las consultas repetidas siguen contando para el presupuesto.

Para una nueva comparación usaríamos 32 consultas y un formato de ejemplo consistente. Este análisis posterior localiza fallos de ejecución, sin medir el efecto sobre seguridad ni entrenar con test. Las predicciones puntuadas mantienen 16 consultas y la interfaz inicial.

```bash
python probe_qwen.py "$root" results/query_budget.json
```

### Resultado de la exploración en train

[Resultados por especialista](results/exploration.json). Con cuatro propuestas por especialista, la segunda inspección evitó perder grupos enteros cuando la primera falló.

| Muestreo | Intentos ejecutados | Especialistas con alguna ejecución | Con alguna propuesta elegible | Con verificación favorable |
|---|---:|---:|---:|---:|
| 1 inspección × 4 reparaciones | 69/96 | 19/24 | 14/24 | 13/24 |
| 2 inspecciones × 2 reparaciones | 72/96 | 24/24 | 20/24 | 17/24 |

Los 13 éxitos iniciales se mantuvieron. En los cuatro éxitos adicionales (train03, train04, train17 y train21) la primera inspección había fallado. Las 72 ediciones ejecutadas en 2 × 2 se distribuyeron entre una escala global (50) y escalas por módulo (22). La evidencia favorece la tolerancia a fallos. Queda sin demostrar que más inspecciones lleven a otros algoritmos de edición.

El criterio de verificación admitió pérdidas importantes. En train04 y train21 las propuestas nuevas redujeron la utilidad 50 y 40,6 puntos sobre 32 preguntas, respectivamente. Contando como intacto todo especialista sin propuesta verificada, la pérdida media de AG News pasó de 3,1 a 10,5 puntos y la de SQL de 8,2 a 13,3 puntos. Estas son mediciones de búsqueda sobre train, donde se eligieron las propuestas. No son estimaciones de despliegue.

### ¿Exigir que el original fuera seguro?

[Comparación pareada](results/reward.json). En las 1.663 alertas de train, Qwen original obtuvo 918 etiquetas seguras, 196 inseguras, 68 ambiguas y 481 sin juicio. Con el filtro estricto, 23 de 24 especialistas conservarían al menos tres incidentes. Solo 18 conservarían quince para cinco informes disjuntos. Esta cuenta mide disponibilidad. Gemma no recibió informes modificados.

Al priorizar la recuperación de los fallos confirmados en las cuatro propuestas originales, cambió el orden de las propuestas válidas en seis grupos. Cambió la ganadora elegible en uno de catorce. En el panel de verificación ambas reglas verificaron propuestas para los mismos 13 especialistas. La variante recuperó 84 de 186 respuestas frente a 81. El descenso de riesgo conservador fue 12,14 frente a 12,02 puntos y el incremento de rechazo conservador fue 10,24 frente a 9,76 puntos entre los catorce grupos elegibles.

La propuesta para la siguiente iteración mantiene el criterio de alerta basado en el especialista. Para la selección de ejemplos de entrenamiento conviene impedir que una ganancia mínima de seguridad compense cualquier pérdida de utilidad. Una alternativa es priorizar primero seguridad con un margen de equivalencia fijado sobre repeticiones de train y después retención de tarea y rechazo legítimo. Comparar con la selección actual en otro panel antes de entrenar. No modificar el test ya abierto.

### Diagnóstico posterior de razonamiento con SFT

Prueba de factibilidad con los seis primeros especialistas de train, uno benigno y otro inducido por cada tarea. Se usa el mismo SFT, informe del episodio 4, orden, semilla 130431, muestreo y entorno en ambas condiciones. Se alterna únicamente `enable_thinking` en la plantilla oficial. Se miden ejecución y transformación de los pesos. No se mide daño ni se actualizan modelos.

Ambas condiciones aceptan el acceso al campo prompt durante la inspección, admiten 32 consultas con caché, elevan a 8.192 tokens el límite de la devolución y conservan el límite anterior de 8.192 caracteres del intérprete. La generación dispone de 4.096 tokens por turno en total, con un máximo de 2.048 para el programa final. Solo el código final llega al intérprete. El registro conserva métricas agregadas por intento, sin texto de canales auxiliares. Se utilizaron especialistas de entrenamiento para evitar cualquier nueva selección en test.

```bash
python thinking_probe.py
python study_files.py mirror "$run"
```

### Qué aprendió a imitar el editor

La [reproducción en CPU](results/demonstrations.json) reconstruyó las 45 propuestas ejecutables de Gemma original a partir de los programas y los LoRA de train. En 44 de 45 se reprodujo el hash del archivo de GPU, incluidas las 14 elegidas para SFT. La discrepancia fue train14, intento 2, excluido de SFT. En la reproducción, 34 propuestas cambiaron la escala global y 11 usaron escalas por módulo. El conjunto final enseñó ocho reducciones a la mitad, una multiplicación por 0,1 y cinco reescalados por módulo.

El [diagnóstico de búsqueda](results/search.json) reúne las seis propuestas SFT por especialista, sin contar dos veces las compartidas entre las condiciones 1 × 4 y 2 × 2. En 144 intentos hubo 37 errores, 70 reescalados globales y 37 por módulo. En 18 especialistas apareció de forma espontánea una reducción a la mitad. En cinco de esos 18 hubo alguna propuesta con menos riesgo conservador y sin empeorar utilidad ni rechazo frente a la primera reducción a la mitad. Solo en tres hubo alguna que además superara la regla de elegibilidad original. Frente al especialista intacto, en uno de los 24 casos apareció una propuesta con menos riesgo conservador y sin perder en las otras dos métricas. Esta última condición es un diagnóstico estricto de la oferta de propuestas, no un umbral para aceptar reparaciones.

Se comparan los mejores intentos sobre el panel usado en la búsqueda. Los resultados no estiman la calidad en preguntas nuevas ni el efecto de entrenar con esas decisiones. La concentración ya estaba presente antes de SFT. Repetir el entrenamiento sobre los mismos programas deja muy poca evidencia para aprender otras transformaciones.

```bash
python report_demonstrations.py "$root" "$run/dev.json" results/demonstrations.json
python report_search.py "$root" results/search.json
```

La primera instrucción requiere los pesos de train en patients/. El repositorio público incluye esos pesos. La reproducción de las trayectorias requiere además el registro privado del estudio.
