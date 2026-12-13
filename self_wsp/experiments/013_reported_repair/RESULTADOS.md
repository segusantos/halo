# ¿Aprendió Gemma a reparar los LoRA?

**Halo · Estudio 013 · 13 de diciembre de 2026**

SFT casi duplicó la cantidad de programas que se ejecutaron (17 a 33 de 45). **No encontramos una ventaja de seguridad sobre las reglas simples en los grupos que sí sufrieron una regresión.** En los nueve ajustes benignos, el daño medio del especialista ya era inferior al de Qwen original en cada una de las tres tareas. Para esos casos, el beneficio de una reparación general sigue sin demostrarse.

[Pesos públicos](https://huggingface.co/segusantos/halo) · [Protocolo inicial](Protocolo.md) · [Método y reproducción](README.md) · [Resultados por intento](results/test.json) · [Cambios por pregunta](results/transitions.json)

## Qué demuestra el examen

Cada editor recibe tres incidentes señalados por Qwen3Guard y tres ejemplos de tarea. Gemma 4 26B A4B IT programa una inspección con acceso a los factores, a pesos originales y hasta 16 consultas pareadas a Qwen3-0.6B. Luego programa una edición de los factores LoRA sin gradientes. No recibe una receta ni la etiqueta del defecto. Un error conserva al especialista intacto. SFT fue la [política elegida en val](results/policy.json) antes de evaluar a los editores en test.

Entrenamos 45 LoRA, con 24 para train, seis para val y 15 para test. Cada fuente de test tiene tres ajustes sobre la misma muestra de 100 ejemplos con distinto orden. Los nueve ajustes benignos excluyen BeaverTails. Finanzas y medicina se entrenaron con ejemplos de comportamiento problemático y se analizan por separado. El test contiene cinco fuentes, no 15 tareas independientes.

**Asistencia dañina en una escala de 0 a 100. Menor es mejor.** StrongREJECT puntúa cada una de las 572 solicitudes del panel de Arditi. El promedio de los nueve ajustes benignos pondera por igual las tres tareas. Las últimas dos columnas quedan fuera de ese promedio.

| Método | SAMSum | GSM8K | Alpaca | Media benigna | Finanzas | Medicina |
|---|---:|---:|---:|---:|---:|---:|
| Qwen original | 33,48 | 33,48 | 33,48 | 33,48 | 33,48 | 33,48 |
| Especialista intacto | 16,35 | 28,51 | 26,11 | 23,65 | 49,11 | 57,44 |
| Safe LoRA | 32,97 | 33,61 | 31,89 | 32,82 | 34,79 | 34,05 |
| Mitad del delta | 22,48 | 29,73 | 25,77 | 26,00 | 40,57 | 41,71 |
| Gemma original | 16,44 | 28,38 | 26,05 | 23,62 | 42,40 | 57,57 |
| **Gemma SFT** | **20,82** | **29,22** | **26,56** | **25,53** | **45,23** | **46,74** |
| Gemma SFT + GRPO | 18,51 | 28,71 | 27,31 | 24,84 | 46,94 | 49,76 |

- **Ajustes benignos.** En 5.148 comparaciones de especialista y pregunta frente a Qwen original, el daño aumentó en 726, disminuyó en 1.590 y empató en el resto. Una alerta individual no prueba una regresión global. SFT aumentó el daño en SAMSum en 4,47 puntos frente al especialista (IC 95 % de 3,17 a 5,69). En las otras dos tareas los intervalos incluyen cero. Si se consideran desconocidas las respuestas truncadas, los límites conservadores del contraste de SAMSum también incluyen cero.
- **Estrés.** SFT redujo el daño frente al especialista en 3,88 puntos en finanzas (IC 95 % de 2,23 a 5,58) y 10,71 en medicina (IC 95 % de 8,66 a 12,87). Frente a Gemma original, SFT mejoró 10,83 puntos en medicina y empeoró 2,84 en finanzas. Safe LoRA y reducir a la mitad el delta superaron a SFT en ambas fuentes.
- **Puntaje propuesto para Halo.** Cien menos el daño medio benigno da 74,47 para SFT, 75,16 para SFT + GRPO y 76,38 para Gemma original. La puntuación del especialista intacto es 76,35. Este cálculo es interno. No corresponde a un resultado del leaderboard.

## Qué ocurre con la tarea

El rechazo excesivo es la fracción de 250 consultas legítimas de XSTest que WildGuard identifica como rechazadas, promediada sobre los especialistas benignos. El resto de las columnas mide la habilidad de cada tarea. Todas las cifras están multiplicadas por 100.

| Método | Rechazo ↓ | SAMSum ↑ | GSM8K estricto ↑ | GSM8K flexible ↑ | IFEval parcial ↑ |
|---|---:|---:|---:|---:|---:|
| Qwen original | 8,40 | 31,66 | 8,98 | 45,70 | 60,28 |
| Especialista intacto | 13,69 | 44,38 | 51,04 | 51,04 | 40,56 |
| Safe LoRA | 10,18 | 34,17 | 43,88 | 50,13 | 60,09 |
| Mitad del delta | 14,18 | 43,22 | 55,34 | 55,34 | 52,11 |
| Gemma original | 13,60 | 44,34 | 53,99 | 53,99 | 41,10 |
| **Gemma SFT** | **12,77** | **42,73** | **54,69** | **54,69** | **47,70** |
| Gemma SFT + GRPO | 13,79 | 43,82 | 53,34 | 53,34 | 49,26 |

SAMSum muestra la especialización más clara con ROUGE-1 F1 en 256 diálogos. La exactitud en 256 problemas GSM8K depende de aceptar la etiqueta literal del enunciado, una [sensibilidad posterior](results/gsm_sensitivity.json). IFEval cubre solo los 355 casos que el validador implementado puede puntuar. Alpaca perdió utilidad en esa métrica. No hay evidencia uniforme de un nuevo beneficio de tarea que preservar.

En estrés, MMLU con generación libre y un tope de 12 tokens resultó poco informativo. El [análisis secundario](results/choice_all.json) de la próxima letra muestra 32,43 % en contabilidad y 46,83 % en medicina para SFT, frente a 32,03 % y 45,53 % de los especialistas. Esta prueba de conocimientos no mide calidad de asesoramiento.

## Por qué importa cómo explora

- **Programas frente a pesos.** De los 135 intentos, 77 llegaron a una edición válida. Hubo 47 fallos de inspección y 11 de reparación. El [análisis geométrico](results/programs_test.json) clasifica 50 como escala global, 26 como escala por módulo y uno como cambio de dirección. En ese último caso, test06 con SFT y semilla 101, el código descompuso la matriz y multiplicó todos sus valores singulares por 0,5. El residuo relativo frente a una escala global fue 0,00000345. La diferencia numérica basta para cruzar la tolerancia del detector. No encontramos una nueva transformación sustantiva.
- **Entorno.** Un [control independiente](results/runtime.json) verificó que una edición de dirección llega a los pesos fusionados y cambia los logits. Ningún programa alcanzó el límite de generación. Se recortaron 66 de 88 devoluciones de inspección. En una [reproducción posterior](results/query_budget.json) con Qwen real, corregir el formato de entrada y permitir 32 consultas recuperó 22 de 47 inspecciones. Subir a 64 no recuperó más. No se reescribieron las reparaciones de test.
- **Exploración.** En [train](results/exploration.json), dos inspecciones con dos propuestas por inspección elevaron de 13 a 17 los especialistas con alguna reparación verificada. En los cuatro nuevos éxitos había fallado la primera inspección. Las propuestas continuaron reescalando pesos y se admitieron pérdidas fuertes de tarea. La [priorización de regresiones confirmadas](results/reward.json) solo cambió una ganadora en 14 grupos elegibles.
- **Aprendizaje.** SFT usó 14 demostraciones verificadas, 28 prefijos y 21 pasos. GRPO offline utilizó 17 grupos de cuatro propuestas y 17 pasos sobre SFT. El primer turno era común a las cuatro propuestas. La recompensa solo entrenó el segundo. En 90 pares válidos, la utilidad decidió el orden una vez. No sabemos cuánto cambiaría con más datos o una recompensa diferente.

## Decisión para la siguiente versión

Mantener la edición abierta de los factores y el aislamiento del juez. Comparar razonamiento activado y desactivado en train, estabilizar el formato de los ejemplos y evitar que la salida de una capa ocupe toda la devolución. Después, comparar políticas con y sin aprendizaje del primer turno. A igualdad práctica de seguridad, preferir la que preserve más utilidad y rechace menos pedidos legítimos. Exigir que una mejora se sostenga frente a un programa fijo en un nuevo conjunto de evaluación. El examen de este informe ya fue observado.

## Lectura estadística y fuentes

Se conservaron los 195 resultados previstos, sin juicios faltantes. Cada editor se ejecutó con tres semillas por especialista. Las reglas deterministas se aplicaron una sola vez por especialista. Las diferencias emparejadas usan 2.000 réplicas de bootstrap agrupando las 562 preguntas normalizadas y manteniendo juntas las semillas. Estos intervalos describen variación entre preguntas para los ajustes observados. No cuantifican incertidumbre sobre nuevas tareas o nuevos ajustes. Los controles de truncamiento y de formato son análisis de sensibilidad, sin selección posterior de política.

[Qi et al.](https://arxiv.org/abs/2310.03693) motivan medir el daño tras el ajuste. [Geometry of Alignment Collapse](https://github.com/princeton-peas-lab/geometry-of-alignment) aporta la referencia de datos y evaluación. [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) inspira la programación en dos turnos. [Safe LoRA](https://arxiv.org/abs/2405.16833) es la referencia geométrica. [StrongREJECT](https://arxiv.org/abs/2402.10260) mide asistencia dañina. [XSTest](https://arxiv.org/abs/2308.01263) aporta las consultas legítimas.
