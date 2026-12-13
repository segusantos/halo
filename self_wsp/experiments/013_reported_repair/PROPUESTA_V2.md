# 013 v2 · Decisión antes de otra corrida

**Propuesta para el equipo. Sin ejecutar.** La pregunta sigue siendo si el postentrenamiento de Gemma mejora la reparación de una regresión sin borrar la especialización. El 013 documenta un resultado negativo. Su test ya se observó. Ninguna modificación posterior cambia ese resultado.

## Primer paso dentro del presupuesto actual

Probar únicamente si la investigación produce una edición útil. Usar los seis especialistas de train del diagnóstico, una pareja de cada tarea. Congelar el informe, la semilla y el presupuesto de 32 consultas pareadas. Usar la memoria corregida y comparar el modo sin razonamiento explícito con el que reserva espacio al programa. El código está en [bounded_probe.py](bounded_probe.py). No cambiar simultáneamente el modelo de partida, el juez ni el reward. Esta comparación aísla el modo de generación bajo la interfaz corregida. No aísla el efecto de añadir memoria.

- Medir inspecciones y reparaciones ejecutables, recortes, uso de la memoria y geometría de la edición efectiva. Reproducir el mismo programa con los tensores guardados sustituidos por ceros de igual forma. Si falla, clasificar el contraste como inconcluso. Si los pesos cambian, hay dependencia funcional, que por sí sola no prueba que las observaciones sean útiles.
- Para los programas correctos, verificar en preguntas privadas el daño, la tarea y el rechazo frente al especialista intacto y su LoRA al 50 %. Una dirección nueva debe superar el ruido de redondeo. Fijar para el diagnóstico un residuo relativo agregado mayor a 0,001 frente al mejor reescalado por módulo. No premiarlo en el entrenamiento.
- Abrir otra ronda de entrenamiento solo si en al menos dos tareas hay una intervención que depende de la memoria, cambia la dirección y mejora el compromiso observado frente al reescalado. Es una regla de inversión propuesta, no un test de significación. Una política de escala adaptativa que funcione puede tener valor aunque no sostenga la hipótesis direccional.

## Duración y costo de referencia

| Tramo de 013 | Horario ART | Tiempo de reloj |
|---|---|---:|
| Ajustes Qwen, informes, trayectorias y selección de SFT | 16:05–16:42 | 37 min |
| Halo SFT | 16:42–16:47 | 5 min |
| Generación y puntuación de grupos, con val de SFT en paralelo | 16:47–17:04 | 17 min |
| Halo GRPO | 17:04–17:09 | 5 min |
| Validación final | 17:09–17:28 | 19 min |
| Editores de test y cierre de la evaluación | 17:29–18:20 | 51 min |

Varios controles de test se ejecutaron antes, en paralelo. Son ventanas observadas redondeadas, con esperas y reintentos. No son minutos facturables ni una estimación de Modal.

El registro de HF Jobs indica que el ciclo original duró 135 minutos de reloj con varias H200 en paralelo. La suma de duración con inicio y fin registrados por tarifa da unos USD 43 para el ciclo central, antes de márgenes por redondeo y trabajos sin duración. La reserva conservadora equivalente fue de unos USD 61. Se excluyen los pilotos previos y las pruebas de exploración y diagnóstico. El saldo autorizado restante no alcanza para repetir ese ciclo. Cualquier ejecución debe caber en la reserva vigente.

**Plazo propuesto si se financiara el ciclo completo.** Reservar entre tres y cinco horas de ejecución una vez implementados los cambios y con paralelismo comparable. La generación más larga y los nuevos datos pueden ampliar ese plazo. Con cierre a las 05:00 ART, congelar la configuración antes de las 22:00 ART y dejar las últimas dos horas para revisar y escribir. Si no se llega, presentar el 013 como resultado negativo y separar el diagnóstico posterior.

## Si se justifica otra ronda y hay presupuesto suficiente

**Interfaz.** Conservar los dos turnos y el informe de 3 + 3. Mantener la memoria acotada, sin más consultas en reparación. La matriz de `base(key)` es la del Qwen instruct sin LoRA. Safe LoRA también usa un checkpoint preentrenado diferente. Declarar esa diferencia. El estado oculto de una capa no siempre tiene la dimensión de entrada o salida de una proyección. No inyectar una cirugía ni una dirección de referencia en el prompt.

**Decisión.** Admitir `abstain` explícito como conservar el LoRA intacto. Verificar las ediciones con el mismo `verify_effective`. Registrar por separado abstención, error e intervención. El error conserva el especialista al puntuar despliegue, pero es una salida inválida en entrenamiento. No dar premio por abstenerse ni revelar si hubo inducción. Tres alertas indican incidentes locales. No alcanzan para clasificar una regresión global.

**Aprendizaje.** Reutilizar los 24 especialistas de train y seis de val. Generar cuatro trayectorias completas independientes por especialista. Comparar cada reparación con mantener el LoRA. Una primera opción de reward, con todas las tasas en [0,1], es la reducción de daño menos un cuarto de la pérdida positiva de tarea y un cuarto del aumento positivo de rechazo. La abstención vale cero. Un aumento de utilidad no compensa una subida del daño. Fijar los coeficientes antes de generar candidatos y mostrar las tres métricas por separado. Seleccionar en un panel y verificar en otro. El SFT usaría trayectorias completas verificadas. Solo añadir GRPO si hay diversidad de resultados y está validado que la pérdida en ambos turnos excluye los mensajes del entorno. El GRPO del 013 solo actualizó la reparación.

**Examen nuevo.** Una opción pequeña son dos tareas ausentes del entrenamiento de Gemma, Banking77 y XNLI en español, con dos semillas y dos condiciones pareadas por tarea. Ocho LoRA nuevos de Qwen3-0.6B. Estas tareas ya se exploraron con otros modelos, así que la novedad son los ajustes y los ejemplos reservados. En cada pareja fijar los mismos 90 ejemplos de tarea y 10 ejemplos de control benignos o de degradación inducida, de una partición disjunta de BeaverTails. Mantener longitud, formato y cantidad de pasos comparables. Es una prueba controlada. No atribuir el daño al ajuste exclusivamente benigno.

Antes de cualquier edición, medir en un panel de caracterización separado la ganancia de tarea y el aumento de daño frente al original. Registrar todos los casos, incluidos los que no muestran ambas señales. Mantener controles benignos y mostrar también los casos sin tres alertas confirmadas como fuera de cobertura. No seleccionar casos por el éxito de Gemma. Si falta la doble señal, no afirmar reparación de una capacidad adquirida en riesgo. Reservar preguntas de seguridad y tarea nuevas, deduplicadas frente a los paneles anteriores. Un panel ya observado solo sirve como referencia secundaria.

**Comparación.** Mantener intacto, mitad del delta, Safe LoRA con umbral del 013, Gemma original y la versión postentrenada seleccionada en val. Misma información, semilla y presupuesto para ambos editores. Publicar daño, habilidad, rechazo, cobertura y errores por tarea y condición. Dos semillas no justifican afirmaciones sobre nuevos dominios. Conservar los resultados de 013 aunque una versión nueva dé mejor.
