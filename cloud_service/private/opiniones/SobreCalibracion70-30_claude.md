Análisis de los Resultados de Calibración por Grupos
Respuesta directa antes del análisis: la opción C es la prioritaria, no A ni B.

Estado de evidencia reciente

- La estrategia por grupos sí parece prometedora.
- `intelligent_truncate` debe mantenerse como baseline.
- La LSTM no debe tocarse todavía.
- La lectura de longitud debe basarse en el resumen real de resampleo; U33 no pertenece al grupo de Largas.
- La bitácora debe registrar la calibración 70/30 y la necesidad de aislar el grupo largo antes de decidir producción.

Gráfica de referencia

![Calibración 70/30 por grupo de longitud](../group_calibration_out/percentiles_summary.png)

Lo que los números dicen
Grupo      n    EER baseline    EER calibrado    Veredicto
──────────────────────────────────────────────────────────
Cortas     13   ~0.13           0.091            ✅ Mejora real
Medianas   22   baseline        0.076            ✅ Mejora real
Largas      5   baseline        0.302            ❌ Empeora severamente
Cortas y Medianas mejoran — eso es evidencia sólida de que la estrategia por grupos funciona para la mayoría del dataset. Pero el grupo Largas con EER=0.302 es una señal de alarma que no puedes ignorar antes de aplicar nada.

Lectura correcta del grupo Largas

Los usuarios largos reales, según `resample_truncation_summary.json`, son U15, U16, U17, U23 y U9. U33 no está en este grupo; U33 cae en una firma corta/intermedia con `median_resampled_len` de 187.5. Por tanto, U33 no debe usarse para explicar el fallo de Largas.

Por qué la opción A es prematura
Aplicar los umbrales de Cortas y Medianas ahora, con el grupo Largas roto, crea un sistema inconsistente en producción:
Usuario largo nuevo → ¿qué umbral usa?
  - Si usa el global → inconsistente con el resto
  - Si usa el de Largas → EER=0.302 es inaceptable
  - Si no tiene categoría asignada → fallo silencioso
El sistema necesita una política completa antes de deployar cualquier parte. Aplicar solo dos tercios de la estrategia introduce casos borde sin manejo definido.

Por qué el grupo Largas falla — hipótesis a verificar
Con solo 5 usuarios el percentil 86 se está ajustando a muy pocas muestras genuinas en el split 70/30. El cálculo:
5 usuarios largos × ~7 genuinas de train (70%) = ~35 muestras
para estimar el umbral del grupo completo

Eso es insuficiente. El percentil 86 sobre 35 muestras
tiene una incertidumbre enorme.
Pero hay una segunda hipótesis que debes verificar: los usuarios largos son exactamente los del Cluster A del análisis anterior (U23, U39). Si esos usuarios tienen FAR alto estructural por problemas de representación además del truncado, ningún umbral va a bajar el EER a niveles razonables.
python# Verificar cuáles son los 5 usuarios largos
# y cruzar con los resultados de embedding FAR individuales

usuarios_largos = [u for u, stats in truncation_summary.items() 
                   if stats['grupo'] == 'largo']

print(usuarios_largos)
# Si U23 o U33 están aquí → el EER=0.302 está contaminado
# por casos límite conocidos

La decisión correcta
Opción C, pero con un objetivo específico:
No es "analizar usuarios largos en general" — es responder estas dos preguntas concretas:
Pregunta 1: ¿Cuáles son los 5 usuarios del grupo Largas?
            ¿Están U23/U33/U34 incluidos?

Pregunta 2: Si excluyes los casos límite conocidos del grupo Largas,
            ¿cuántos usuarios quedan y cuál es el EER?
Si después de excluir U33 (caso límite confirmado) el grupo Largas queda con 4 usuarios y el EER baja a rango razonable, entonces la estrategia por grupos sí funciona — solo necesitas más datos para ese grupo antes de deployar.
Si el EER sigue alto incluso sin U33, entonces el problema es estructural en firmas largas y necesitas investigar por qué antes de cualquier decisión de umbral.

Lo que sí puedes hacer ahora en paralelo
Mientras investigas Largas, puedes documentar la estrategia de Cortas y Medianas como validada pero en espera — no deployada. Eso preserva el trabajo sin crear inconsistencias en producción:
markdown### Estado de calibración por grupos — pendiente de cierre

- Cortas (n=13):   EER 0.091 — estrategia validada, en espera de
                   resolución del grupo Largas antes de deploy
- Medianas (n=22): EER 0.076 — estrategia validada, en espera
- Largas (n=5):    EER 0.302 — requiere investigación adicional

Bloqueante: no aplicar ningún grupo hasta tener política
completa para los tres, o política explícita de fallback
para usuarios sin grupo asignado.

Punto 2 aplicado

La calibración 70/30 ya muestra una separación útil entre grupos:

- Cortas: percentil 91, holdout con FRR bajo y FAR por debajo del colapso de Largas.
- Medianas: percentil 91, también con mejora clara en holdout.
- Largas: percentil 86, pero con FAR de holdout elevado; aquí la muestra es demasiado pequeña y el umbral queda inestable.

Punto 3 aplicado

El siguiente diagnóstico no debe centrarse en U33 como candidato de Largas, sino en los cinco usuarios largos reales. La pregunta operativa ahora es:

1. ¿Cuál de esos cinco usuarios largos está inflando el umbral?
2. ¿Baja el EER de Largas al excluir un solo outlier y recalibrar?
3. Si no baja, entonces el problema es estructural del grupo y no un caso aislado.

Conclusión de bitácora

La evidencia actual justifica documentar el resultado como prometedor pero no cerrarlo aún para producción. Cortas y Medianas pueden quedar marcadas como validación positiva; Largas queda como frente abierto de investigación.

### Estado de madurez actualizado

```text
Componente                        Estado
──────────────────────────────────────────────────────────────
intelligent_truncate como base    ✅ Congelado, evidencia sólida
Calibración Cortas (EER=0.091)    ✅ Validada, lista con monitoreo
Calibración Medianas (EER=0.076)  ✅ Validada, lista con monitoreo
Calibración Largas (EER=0.302)    ⚠️  Muestra insuficiente,
                                      diagnóstico individual pendiente
U33 (Cortas, FAR estructural)     ❌  Caso límite, fuera del scope v1
LSTM — no tocar                   ✅  Correcto, sin justificación
                                      para reentrenar ahora
```

### Análisis final de la corrección

La corrección sobre U33 es importante: U33 no contamina el grupo Largas porque su `median_resampled_len` es 187.5. Eso desplaza el foco hacia los usuarios largos reales: U15, U16, U17, U23 y U9.

La lectura más prudente es esta:

- U23 sí es un candidato real dentro de Largas y ya mostró FAR estructural alto en experimentos previos.
- U17 también pertenece a Largas, pero no se ha medido individualmente con el mismo nivel de detalle.
- U15, U16 y U9 todavía necesitan diagnóstico individual para saber si el EER=0.302 está concentrado en uno o varios usuarios.

### Decisión práctica recomendada

1. Ejecutar diagnóstico individual de los cinco usuarios largos reales.
2. Si U23 explica la mayor parte del error, documentarlo como caso especial dentro de Largas.
3. No congelar un umbral de Largas para producción todavía; usar fallback global para ese grupo.
4. Mantener Cortas y Medianas como calibraciones validadas con monitoreo.

### Riesgo de la exclusión de outliers

Aunque excluir un outlier puede bajar el EER de Largas, el grupo seguiría con muy pocos usuarios para una calibración estable. Con 4 usuarios largos, el split 70/30 sigue siendo estadísticamente débil. Por eso, cualquier mejora debe documentarse como evidencia exploratoria, no como política final.

### Necesidad de ampliar la muestra

Además del diagnóstico individual de FAR/FRR, conviene ampliar el número de muestras para que el análisis tenga mayor resolución. Con pocos usuarios por grupo, cualquier percentil se mueve demasiado por ruido y los resultados pueden cambiar por un solo caso atípico.

La recomendación práctica es:

1. Mantener la evaluación actual como línea base.
2. Recolectar más firmas, especialmente para el grupo Largas.
3. Repetir FAR/FRR y recalibración cuando haya más masa estadística.
4. Tratar los resultados actuales como evidencia útil, pero todavía preliminar.

### Medida mínima de los usuarios largos reales

Con el umbral actual del grupo Largas (`0.7220367360`), la medición mínima individual quedó así:

- `U15`: FRR 0.0625, FAR 0.1639
- `U16`: FRR 0.2000, FAR 0.4032
- `U17`: FRR 0.3750, FAR 0.0492
- `U23`: FRR 0.1333, FAR 0.0645
- `U9`: FRR 0.0000, FAR 0.2903

Lectura rápida: `U16` es el peor caso en FAR dentro de este grupo, mientras que `U17` presenta el FRR más alto. `U23` no es el único usuario problemático, pero sigue siendo relevante para el diagnóstico porque combina longitud larga con comportamiento inestable.

### Exclusión uno por uno en Largas

Se ejecutó una prueba exploratoria quitando un usuario largo a la vez y recalibrando el grupo restante:

- Excluyendo `U15`: proxy EER 0.0667
- Excluyendo `U16`: proxy EER 0.0957
- Excluyendo `U17`: proxy EER 0.2304
- Excluyendo `U23`: proxy EER 0.3553
- Excluyendo `U9`: proxy EER 0.2383

Lectura rápida: `U23` es el caso que más empeora el grupo al estar presente, seguido por `U9` y `U17`. `U15` y `U16` parecen menos contaminantes para la calibración grupal, aunque `U16` sigue siendo el peor en FAR individual.

Conclusión operativa

La hipótesis de que `U23` era solo uno de varios usuarios difíciles se confirma parcialmente: no es el único, pero sí es el que más carga el grupo hacia un peor EER en esta prueba leave-one-out. Aun así, el grupo Largas sigue siendo demasiado pequeño para fijar un umbral final de producción.
Eso es lo que debería ir en la vitácora ahora mismo, no una decisión de deploy parcial.