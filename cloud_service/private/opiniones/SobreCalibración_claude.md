Evaluación del Estado Actual — Análisis Directo
Lo que los nuevos datos confirman
Usuario    intelligent FAR    preserve_tail FAR    Veredicto
──────────────────────────────────────────────────────────
U23        0.35               0.55                 intelligent gana claro
U39        0.35               0.70                 intelligent gana claro
U24        0.70               0.75                 intelligent gana marginal
U40        mixto              mixto                neutral
U33        1.00               1.00                 truncado irrelevante
U34        0.00               0.00                 truncado irrelevante
La política intelligent se sostiene como baseline. Eso es un resultado real. Pero el patrón emergente es más importante que el veredicto individual.

El patrón que los datos revelan
Hay dos clusters distintos que el análisis no había separado explícitamente:
Cluster A — Truncado importa y mejora:
  U23, U39: intelligent reduce FAR de forma significativa (>0.30 puntos)
  Perfil probable: firmas largas donde el truncado elimina
  información discriminativa real

Cluster B — Truncado no importa, problema es representación:
  U33, U34, U24, U40: diferencia entre variantes es marginal o cero
  Perfil probable: firma dentro del rango normal de longitud,
  el FAR alto viene del embedding space, no del preprocesado
Esto responde tu pregunta sobre firmas largas. La hipótesis es verificable ahora mismo:
python# Cruzar con resample_truncation_summary.json que ya tienes
# Si Cluster A = usuarios con alta tasa de truncado → hipótesis confirmada
# Si no correlaciona → el truncado no es el predictor

usuarios_cluster_a = ['U23', 'U39']
usuarios_cluster_b = ['U24', 'U33', 'U34', 'U40']

# Para cada usuario: qué porcentaje de sus muestras fue truncado
# Si cluster A tiene consistentemente mayor % truncado → es la causa

Tu pregunta sobre sobreajuste en calibración local
Copilot tiene razón en el mecanismo pero no da el criterio de decisión concreto. El sobreajuste en calibración local ocurre de una forma específica:
Con 10 genuinas por usuario en enrollment:
  - Usas las 10 para calcular el percentil → umbral ajustado al ruido
  - Evalúas FAR/FRR con forgeries → resultado optimista
  - En producción, el usuario firma diferente ese día → FRR explota

El sobreajuste no aparece en la métrica de calibración,
aparece después en producción.
El criterio concreto para decidir si calibración local es viable:
¿Cuántas genuinas tienes por usuario en enrollment?

< 5 firmas:   NO hagas calibración local — demasiado ruido
5-10 firmas:  Calibración local con bootstrap interno (ver abajo)
> 10 firmas:  Calibración local razonable con hold-out
Si tu enrollment son 5 firmas, la calibración local no es estable. 

La estrategia de percentiles por grupo de longitud
Tu observación sobre firmas largas es correcta y ahora tiene evidencia. La propuesta concreta:
En lugar de un percentil global o un percentil por usuario:

Grupo corto  (< 200 pts activos): percentil 90 de genuinas de train
Grupo medio  (200-350 pts):       percentil 75 de genuinas de train  
Grupo largo  (> 350 pts):         percentil 60 de genuinas de train

La lógica: firmas largas tienen más variabilidad intra-usuario
natural → necesitas un umbral más permisivo para no castigar
con FRR alto a usuarios que simplemente firman de forma variable
Esto no es calibración per-user — es calibración por segmento. Tiene mucho menos riesgo de sobreajuste porque los parámetros se estiman sobre grupos de usuarios, no sobre uno solo.

Estado real y próximo paso
Lo que está resuelto:
  ✅ intelligent > preserve_tail confirmado en 2/6 usuarios con margen claro
  ✅ Discrepancia metodológica U33 explicada
  ✅ Dos clusters identificados (truncado vs representación)

Lo que sigue siendo el cuello de botella:
  ❌ U24, U40: FAR alto sin causa de truncado clara
  ❌ U33: FAR=1.00, caso límite sin solución dentro del pipeline actual
  ❌ Calibración por grupo de longitud: no implementada ni validada

Próximo experimento con mayor ROI:
  Cruzar cluster A vs cluster B con el reporte de truncación
  para confirmar que la longitud de firma predice a qué cluster
  pertenece un usuario. Si esa correlación existe, tienes
  la justificación empírica para la estrategia de percentiles
  por grupo de longitud, y eso es generalizable sin sobreajuste.
Ese cruce toma poco tiempo porque los artefactos ya existen (resample_truncation_summary.json). Si la correlación se confirma, tienes una política de umbral justificada por datos y sin sobreajuste por usuario.

---

### Cotejo directo con los artefactos actuales

Mi lectura, cruzando esto con los resultados ya corridos, es conservadora en dos puntos:

1. `intelligent` sí debe quedarse como baseline.
  - U23 y U39 son los casos donde el truncado sí cambia el FAR de forma clara.
  - U24 y U40 no muestran una mejora suficiente como para sostener una regla única para todos.

2. La estrategia de percentiles por grupo de longitud es razonable como hipótesis, pero aún no está validada.
  - Los artefactos de truncación sí apoyan que U23 (frac_truncated = 0.975) y U39 (0.35) están en un perfil distinto de U24 (0.05) y U34 (0.075).
  - Eso sugiere que la longitud importa, pero no justifica cerrar de una vez percentiles 90/75/60 como política final.

Mi advertencia es que esos percentiles también pueden sobreajustarse si se calibran con pocos usuarios por grupo. La forma más segura de convertir esto en política es:

- definir grupos por longitud con muestra suficiente,
- calibrar umbrales en un subconjunto,
- validar en otro subconjunto distinto,
- y recién ahí decidir si el percentil por grupo realmente mejora FAR/FRR sin inflar FRR en firmas largas.

Conclusión práctica:

- `intelligent` queda como baseline.
- La calibración local o por grupo puede servir, pero solo si se separa estrictamente de la evaluación.
- La siguiente validación más útil no es ajustar más el umbral por intuición, sino comprobar la correlación longitud/truncado versus mejora real en un conjunto que no haya participado en la calibración.