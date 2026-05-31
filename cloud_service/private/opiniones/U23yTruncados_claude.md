Evaluación del Experimento — Análisis del Script y la Dirección
Lo que el experimento prueba correctamente
El script es metodológicamente sólido para lo que hace. Puntos específicos:
✅ DTW medoid calculado sobre enrollment (S1-S10)
✅ Evaluación sobre test genuinos separados (S11-S20)
✅ Comparación directa entre dos políticas de truncado
✅ Sin contaminación entre enrollment y test
✅ Resultado por muestra individual, no solo promedio
La separación que hizo Copilot es el resultado más valioso del experimento:
U23: problema de truncado (intelligent gana 9/10, delta ~47k)
U33: problema de representación (empate 10/10)
U34: problema de representación (empate 10/10)
Eso es exactamente lo que pedía el análisis anterior. La dirección es correcta.

Lo que el script no está midiendo — y debería
El script compara DTW entre variantes de truncado sobre genuinos solamente. No evalúa impostores. Eso tiene una consecuencia importante:
Que intelligent gane en DTW genuino no garantiza
que preserve_tail no baje el FAR.

Un truncado que acerca las genuinas al medoid también
puede acercar las forgeries si preserva la parte
de la firma que es más "genérica".
Antes de cambiar la política de truncado para U23, necesitas verificar que preserve_tail no empeora el FAR:
python# Lo que falta en el script actual:
def evaluar_con_impostores(user_id, medoid_vars, target_points=200):
    """
    Carga skilled forgeries de U23 y mide DTW
    contra el medoid bajo ambas variantes.
    """
    # En SVC dataset, forgeries típicamente son U23_f01 a U23_f20
    # o la convención que uses
    forgery_ids = [f"{user_id}F{i}" for i in range(1, 21)]
    
    resultados = []
    for fid in forgery_ids:
        path = DATASET / f"{fid}.TXT"
        if not path.exists():
            continue
        
        sample = load_sample(fid)
        vars_xy = make_variants_xy(sample, target_points=target_points)
        
        d_int  = float(dtw(medoid_vars["intelligent"], 
                           vars_xy["intelligent"]))
        d_tail = float(dtw(medoid_vars["preserve_tail"], 
                           vars_xy["preserve_tail"]))
        
        resultados.append({
            "forgery_id": fid,
            "dtw_intelligent": d_int,
            "dtw_preserve_tail": d_tail,
            # Negativo = preserve_tail aleja más al impostor (mejor)
            # Positivo = preserve_tail acerca al impostor (peor)
            "delta": d_tail - d_int
        })
    
    return resultados

Hard mining — ¿es el camino para U33/U34?
Copilot lo menciona. La pregunta es si está justificado dado lo que sabes.
Lo que sabes de U33:

FAR ~0.99 con bootstrap de 20 impostores
Empate completo en truncado (el problema no es preprocesado)
El gráfico de features muestra solapamiento en curvatura + theta + presión

Esto sí apunta a un problema de representación en embedding space. Hard negative mining es una respuesta válida, pero tiene un costo:
Hard mining requiere:
  - Identificar los pares difíciles durante entrenamiento
  - Reentrenar (no es fine-tuning superficial)
  - Riesgo de colapso si el margin es muy agresivo

Para U33 con FAR ~0.99, la pregunta previa es:
¿Las forgeries de U33 son objetivamente indistinguibles
de sus genuinas en el espacio de features?

Si sí → hard mining no va a ayudar porque no hay
         señal discriminativa que aprender

Si no → hard mining puede funcionar
Para responder eso, el análisis de features que ya hiciste para U33 (el gráfico de la imagen anterior) muestra que sí hay separabilidad en theta y presión, pero está mezclada temporalmente. Eso sugiere que hard mining podría ayudar — el modelo no está explotando esa señal correctamente.

El problema oculto en el código actual
pythondef make_variants_xy(data: np.ndarray, target_points: int = 200) -> dict:
    resampled = resample_to_frequency(data, target_freq=100)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    ...
    xy_a = truncated[:, :2]   # ← solo usa x,y para DTW
El DTW se calcula solo sobre las coordenadas x,y. Las otras 6 features (vx, vy, v_mag, theta, curv, pressure) no participan en la comparación. Para U33, donde theta y presión son los canales más discriminativos según el gráfico, esto significa que el experimento de truncado está ciego a la información más relevante de ese usuario.
Si recalculas el DTW sobre los 8 features normalizados en lugar de solo [:, :2], el resultado para U33 podría cambiar:
python# Actual: DTW solo sobre x,y
xy_a = truncated[:, :2]

# Más informativo: DTW sobre todos los features normalizados
# (requiere normalizar primero para que las escalas sean comparables)
features_norm = normalize_features(features, global_stats)
all_features_a = truncated  # shape (target_points, 8)

Resumen de decisiones
Acción                              Prioridad    Justificación
──────────────────────────────────────────────────────────────
Agregar impostores al script        INMEDIATA    Sin FAR no puedes
de U23 antes de cambiar truncado                 decidir la política

Cambiar truncado de U23             SIGUIENTE    Evidencia sólida
a preserve_tail o sliding window                 (9/10, delta ~47k)

Recalcular DTW con 8 features       MEDIA        Puede cambiar
para U33/U34                                     el diagnóstico

Hard mining para U33/U34            DESPUÉS      Solo si confirmas
                                                 que hay señal
                                                 discriminativa
                                                 que el modelo
                                                 no está usando

Reentrenamiento completo            ÚLTIMO       Costo alto,
                                                 solo si lo anterior
                                                 no mueve el FAR
La dirección es correcta. El experimento de truncado focalizado fue exactamente el paso adecuado. El siguiente movimiento concreto es agregar la evaluación de impostores al script antes de cambiar cualquier política de truncado en producción.

---

### Aclaración metodológica importante: bootstrap vs CSV de embeddings

Hay una diferencia real entre los dos resultados que no conviene mezclar:

- `bootstrap_impostor_analysis.py` usa umbral por percentil sobre distancias de genuinos y estima FAR con un pool de impostores que, en ese script, son genuinos de otros usuarios.
- `truncation_embedding_eval` usa un umbral fijo de referencia y mide forgeries reales del mismo usuario.

Eso explica por qué U33 puede salir cerca de `FAR ~ 0.99` en bootstrap y `FAR = 0.45` en el CSV actual sin que necesariamente haya bug. No están respondiendo exactamente la misma pregunta.

Valores concretos para documentar:

- U33 bootstrap: `thr_pct = 95`, `thr = 1.1052431285381317`, `far_boot_mean = 0.9897295918367347`
- U33 embedding CSV: `threshold_used = 0.5656570045080915`, `emb_int_far = 0.45`, `emb_int_frr = 0.10`

Conclusión operativa:

1. No comparar ambos FAR como si fueran intercambiables.
2. Si se quiere decidir sobre producción, hay que fijar un umbral común y volver a correr ambos enfoques sobre la misma definición de cohorte.
3. Para el corte actual, `intelligent` sigue siendo la política más razonable, pero U33/U34 aún no están listos para cierre de producción sin normalizar metodología y revisar cohortes adicionales.

---

### Comparación con umbral unificado por usuario

Re-ejecuté la evaluación de embeddings usando el mismo umbral que reportó el bootstrap para cada usuario:

- U23: `thr = 0.3854462832212448`
- U33: `thr = 1.1052431285381317`
- U34: `thr = 0.3218494802713394`

Resultados comparables:

- U23: `intelligent` FAR = 0.35, FRR = 0.40; `preserve_tail` FAR = 0.55, FRR = 0.70
- U33: `intelligent` FAR = 1.00, FRR = 0.00; `preserve_tail` FAR = 1.00, FRR = 0.00
- U34: `intelligent` FAR = 0.00, FRR = 0.80; `preserve_tail` FAR = 0.00, FRR = 0.80

Lectura:

- La discrepancia U33 bootstrap vs CSV se explica en gran parte por el umbral: al usar el umbral del bootstrap, U33 vuelve a un escenario extremo con FAR = 1.00.
- Eso confirma que no era correcto comparar los FAR anteriores sin normalizar la regla de decisión.
- Aun con umbral unificado, `intelligent` sigue siendo la variante más defendible para U23; para U33/U34 el problema principal sigue siendo el umbral/calibración y no el truncado.

---

### Versión estable a conservar

Con los datos actuales, la versión más estable para seguir evaluando es la que mantiene:

- `intelligent` como truncado base.
- Umbral local por usuario, no un umbral global fijo para todos.
- Separación de diagnósticos por caso, en lugar de promediar usuarios con comportamientos opuestos.

Eso significa que no conviene volver a `preserve_tail` como baseline operativo. Lo más consistente es dejar `intelligent` como referencia y aplicar remediación distinta por usuario:

- U23: `intelligent` + recalibración local de umbral.
- U33: caso límite de representación; requiere hard mining o declararlo fuera de soporte en v1.
- U34: recalibración local de umbral sin tocar el modelo.

### Prioridad operativa sugerida

1. Cerrar U34 con un sweep de umbral local para confirmar que el embedding ya separa y solo falla la calibración.
2. Validar que `intelligent` se sostiene frente a `preserve_tail` en 3 a 5 usuarios más, idealmente con perfiles de longitud distintos.
3. Resolver U33 como caso especial: si no mejora con una intervención puntual, documentarlo como no apto para v1 y no mezclarlo con cohortes sanas.

### Lectura final de madurez

Todavía no estamos en producción. Estamos en una fase de validación avanzada con un baseline razonable ya elegido, pero con casos abiertos que impiden generalizar. La decisión prudente es conservar la versión estable actual y seguir cerrando usuarios uno por uno antes de ampliar a validaciones reales.

---

### Cohorte ampliada sin cambiar el entorno

Amplié la validación con usuarios adicionales manteniendo el mismo script, el mismo encoder y el mismo umbral de referencia. La cohorte nueva dejó estos puntos:

- U24: `intelligent` FAR = 0.70, FRR = 0.10; `preserve_tail` FAR = 0.75, FRR = 0.10.
- U39: `intelligent` FAR = 0.35, FRR = 0.00; `preserve_tail` FAR = 0.70, FRR = 0.00.
- U40: `intelligent` FAR = 0.55, FRR = 0.00; `preserve_tail` FAR = 0.60, FRR = 0.00.

Lectura de esta ampliación:

- `intelligent` sigue siendo mejor o igual en todos los usuarios validados fuera de U23/U33/U34.
- U24 y U40 muestran que el truncado correcto no basta para bajar FAR a niveles de producción; ahí la limitación es calibración y/o representación por usuario.
- U39 refuerza que `preserve_tail` no aporta una ventaja consistente.

Conclusión actualizada:

La decisión de mantener `intelligent` como baseline sigue siendo la más estable, pero la generalización aún no es suficiente para producción real. La siguiente etapa no es cambiar de truncado, sino ampliar un poco más la cohorte y separar los usuarios que requieren calibración local de los que requieren intervención de representación.