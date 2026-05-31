Lo que el gráfico dice realmente, feature por feature
Curvatura — señal útil pero ruidosa
Los picos de forgeries (~índices 30, 50, 150, 230, 500) son claramente más altos. Pero el problema es que son picos esporádicos, no una distribución sostenida. Un LSTM puede capturar esto, pero un centroide L2 no — el centroide promedia y esos picos se diluyen. Esto explica parcialmente por qué la separación en embedding space es insuficiente para U33.
vx / vy / v_mag — solapamiento real en tramo inicial (0-150)
El tramo 0-150 tiene solapamiento genuino entre clases. Después de 300, ambas clases colapsan a cero — esto es padding o firma terminada. Lo relevante: las forgeries tienen actividad residual tardía (~índice 560) que los genuinos no tienen. Esa asimetría temporal es información que el truncado a 400 destruiría si la firma llega hasta 560+.
Theta — el canal más discriminativo de este usuario
La divergencia es clara y sostenida desde ~índice 150. Los genuinos se estabilizan cerca de 0, las forgeries suben y se mantienen elevadas hasta ~350. Este es el canal que más debería pesar en el embedding de U33, pero un modelo entrenado globalmente no puede especializar pesos por usuario.
Pressure — información real pero con un problema grave
Mira el patrón azul (genuino): presión alta constante hasta ~150, luego cae abruptamente a cero. Eso es una firma corta. Las forgeries tienen actividad hasta ~580. Esto sugiere que U33 tiene firmas genuinas significativamente más cortas que las forgeries. Esa diferencia de duración es en sí misma una señal discriminativa que el modelo debería capturar, pero si el centroide se calcula sobre embeddings truncados uniformemente, se pierde.

El problema de fondo que el gráfico revela
Firmas genuinas U33:   activas hasta ~150-200 (firma corta)
Forgeries U33:         activas hasta ~560-580 (firma larga)

Después del resampleo a 100Hz y padding a 400:
  Genuino:  ~150 puntos reales + 250 de padding
  Forgery:  ~560 puntos → TRUNCADO a 400
Esto significa que el modelo ve genuinos con mucho padding y forgeries truncadas. El Masking ignora el padding, pero el LSTM procesa secuencias de longitud muy diferente para las dos clases de U33. El centroide de U33 está sesgado hacia la representación de firmas cortas.

Lo que Copilot dice que es correcto
La combinación curvatura + theta + presión como señal discriminativa para U33 es válida. La conclusión de que el centroide solo no es suficiente también es correcta.
Lo que falta en ese análisis: no menciona la asimetría de duración entre clases, que es probablemente la causa más directa de la confusión en U33.

Qué hacer con U33 específicamente
Paso 1 — Verificar la hipótesis de duración
pythondef analizar_duracion_por_clase(user_id, dataset):
    """
    Antes de cualquier cambio, verifica si la diferencia
    de duración entre genuine y forgery es real.
    """
    genuinos  = [s for s in dataset if s['user'] == user_id 
                 and s['label'] == 'genuine']
    forgeries = [s for s in dataset if s['user'] == user_id 
                 and s['label'] == 'skilled_forgery']
    
    def longitud_activa(muestra):
        # Puntos no-padding (donde la máscara es 1)
        return int(muestra['mask'].sum())
    
    lon_g = [longitud_activa(s) for s in genuinos]
    lon_f = [longitud_activa(s) for s in forgeries]
    
    print(f"U{user_id} genuinos  — media: {np.mean(lon_g):.0f}, "
          f"std: {np.std(lon_g):.0f}")
    print(f"U{user_id} forgeries — media: {np.mean(lon_f):.0f}, "
          f"std: {np.std(lon_f):.0f}")
    
    # Si la diferencia es > 100 puntos, la duración ES la señal
    diferencia = abs(np.mean(lon_g) - np.mean(lon_f))
    print(f"Diferencia media: {diferencia:.0f} puntos "
          f"({'SIGNIFICATIVA' if diferencia > 100 else 'marginal'})")
Paso 2 — Feature adicional explícita: longitud normalizada
Si la duración es discriminativa para U33, el modelo debería verla explícitamente:
pythondef agregar_feature_duracion(features_400_8, mascara_400):
    """
    Agrega como feature adicional la fracción de la secuencia
    que es señal real (no padding).
    
    Esto convierte (400, 8) → (400, 9)
    """
    longitud_activa = mascara_400.sum() / 400.0  # [0, 1]
    
    # Broadcast: mismo valor en todos los timesteps
    duracion_feature = np.full((400, 1), longitud_activa)
    
    return np.concatenate([features_400_8, duracion_feature], axis=1)
Advertencia: esto requiere reentrenar. No lo hagas sin antes confirmar la hipótesis de duración en el Paso 1.
Paso 3 — Para usuarios difíciles: umbral por usuario, no global
El gráfico muestra que U33 tiene características muy distintas al promedio. Un umbral global de distancia L2 al centroide no puede manejar esto bien.
pythondef calibrar_umbral_usuario(
    user_id, 
    embeddings_genuinos, 
    centroide,
    percentil=95
):
    """
    Calcula el umbral específico de U33 basado en la
    distribución de sus propias firmas genuinas.
    
    El umbral es el percentil 95 de distancias intra-usuario.
    """
    distancias = np.linalg.norm(
        embeddings_genuinos - centroide, axis=1
    )
    umbral = np.percentile(distancias, percentil)
    
    print(f"U{user_id} — umbral calibrado: {umbral:.4f} "
          f"(sobre {len(distancias)} genuinos)")
    return umbral

Próximo paso lógico
Copilot sugiere hacer lo mismo para U29. Eso es correcto, pero antes de graficar más usuarios necesitas responder esta pregunta con datos:
¿Los usuarios problemáticos (U17, U23, U26, U29, U33...)
tienen todos asimetría de duración genuine vs forgery,
o solo algunos?

Si todos:  el problema es sistémico → feature de duración
Si algunos: el problema es heterogéneo → umbral por usuario