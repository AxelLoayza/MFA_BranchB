# Estrategia de validacion basada en features

## Pregunta de trabajo

Si el LSTM se mantiene sin cambios, ¿podemos validar mejor la biometria usando una capa adicional sobre features agregadas y scores derivados?

## Hipotesis

El LSTM captura la estructura general de la firma, pero la separacion fina entre genuinos y forgeries en usuarios criticos depende de patrones locales de duracion, curvatura, theta, presion y dinamica que pueden modelarse mejor con un algoritmo ligero sobre features.

## Enfoque recomendado

1. Mantener el LSTM actual como extractor general.
2. Usar los 8 features procesados y, si hace falta, agregados resumen por muestra o por usuario.
3. Validar una capa de decision ligera sobre la salida del embedding o sobre features agregadas.
4. Comparar el resultado en usuarios criticos y controles estables.

## Modelos candidatos

- Umbral por usuario.
- Logistic Regression.
- Random Forest.
- SVM lineal.
- Regla hibrida: embedding LSTM + feature de duracion.

## Qué validar primero

- Si la duracion explica parte importante de la confusion.
- Si theta, pressure y curvature mejoran la separacion en U23/U33.
- Si los controles estables permanecen estables.

## Criterio de exito

La estrategia es buena si reduce FAR en los casos criticos sin disparar FRR en los usuarios estables.

## Lectura operativa

No se trata de reemplazar el LSTM de inmediato. Se trata de comprobar si la capa biometrica fina puede vivir mejor en una decision ligera sobre features que en un ajuste global del encoder.
