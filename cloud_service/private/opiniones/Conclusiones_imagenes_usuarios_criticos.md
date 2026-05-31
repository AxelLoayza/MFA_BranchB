# Conclusiones de las imagenes: usuarios criticos vs controles

## Idea central

El modelo parece robusto a nivel general, pero las imagenes multifeature muestran que algunas firmas quedan fuera del comportamiento promedio por diferencias locales de duracion, curvatura, theta, velocidad y presion.

## Lo que muestran los casos criticos

### U23

- Presenta la asimetria mas fuerte de duracion entre genuinos y forgeries.
- Las forgeries se extienden mucho mas en el tiempo.
- Theta y velocidad residual ayudan a separar, pero la discrepancia temporal domina.

### U33

- Tiene la lectura mas clara de particularidad biometrica.
- Genuinos cortos y forgeries largas.
- Curvatura, theta y presion separan parcialmente, pero el solapamiento sigue siendo alto en la zona inicial.
- La asimetria de duracion es probablemente una causa directa de confusion.

### U29

- Muestra asimetria moderada.
- Hay solapamiento real entre genuinos y forgeries en varias zonas de las trazas.
- La curvatura sola no discrimina bien.

## Lo que muestran los controles

### U32, U7, U9, U14

- No presentan la misma magnitud de desajuste temporal que U23/U33.
- El comportamiento es mas estable y menos extremo.
- Sirven como evidencia de que el problema no es global sino de una subpoblacion de usuarios.

## Conclusion tecnica

- Si se observa solo el embedding global, el sistema parece robusto.
- Si se observan las trazas y las features derivadas, aparecen casos donde la firma real y la forjada cambian en duracion y dinamica de manera marcada.
- La curvatura es util, pero no basta sola.
- Theta y presion aportan informacion importante en U33.
- La duracion es una variable clave en varios usuarios criticos y puede estar sesgando el centroide o el truncado.

## Implicacion operativa

- No conviene tocar el modelo global aun.
- Conviene tratar los usuarios criticos como casos locales.
- El proximo paso util es combinar diagnostico visual + analisis cuantitativo para decidir si aplicar umbral local, feature de duracion, o una correccion dirigida solo a la subpoblacion afectada.
