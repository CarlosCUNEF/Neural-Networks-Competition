# Neural Networks Competition: clasificación de caras con un MLP

Competición de Deep Learning (CUNEF, curso 2026-27). Hay 240 fotos en escala de grises de 70 × 80 píxeles, de 40 personas con 6 fotos cada una. Cada foto entra en la red como un vector de 5600 valores. Solo se permiten redes totalmente conectadas (MLP) y técnicas vistas en clase.

Métricas de la competición, calculadas sobre las probabilidades:

- **M1** = 0,7 · accuracy + 0,3 · top-3 accuracy (más alta, mejor).
- **M2** = log-verosimilitud negativa, NLL (más baja, mejor).

## Reglas (versión del 19-dic-2026)

- Solo MLP. Están prohibidos las redes convolucionales, los transformers, las LSTM, los modelos preentrenados y los **ensembles** (combinar varios modelos).
- La entrega es en **Codabench**: un ZIP que contiene solo `modelo.onnx`. El ONNX recibe los píxeles tal como vienen (n × 5600) y devuelve n × 40 probabilidades, con el preprocesado y el softmax dentro. Entrega final el sábado 16-ene-2027 (8:00-20:00); ensayos opcionales el 28-dic y el 4-ene.

## Modelo actual

| Pieza | Valor |
|---|---|
| Preprocesado | píxeles / 255 |
| Arquitectura | 4 capas ocultas de 128 (lineal → batch norm → sigmoid) con conexiones residuales; proyección lineal en la primera capa |
| Optimización | SGD, lr 0,01, momentum 0,9, batch 32 |
| Duración | 200 épocas; el lr se multiplica por 0,1 en las épocas 100 y 160 |
| Data augmentation (en cada batch) | giro aleatorio de hasta ±7°, zoom de hasta ±10 %, desplazamiento de hasta 3 píxeles |
| Validación cruzada (4 fotos por persona para entrenar) | M2 **0,278**, accuracy **91,0 %**, M1 **0,930** |

Con estas fotos, cambiar la arquitectura, la activación, la regularización o la optimización no mejora la M2 más allá del ruido (rondas A, B, G y H). Lo único que ha mejorado con claridad es el data augmentation geométrico, con giros, zoom y desplazamiento (rondas D y E). La curva de aprendizaje de la ronda C muestra que lo que más pesa es el número de fotos por persona, así que el modelo final se entrena con las 6.

## Cómo se ejecuta

Todo está en un único script, `competicion.py`, con las semillas fijadas. Los datos (`X_train.npz`, `Y_train.npz`) no se suben al repo; se guardan en una carpeta aparte (en nuestro caso `Competicion/`, que el `.gitignore` excluye) y se le indican al script con `--datos`.

```bash
# una ronda de experimentos (los resultados se guardan en resultados/ronda_X.csv)
python competicion.py --datos CARPETA_CON_LOS_NPZ --ronda E --protocolos cv2

# tabla resumen de una ronda
python competicion.py --resumen E

# modelo final: entrenar con las 240 fotos y guardar los pesos en modelos/
python competicion.py --datos CARPETA --final NOMBRE_CONFIG --semillas 0,1,2,3,4

# predicciones del test (media de los modelos indicados)
python competicion.py --predecir modelos/*.pt --X_test X_test.npz --grupo N
```

```bash
# exportar un modelo guardado a ONNX, comprobarlo con onnxruntime y crear el ZIP para Codabench
python competicion.py --datos CARPETA --onnx modelos/NOMBRE__s0.pt
```

`--onnx` crea `modelo.onnx`, una envoltura (`ModeloEntrega`) que hace el /255, el softmax y garantiza que ninguna probabilidad es 0. También crea `entrega.zip`, con `modelo.onnx` como único archivo. Antes de crearlos, ejecuta el ONNX con onnxruntime sobre `X_train` y comprueba el formato (n × 40, filas que suman 1) y que coincide con PyTorch: la diferencia máxima medida es de 2e-7.

`--predecir` (formato de la versión anterior de las reglas) genera `predictions_group_N.npz` con la clave `Y`: una matriz n_test × 40 en la que cada fila suma 1 y ninguna probabilidad es 0. El script comprueba el formato antes de guardar el archivo.

## Protocolo de evaluación

- **Test interno:** 1 foto por persona (40 fotos) se aparta y no se usa en ningún experimento. Sirve solo para medir una vez el modelo elegido.
- **Desarrollo:** las otras 200 fotos (5 por persona) se dividen en 5 partes de 40, con 1 foto por persona en cada parte.
  - `holdout`: la parte 0 valida y el resto entrena (160 fotos), con 3 semillas.
  - `cv`: validación cruzada de 5 partes, con 1 semilla.
  - `cv2`: validación cruzada de 5 partes × 2 semillas. Es el protocolo de las rondas D a H.
- Todas las configuraciones se entrenan en los mismos repartos y con las mismas semillas. Así cada técnica se compara pareja a pareja con la referencia (`base`).
- En las tablas, **ΔM2** es el cambio medio de M2 respecto a `base` (negativo = mejora) y **Gana en** cuenta en cuántos pares reparto-semilla mejora.
- Las cifras son de la última época.
- Se entrena con 4 fotos por persona en vez de 5, así que las cifras absolutas son peores que las del diario del grupo. Solo deben compararse entre configuraciones de estas rondas.

**¿Hold-out o validación cruzada?** En la ronda A se compararon los dos protocolos. Ordenan las técnicas casi igual: correlación de Spearman de ΔM2 = 0,93, con el mismo signo en 23 de 25 casos. Pero discrepan cuando la diferencia es pequeña. Por ejemplo, `sin_residual_lr0.1` mejora en hold-out (−0,010) y empeora en validación cruzada (+0,046). Por eso a partir de la ronda D se usa validación cruzada con 2 semillas.

## Resumen del trabajo

Se partió del modelo del diario del grupo, se reimplementó desde cero en `competicion.py` y se probaron técnicas en 11 rondas (unos 1.400 entrenamientos). Lo único que se incorpora es más data augmentation geométrico: giros y zoom aleatorios.

En validación cruzada (5 partes × 2 semillas, 4 fotos por persona para entrenar), frente al modelo del diario:

| | M2 | Accuracy | M1 |
|---|---|---|---|
| Modelo del diario | 0,363 | 89,2 % | 0,913 |
| **Modelo actual** | **0,278** | **91,0 %** | **0,930** |

El modelo actual mejora la M2 en las 10 combinaciones de parte y semilla (ronda E).

### Qué se ha hecho

- **Reproducción del diario (ronda R).** Con sus mismas 6 divisiones y la semilla 42, este código da M2 0,239, accuracy 93,3 % y M1 0,947. El diario daba 0,234, 93,8 % y 0,950.
- **Test interno.** Se aparta 1 foto por persona (40 fotos) que no usa ningún experimento. Se reserva para medir una sola vez el modelo final.
- **Protocolo (ronda A).** Hold-out (1 reparto × 3 semillas) y validación cruzada (5 partes) ordenan las técnicas casi igual: Spearman de ΔM2 = 0,93 y el mismo signo en 23 de 25 casos. Pero discrepan en las diferencias pequeñas: `sin_residual_lr0.1` da −0,010 en hold-out y +0,046 en validación cruzada. Desde la ronda D se usan 5 partes × 2 semillas.
- **Curva de aprendizaje (ronda C).**

  | Fotos por persona para entrenar | Accuracy | M2 |
  |---|---|---|
  | 2 | 75,5 % | 0,879 |
  | 3 | 84,0 % | 0,576 |
  | 4 | 88,0 % | 0,369 |

  El modelo final se entrena con las 6 fotos de cada persona.
- **Análisis de errores.** 16 de las 200 fotos de desarrollo se fallan en al menos 4 de cada 5 entrenamientos y aportan el 72 % de la M2. La probabilidad mediana de la clase correcta es 0,991 en las fotos acertadas y 0,134 en las falladas. Son fotos con la cabeza girada fuera del plano de la imagen, con una iluminación muy distinta o de personas muy parecidas: 27 y 36 se confunden en los dos sentidos.
- **Modelos guardados.** Los candidatos 128 × 4 y 256 × 4, con giros ±7° y zoom ±10 %, se entrenan con las 240 fotos, 5 semillas de cada uno (`--final`). La predicción (`--predecir`) se probó con un test de mentira de 160 fotos: matriz 160 × 40, filas que suman 1, mínimo 1e-6 y el 100 % de acierto en fotos de entrenamiento.

### Qué se introduce

| Pieza | Valor | Evidencia |
|---|---|---|
| **Giros aleatorios** | hasta ±7° en cada batch | Ronda E: con zoom ±10 %, M2 0,363 → 0,278 (gana 10/10). Solos, ±5°: −0,047 (10/10, ronda D) |
| **Zoom aleatorio** | hasta ±10 % en cada batch | Ronda D: solo, −0,051 (10/10) |
| Desplazamiento | hasta 3 px (ya estaba) | Con giros y zoom, 2 px da 0,322 y 4 px +0,023 |
| Resto | igual que en el diario | Rondas G y H: ninguna alternativa mejora |

### Qué se descarta

ΔM2 es el cambio de M2 respecto a la referencia de cada ronda (positivo = peor), y entre paréntesis está en cuántos pares reparto-semilla mejora. Referencias:
- rondas A-C: modelo del diario con 1 semilla, M2 0,369;
- rondas D-E: modelo del diario con 2 semillas, M2 0,363;
- rondas F-K: modelo actual, M2 0,278.

| Técnica | Resultado (ΔM2) | Ronda |
|---|---|---|
| Label smoothing | 0,05: +0,174 (0/5); 0,1: +0,320; 0,2: +0,543; 0,02: +0,064 (0/10) | A, D |
| Label smoothing con augmentation | giros + zoom + ruido + cutout: 0,323 → 0,369 (0,02) y 0,468 (0,05); giros ±5° + zoom ±5 %: 0,301 → 0,459 (0,05) | D |
| Mixup | 0,2: +0,120 (0/5); 0,4: +0,158; con augmentation: 0,323 → 0,421 | A, D |
| CutMix | +0,297 (0/5), accuracy 82,5 % frente a 88,0 %; mixup + CutMix: +0,251 | A |
| Cutout | 16 px: +0,097; 24 px: +0,322; 8 px al 30 %: 0,000; 8 px al 50 %: +0,001; 12 px al 30 %: +0,018 | A, D |
| Ruido gaussiano | σ 0,02: +0,001 (4/10); σ 0,05: +0,002 | D |
| Copias fijas giradas (±2°, ±5°, ±10°) | +0,050 (2/10); con el doble de entrenamiento: +0,044; con cutout (14 copias): +0,108; con giros y zoom aleatorios: +0,022 | F |
| Giros más grandes | ±15°: +0,018; ±20°: +0,061 (1/10) | F |
| Zoom ±15 % | 0,295 frente a 0,286 con ±10 % (giros ±5°) | E |
| Brillo | ±5 %: +0,020 (1/10); ±10 %: +0,027 | J |
| Contraste | ±10 %: +0,016 (1/10); ±20 %: +0,023 | J |
| Estirar ancho/alto | ±5 %: +0,003 (5/10); ±10 %: +0,010 | J |
| Espejo horizontal | 0,1: +0,008 (accuracy 91,8 %); 0,2: +0,019; 0,5: +0,059; 256 × 4 con 0,2: +0,015 (accuracy 92,7 %, M1 0,944) | K |
| Dropout | 0,1: −0,005 (3/5); 0,3: +0,016; 256 × 4 con 0,1 / 0,2: +0,006 / +0,011; 512 × 4 con 0,2: +0,029 | A, G |
| Dropout en la entrada | 0,1: +0,007; 0,2: +0,016 | J |
| Weight decay | 1e-4: 0,000; 5e-4: −0,001; 1e-3: −0,002; 5e-3: +0,001 | A, B |
| Local Response Normalization | alpha por defecto (1e-4): 0,000, cambia las activaciones un 0,002 %; alpha 1: +0,012; alpha 5: +0,061 | A, B |
| lr 0,1 → 0,01 → 0,001 | NaN en todas las divisiones, con y sin calentamiento; sin residuales: +0,046; sin la proyección residual: +0,315 | A, B |
| Calentamiento + cosine | −0,007 (4/5) en A; −0,002 (6/10) en H | A, H |
| Otras épocas de bajada del lr (120 y 170) | +0,001 | H |
| Batch 16 / 64 | +0,778 (inestable) / +0,018 | H |
| lr 0,005 / 0,02 | +0,021 / la M2 explota en algunas divisiones | H |
| Momentum 0,95 | +0,312 | H |
| 300 épocas | +0,010; la curva media de M2 está plana desde la época ~130 | G, I |
| Preentrenamiento supervisado por capas | +0,037 (1/5) | A |
| PCA | 50 componentes: +0,075; 100: +0,193; 150: +0,220; 100 sin blanqueo: +0,140 | C |
| Estandarización por píxel | +0,249 (0/5) | C |
| Quitar residuales / la proyección | +0,474 / +0,081 | B |
| Anchura y profundidad | 64 × 4: +0,017; 256 × 4: +0,006; 512 × 4: +0,021; 128 × 3: +0,015; 128 × 6: +0,005; 256 × 3: +0,008; 512 × 2: +0,006; 1024-512-256: +0,019 | G |
| Primera capa más ancha | 256-128-128-128: −0,007 (4/10); 512-128-128-128: +0,013; 1024-128-128-128: +0,004; 512-256-256-256: +0,003 | K |
| Activación | ReLU: +0,013; tanh: +0,046 | G |
| Activación distinta por capa | sigmoid-sigmoid-relu-relu: +0,001; relu-relu-sigmoid-sigmoid: +0,016; relu-sigmoid×3: +0,021; tanh-tanh-sigmoid-sigmoid: +0,033 | L |
| Más profundidad | 128 × 8: +0,025; 256 × 8: +0,031; 128 × 12: inestable (M2 1,415) | N |
| Entrenamiento más largo | 400 épocas: +0,009; 600: +0,014; 256 × 4 con 600: +0,018 (accuracy 92,3 %); 600 con giros ±10° y zoom ±15 %: +0,069 | N |
| Ensemble (media de varias redes) y media de la imagen con su volteada | Prohibidos por las reglas. Medido antes de saberlo: media de 5 semillas 0,289 → 0,274; media de dos redes distintas (128 × 4 + 256 × 4 con espejo) 0,278 → 0,225 | I |

### Pendiente

- **Conexiones residuales.** Hay que confirmar con el profesor que se permiten dentro de un MLP (apartado 2.4 de *FullyConnectedDNNs*): se ha oído que "ResNet" está prohibido. **Plan B sin residuales (ronda M):** 512 × 1 con lr 0,1 (M2 0,309) o 256 × 2 con lr 0,1 (0,313), unos 0,03 peor.
- **Desplazamiento y zoom.** Hay que confirmar con el profesor que se permiten como data augmentation; en las prácticas solo aparecen giros y cuadrado negro.
- **Espejo con probabilidad 0,05 (candidato).** Con 5 semillas por parte (ronda O): M2 0,289 → 0,272 y accuracy 90,8 % → 91,4 %. Gana en 13 de 25 entrenamientos y su M2 varía la mitad entre entrenamientos (desviación 0,035 frente a 0,068). Mejora mucho la parte más difícil (0,402 → 0,276) y empeora algo las fáciles. También habría que confirmarlo con el profesor.
- **128 × 4 frente a 256 × 4.** Empatan en M2; 256 × 4 tiene algo más de accuracy.
- **Test interno.** Medir una sola vez el modelo elegido en las 40 fotos reservadas.

## Validación con 5 fotos por persona

Experimentos hechos aparte con otro protocolo, más cercano al modelo final, que entrena con las 6 fotos de cada persona. Los datos están en [`validacion_5_fotos/`](validacion_5_fotos/): `resumen.csv` (qué se probó y qué se decidió en cada experimento), `modelos.csv` (los 3.018 modelos entrenados, uno por fila) y `errores_por_foto.csv`. Las cifras no se pueden comparar con las del resto del README, que entrena con 4 fotos por persona.

**Protocolo.** Validación cruzada de 6 partes de 40 fotos, con 1 foto por persona en cada parte; se entrena con las otras 200 (5 por persona). Los primeros experimentos usan un reparto y la semilla 42; los últimos, 3 repartos × 2 semillas (36 modelos por configuración). En estos, un cambio se acepta si mejora la M2 de la referencia en al menos 5 de las 6 combinaciones de reparto y semilla y en 2 de cada 3 divisiones, y después se confirma con repartos que no se usaron para elegir. Las cifras son de la última época.

**Qué se introdujo**, en el orden en que se decidió:

| Cambio | Evidencia (M2) |
|---|---|
| 128 × 4 con batch norm y residuales; 200 épocas con lr × 0,1 en 100 y 160 | 0,317 → 0,302, igual o mejor en las 6 divisiones |
| Desplazamiento aleatorio de hasta 3 px | 0,302 → 0,281, mejor en 5 de 6 divisiones |
| Sigmoid en vez de ReLU (con desplazamiento) | en 3 repartos, 0,298 → 0,240 |
| 256 × 4 | 0,240 → 0,229 (13 de 18); confirmado con repartos nuevos: empata en M2 (0,225 frente a 0,222) y mejora accuracy (94,4 % frente a 93,5 %) y M1 (0,953 frente a 0,948) |
| Desplazamiento de hasta 2 px en vertical y 3 en horizontal | 0,229 → 0,217 (13 de 18); confirmado: 0,226 → 0,216, mejor en 4 de 4 |
| Giros de hasta ±5° + zoom de hasta ±5 % | 0,224 → 0,209 (4 de 6, 25 de 36); confirmado: 0,230 → 0,200, mejor en 4 de 4 y en 19 de 24 divisiones |

Modelo resultante, medido con repartos no usados para elegir: **M2 0,200, accuracy 94,1 %, M1 0,952**.

**Qué se descartó** (detalle en `resumen.csv`). Coincide con lo de arriba en label smoothing, mixup, CutMix, cutout, dropout, weight decay, batch, PCA y estandarización por píxel. Además:
- normalización por imagen: 0,45 frente a 0,30 con cualquier lr;
- Adam y RMSprop: el mejor, Adam con lr 0,001, 0,343 frente a 0,302;
- preentrenamiento con un denoising autoencoder sobre 13.233 caras de LFW y fine tuning: peor en las 6 combinaciones (0,243-0,257 frente a 0,224);
- desplazamiento de 3 px frente a (2, 3), los dos con giros y zoom: peor en las 4 combinaciones (0,227 frente a 0,200);
- giros ±7° + zoom ±10 %: 0,218 frente a 0,224, solo mejor en 2 de 6;
- zoom solo hacia dentro (0,272 frente a 0,209), foto lavada, franja gris sobre los ojos y desplazamiento sin dar la vuelta (relleno con el borde o con reflejo): empatan o empeoran.

**Fotos difíciles.** Con el modelo anterior (2 repartos × 2 semillas, así que cada foto se valida 4 veces), 8 de las 240 fotos fallan las 4 veces y suman el 56 % de la M2: sin ellas bajaría de 0,221 a 0,101. Las causas, vistas a ojo:
- gafas distintas a las otras fotos de la persona (fotos 62, 39 y 217);
- luz y encuadre: foto lavada (133) y más cerca de lo normal (96), las dos que más pesan;
- personas parecidas: 36 y 27 se confunden en los dos sentidos, como en el análisis de errores de arriba.

La figura [`errores_8_fotos.png`](validacion_5_fotos/errores_8_fotos.png) muestra cada foto junto a las otras de su persona y a las de la persona con la que se confunde. Las técnicas de aumento pensadas para estas causas no mejoran el modelo.

**Propuesta para el modelo del grupo (a decidir).** Con 5 fotos por persona, el aumento geométrico ayuda menos que con 4 (M2 −0,085 con 4 fotos; entre −0,008 y −0,030 con 5), y lo que mejor funciona es más suave que lo del modelo actual: desplazamiento (2, 3) en vez de 3 px y giros ±5° + zoom ±5 % en vez de ±7° + ±10 %. También 256 × 4 en vez de 128 × 4, por accuracy y M1.

## Rondas

### Ronda R: reproducción del diario

Se usan las mismas 6 divisiones del diario (StratifiedKFold, random_state 0, 200 fotos para entrenar) y la semilla 42, sin giros ni zoom. Resultado: Sigmoid M2 0,239, accuracy 93,3 %, M1 0,947; el diario daba 0,234, 93,8 % y 0,950. Con ReLU, M2 0,306, accuracy 92,5 %, M1 0,943.

### Ronda A: cada técnica sola sobre el modelo base (sin giros ni zoom)

Validación cruzada (5 partes):

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `lr0.01_cal5_cosine` | 88.5 % | 0.909 | 0.362 | -0.007 | 4/5 |
| `dropout_0.1` | 89.0 % | 0.913 | 0.364 | -0.005 | 3/5 |
| `wd_5e-4` | 88.0 % | 0.906 | 0.368 | -0.001 | 3/5 |
| `wd_1e-4` | 88.0 % | 0.906 | 0.369 | -0.000 | 3/5 |
| `base` | 88.0 % | 0.906 | 0.369 | 0.000 | 0/5 |
| `lrn_5` | 88.0 % | 0.906 | 0.369 | 0.000 | 3/5 |
| `dropout_0.3` | 88.0 % | 0.904 | 0.385 | 0.016 | 1/5 |
| `preentreno_20` | 89.0 % | 0.908 | 0.406 | 0.037 | 1/5 |
| `cutout_16` | 87.0 % | 0.896 | 0.466 | 0.097 | 1/5 |
| `mixup_0.2` | 86.0 % | 0.890 | 0.489 | 0.120 | 0/5 |
| `mixup_0.4` | 87.5 % | 0.899 | 0.527 | 0.158 | 0/5 |
| `ls_0.05` | 87.5 % | 0.899 | 0.543 | 0.174 | 0/5 |
| `mixup0.2+cutmix1.0` | 85.5 % | 0.881 | 0.620 | 0.251 | 0/5 |
| `cutmix_1.0` | 82.5 % | 0.855 | 0.666 | 0.297 | 0/5 |
| `ls_0.1` | 86.0 % | 0.886 | 0.689 | 0.320 | 0/5 |
| `cutout_24` | 82.0 % | 0.853 | 0.691 | 0.322 | 0/5 |
| `ls_0.2` | 88.0 % | 0.898 | 0.912 | 0.543 | 0/5 |
| `lr0.1_multistep` | 2.5 % | 0.040 | NaN | NaN | 0/5 |
| `lr0.1_cal5_multistep` | 2.5 % | 0.040 | NaN | NaN | 0/5 |
| `lr0.1_cal5_cosine` | 2.5 % | 0.040 | NaN | NaN | 0/5 |

Hold-out (1 reparto × 3 semillas):

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `wd_5e-4` | 86.7 % | 0.892 | 0.330 | -0.001 | 3/3 |
| `lr0.01_cal5_cosine` | 86.7 % | 0.894 | 0.330 | -0.001 | 2/3 |
| `wd_1e-4` | 86.7 % | 0.892 | 0.330 | -0.000 | 3/3 |
| `base` | 86.7 % | 0.892 | 0.331 | 0.000 | 0/3 |
| `lrn_5` | 86.7 % | 0.892 | 0.331 | 0.000 | 0/3 |
| `dropout_0.1` | 87.5 % | 0.897 | 0.336 | 0.005 | 1/3 |
| `dropout_0.3` | 86.7 % | 0.894 | 0.355 | 0.024 | 1/3 |
| `preentreno_20` | 85.8 % | 0.888 | 0.390 | 0.060 | 1/3 |
| `cutout_16` | 85.8 % | 0.888 | 0.398 | 0.067 | 0/3 |
| `mixup_0.2` | 85.8 % | 0.891 | 0.426 | 0.095 | 0/3 |
| `mixup_0.4` | 86.7 % | 0.897 | 0.483 | 0.153 | 0/3 |
| `ls_0.05` | 90.0 % | 0.923 | 0.491 | 0.161 | 0/3 |
| `mixup0.2+cutmix1.0` | 86.7 % | 0.897 | 0.500 | 0.170 | 0/3 |
| `cutmix_1.0` | 86.7 % | 0.892 | 0.592 | 0.261 | 0/3 |
| `cutout_24` | 78.3 % | 0.833 | 0.651 | 0.320 | 0/3 |
| `ls_0.1` | 86.7 % | 0.897 | 0.658 | 0.327 | 0/3 |
| `ls_0.2` | 88.3 % | 0.908 | 0.903 | 0.572 | 0/3 |
| `lr0.1_cal5_multistep` | 2.5 % | 0.040 | NaN | NaN | 0/3 |
| `lr0.1_cal5_cosine` | 2.5 % | 0.040 | NaN | NaN | 0/3 |
| `lr0.1_multistep` | 2.5 % | 0.040 | NaN | NaN | 0/3 |

![Cambio en M2 por técnica en las rondas A y B](resultados/rondas_A_B_cambio_M2.png)

**Por qué empeora el label smoothing.** El modelo base acierta 34 de 40 fotos con una probabilidad media de 0,96 en la clase correcta. Con label smoothing 0,1 esa probabilidad baja a 0,71, mientras que en las 6 fotos que falla no cambia. Así la M2 sube de 0,32 a 0,63. Casi toda la M2 del modelo base (0,28 de 0,32) viene de esos 6 fallos.

### Ronda B: lr 0,1, LRN que sí actúa, weight decay más fuerte

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `wd_1e-3` | 88.0 % | 0.906 | 0.367 | -0.002 | 3/5 |
| `base` | 88.0 % | 0.906 | 0.369 | 0.000 | 0/5 |
| `wd_5e-3` | 88.5 % | 0.909 | 0.370 | 0.001 | 2/5 |
| `lrn_5_alpha1` | 88.0 % | 0.906 | 0.381 | 0.012 | 0/5 |
| `sin_residual_lr0.1_multistep` | 89.0 % | 0.911 | 0.415 | 0.046 | 2/5 |
| `lrn_5_alpha5` | 88.0 % | 0.900 | 0.430 | 0.061 | 0/5 |
| `sin_proy` | 87.5 % | 0.901 | 0.450 | 0.081 | 1/5 |
| `sin_proy_lr0.1_multistep` | 87.5 % | 0.897 | 0.684 | 0.315 | 1/5 |
| `sin_residual` | 88.0 % | 0.898 | 0.843 | 0.474 | 0/5 |
| `sin_proy_lr0.1_cal5_cosine` | 88.5 % | 0.909 | 0.880 | 0.511 | 0/5 |

Con lr 0,1, el gradiente de la proyección residual de la primera capa (5600 → 128, sin batch norm) se dispara y los pesos crecen hasta NaN en ~20 iteraciones. Sin conexiones residuales, lr 0,1 entrena, pero quitar los residuales cuesta más de lo que se gana.

### Ronda C: preprocesado y curva de aprendizaje

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `base` | 88.0 % | 0.906 | 0.369 | 0.000 | 0/5 |
| `pca_50` | 87.5 % | 0.902 | 0.444 | 0.075 | 1/5 |
| `pca_100_sin_blanqueo` | 86.5 % | 0.895 | 0.509 | 0.140 | 0/5 |
| `pca_100` | 83.0 % | 0.863 | 0.562 | 0.193 | 0/5 |
| `fotos_3` | 84.0 % | 0.869 | 0.576 | 0.207 | 0/5 |
| `pca_150` | 82.0 % | 0.853 | 0.588 | 0.220 | 0/5 |
| `estandarizar` | 89.0 % | 0.909 | 0.618 | 0.249 | 0/5 |
| `fotos_2` | 75.5 % | 0.797 | 0.879 | 0.510 | 0/5 |

`fotos_2` y `fotos_3` entrenan con 2 y 3 fotos por persona (`base` usa 4). Cada foto más por persona sube varios puntos de accuracy, así que el modelo final, entrenado con las 6, debería rendir mejor que estas cifras.

Media de 5 redes con distinta semilla (modelo base): M2 0,366 → 0,348 y accuracy 89,2 % → 89,5 %.

### Ronda D: más data augmentation (5 partes × 2 semillas)

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `todo` | 90.7 % | 0.928 | 0.293 | -0.070 | 10/10 |
| `giro5+zoom5` | 90.7 % | 0.925 | 0.301 | -0.062 | 10/10 |
| `giro5+zoom5+cut8` | 90.7 % | 0.926 | 0.306 | -0.057 | 10/10 |
| `giro5+zoom5+ruido2` | 90.2 % | 0.923 | 0.309 | -0.054 | 9/10 |
| `zoom_0.10` | 90.0 % | 0.922 | 0.312 | -0.051 | 10/10 |
| `giro_5` | 91.0 % | 0.927 | 0.316 | -0.047 | 10/10 |
| `todo_suave_300ep` | 90.5 % | 0.924 | 0.319 | -0.044 | 9/10 |
| `todo_suave` | 90.5 % | 0.925 | 0.323 | -0.040 | 9/10 |
| `giro_3` | 90.7 % | 0.925 | 0.335 | -0.028 | 9/10 |
| `zoom_0.05` | 89.7 % | 0.917 | 0.338 | -0.025 | 10/10 |
| `cutout_8_p0.3` | 88.8 % | 0.911 | 0.363 | -0.000 | 6/10 |
| `base` | 89.2 % | 0.913 | 0.363 | 0.000 | 0/10 |
| `ruido_0.02` | 89.5 % | 0.914 | 0.364 | 0.001 | 4/10 |
| `cutout_8_p0.5` | 88.8 % | 0.911 | 0.364 | 0.001 | 6/10 |
| `ruido_0.05` | 89.5 % | 0.914 | 0.365 | 0.002 | 4/10 |
| `todo_suave+ls0.02` | 90.5 % | 0.924 | 0.369 | 0.006 | 4/10 |
| `cutout_12_p0.3` | 89.0 % | 0.913 | 0.381 | 0.018 | 6/10 |
| `todo_suave+mixup0.2` | 88.8 % | 0.912 | 0.421 | 0.058 | 1/10 |
| `ls_0.02` | 89.0 % | 0.912 | 0.427 | 0.064 | 0/10 |
| `giro5+zoom5+ls0.05` | 90.3 % | 0.922 | 0.459 | 0.096 | 0/10 |
| `todo_suave+ls0.05` | 89.5 % | 0.917 | 0.468 | 0.105 | 0/10 |

### Ronda E: afinar el giro y el zoom

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `giro7+zoom10` | 91.0 % | 0.930 | 0.278 | -0.085 | 10/10 |
| `giro10+zoom10` | 90.7 % | 0.928 | 0.280 | -0.083 | 9/10 |
| `giro5+zoom10` | 91.0 % | 0.931 | 0.286 | -0.077 | 10/10 |
| `giro5+zoom10_256x4` | 92.3 % | 0.938 | 0.287 | -0.076 | 9/10 |
| `todo` | 90.7 % | 0.928 | 0.293 | -0.070 | 10/10 |
| `giro7+zoom15` | 90.5 % | 0.927 | 0.294 | -0.069 | 8/10 |
| `giro5+zoom15` | 90.5 % | 0.927 | 0.295 | -0.068 | 10/10 |
| `giro5+zoom10+desp2` | 90.7 % | 0.926 | 0.322 | -0.042 | 8/10 |
| `base` | 89.2 % | 0.913 | 0.363 | 0.000 | 0/10 |

### Ronda F: copias fijas (offline), giros grandes, 256 × 4

Desde aquí, `base` = giros ±7° + zoom ±10 %. Con las copias fijas, las épocas se reducen para que el número de pasos de entrenamiento sea el mismo que en `base`.

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `base` | 91.0 % | 0.930 | 0.278 | 0.000 | 0/10 |
| `giro7+zoom10_256x4` | 91.8 % | 0.934 | 0.284 | 0.006 | 5/10 |
| `giro15+zoom10` | 90.5 % | 0.923 | 0.296 | 0.018 | 5/10 |
| `copias7+giro7+zoom10` | 90.2 % | 0.923 | 0.300 | 0.022 | 4/10 |
| `copias7_doble` | 91.2 % | 0.930 | 0.322 | 0.044 | 3/10 |
| `copias7` | 90.5 % | 0.925 | 0.328 | 0.050 | 2/10 |
| `giro20+zoom10` | 90.3 % | 0.922 | 0.338 | 0.061 | 1/10 |
| `copias14_cutout` | 90.2 % | 0.924 | 0.386 | 0.108 | 1/10 |

### Ronda G: arquitectura y activación con la augmentation nueva

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `base` | 91.0 % | 0.930 | 0.278 | 0.000 | 0/10 |
| `128x6` | 90.8 % | 0.929 | 0.283 | 0.005 | 5/10 |
| `512x2` | 91.3 % | 0.930 | 0.284 | 0.006 | 5/10 |
| `256x4` | 91.8 % | 0.934 | 0.284 | 0.006 | 5/10 |
| `256x4_dropout0.1` | 91.3 % | 0.931 | 0.284 | 0.006 | 4/10 |
| `256x3` | 91.5 % | 0.934 | 0.286 | 0.008 | 4/10 |
| `300ep` | 91.0 % | 0.930 | 0.288 | 0.010 | 4/10 |
| `256x4_dropout0.2` | 90.5 % | 0.925 | 0.288 | 0.011 | 5/10 |
| `relu` | 90.3 % | 0.926 | 0.291 | 0.013 | 4/10 |
| `256x4_300ep` | 92.5 % | 0.940 | 0.292 | 0.014 | 4/10 |
| `128x3` | 91.7 % | 0.933 | 0.292 | 0.015 | 3/10 |
| `64x4` | 91.0 % | 0.928 | 0.295 | 0.017 | 4/10 |
| `1024-512-256` | 91.2 % | 0.931 | 0.296 | 0.019 | 3/10 |
| `512x4_wd1e-3` | 90.5 % | 0.925 | 0.298 | 0.020 | 3/10 |
| `512x4` | 90.2 % | 0.923 | 0.299 | 0.021 | 3/10 |
| `512x4_dropout0.2` | 90.8 % | 0.928 | 0.307 | 0.029 | 2/10 |
| `tanh` | 90.5 % | 0.925 | 0.324 | 0.046 | 1/10 |

### Ronda H: optimización con la augmentation nueva

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `cal5_cosine` | 91.0 % | 0.930 | 0.276 | -0.002 | 6/10 |
| `base` | 91.0 % | 0.930 | 0.278 | 0.000 | 0/10 |
| `hitos120_170` | 90.8 % | 0.929 | 0.279 | 0.001 | 5/10 |
| `giro10+zoom10` | 90.7 % | 0.928 | 0.280 | 0.002 | 4/10 |
| `256x4_cal5_cosine` | 92.0 % | 0.936 | 0.284 | 0.006 | 5/10 |
| `256x4_giro10` | 91.5 % | 0.932 | 0.288 | 0.010 | 4/10 |
| `batch64` | 90.5 % | 0.925 | 0.296 | 0.018 | 3/10 |
| `lr0.005` | 90.8 % | 0.926 | 0.299 | 0.021 | 2/10 |
| `desp4` | 90.7 % | 0.929 | 0.301 | 0.023 | 2/10 |
| `momentum0.95` | 89.0 % | 0.915 | 0.590 | 0.312 | 0/10 |
| `batch16` | 89.0 % | 0.913 | 1.056 | 0.778 | 0/10 |
| `lr0.02` | 87.0 % | 0.893 | 561.564 | 561.286 | 0/10 |

El lr, el batch, el momentum y el scheduler que ya se usaban siguen siendo los mejores. Con lr 0,02, batch 16 o momentum 0,95 el entrenamiento se vuelve inestable en algunas divisiones: la M2 de lr 0,02 explota en algunas divisiones aunque la accuracy aguanta.

### Ronda I: media de varias redes (5 partes × 5 semillas)

| Red | Modelo | Accuracy | M1 | M2 |
|---|---|---|---|---|
| 256 × 4 | 1 red (media de 5 semillas) | 90.8 % | 0.928 | 0.291 |
| 256 × 4 | media de 3 redes | 91.5 % | 0.933 | 0.279 |
| 256 × 4 | media de 5 redes | 91.0 % | 0.928 | 0.275 |
| 128 × 4 | 1 red (media de 5 semillas) | 90.8 % | 0.928 | 0.289 |
| 128 × 4 | media de 3 redes | 90.5 % | 0.926 | 0.275 |
| 128 × 4 | media de 5 redes | 90.5 % | 0.926 | 0.274 |

Promediar las probabilidades de 5 redes con distinta semilla baja la M2 de 0,289 a 0,274 de media y mejora en las 5 partes, aunque la accuracy apenas cambia. Mezclar 5 redes de 128 × 4 y 5 de 256 × 4 da 0,272. **No se puede usar:** las reglas del 19-dic prohíben los ensembles.

La M2 media de las 25 redes se estabiliza a partir de la época ~130 (0,290 en la 130 y 0,289 en la 200), así que parar antes no aportaría nada.

### Ronda J: estirar, brillo, contraste y dropout en la entrada

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `base` | 91.0 % | 0.930 | 0.278 | 0.000 | 0/10 |
| `estirar0.05` | 91.2 % | 0.933 | 0.281 | 0.003 | 5/10 |
| `estirar0.05+contraste0.10` | 90.3 % | 0.924 | 0.285 | 0.007 | 4/10 |
| `dropout_entrada0.1` | 90.7 % | 0.929 | 0.285 | 0.007 | 4/10 |
| `estirar0.10` | 91.0 % | 0.930 | 0.288 | 0.010 | 5/10 |
| `contraste0.10` | 90.7 % | 0.929 | 0.294 | 0.016 | 1/10 |
| `dropout_entrada0.2` | 90.7 % | 0.929 | 0.294 | 0.016 | 3/10 |
| `brillo0.05` | 91.0 % | 0.929 | 0.298 | 0.020 | 1/10 |
| `contraste0.20` | 90.7 % | 0.930 | 0.300 | 0.023 | 1/10 |
| `256x4_dropout_entrada0.2` | 90.5 % | 0.926 | 0.301 | 0.024 | 3/10 |
| `brillo0.10` | 90.2 % | 0.923 | 0.305 | 0.027 | 1/10 |

### Ronda K: espejo horizontal y primera capa más ancha

| Configuración | Accuracy | M1 | M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|
| `256-128-128-128` | 91.0 % | 0.931 | 0.271 | -0.007 | 4/10 |
| `base` | 91.0 % | 0.930 | 0.278 | 0.000 | 0/10 |
| `512-256-256-256` | 91.5 % | 0.934 | 0.281 | 0.003 | 5/10 |
| `1024-128-128-128` | 90.7 % | 0.927 | 0.281 | 0.004 | 5/10 |
| `espejo0.1` | 91.8 % | 0.937 | 0.286 | 0.008 | 4/10 |
| `512-128-128-128` | 90.5 % | 0.925 | 0.291 | 0.013 | 3/10 |
| `256x4_espejo0.2` | 92.7 % | 0.944 | 0.293 | 0.015 | 4/10 |
| `espejo0.2` | 90.7 % | 0.929 | 0.296 | 0.019 | 4/10 |
| `espejo0.5` | 91.2 % | 0.933 | 0.337 | 0.059 | 5/10 |

El espejo sube algo la accuracy (256 × 4 con espejo 0,2: 92,7 %, M1 0,944), pero empeora la M2.

### Ronda L: activación por capa y espejo suave

| Configuración | Accuracy | M1 | M2 | Desv. M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|---|
| `espejo0.05` | 91.0 % | 0.931 | 0.258 | 0.026 | -0.019 | 5/10 |
| `256x4_espejo0.05` | 91.8 % | 0.937 | 0.265 | 0.034 | -0.013 | 5/10 |
| `base` | 91.0 % | 0.930 | 0.278 | 0.079 | 0.000 | 0/10 |
| `sigmoid,sigmoid,relu,relu` | 91.0 % | 0.930 | 0.279 | 0.093 | 0.001 | 5/10 |
| `256x4_espejo0.1` | 91.5 % | 0.935 | 0.285 | 0.043 | 0.007 | 4/10 |
| `sigmoid,sigmoid,sigmoid,relu` | 91.0 % | 0.930 | 0.293 | 0.079 | 0.016 | 3/10 |
| `relu,relu,sigmoid,sigmoid` | 90.7 % | 0.929 | 0.294 | 0.088 | 0.016 | 4/10 |
| `relu,sigmoid,sigmoid,sigmoid` | 90.5 % | 0.926 | 0.299 | 0.096 | 0.021 | 3/10 |
| `tanh,tanh,sigmoid,sigmoid` | 90.8 % | 0.926 | 0.311 | 0.087 | 0.033 | 3/10 |
| `256x4_espejo0.2_300ep` | 90.7 % | 0.928 | 0.323 | 0.096 | 0.045 | 4/10 |

### Ronda M: plan B sin conexiones residuales

| Configuración | Accuracy | M1 | M2 | Desv. M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|---|
| `base` | 91.0 % | 0.930 | 0.278 | 0.079 | 0.000 | 0/10 |
| `nr_512x1_lr0.1` | 90.2 % | 0.922 | 0.309 | 0.076 | 0.031 | 3/10 |
| `nr_256x2_lr0.1` | 91.0 % | 0.926 | 0.313 | 0.073 | 0.035 | 2/10 |
| `nr_128x4_relu_lr0.01` | 91.2 % | 0.931 | 0.319 | 0.105 | 0.041 | 3/10 |
| `nr_512x2_lr0.1` | 89.8 % | 0.919 | 0.325 | 0.087 | 0.047 | 2/10 |
| `nr_256x3_lr0.1` | 89.7 % | 0.918 | 0.326 | 0.088 | 0.048 | 3/10 |
| `nr_128x4_lr0.1` | 89.0 % | 0.914 | 0.347 | 0.090 | 0.070 | 1/10 |
| `nr_128x4_lr0.1_cal5_cosine` | 90.7 % | 0.925 | 0.348 | 0.076 | 0.070 | 1/10 |
| `nr_128x4_lr0.05` | 90.0 % | 0.920 | 0.356 | 0.059 | 0.079 | 1/10 |
| `nr_1024x1_lr0.1` | 90.2 % | 0.922 | 0.361 | 0.111 | 0.083 | 1/10 |
| `nr_128x4_relu_lr0.1` | 90.7 % | 0.926 | 0.409 | 0.151 | 0.131 | 1/10 |
| `nr_256x2_relu_lr0.1` | 90.7 % | 0.925 | 0.438 | 0.184 | 0.160 | 2/10 |
| `nr_512x2_lr0.01` | 89.5 % | 0.917 | 0.471 | 0.064 | 0.194 | 0/10 |
| `nr_128x4_lr0.01` | 89.7 % | 0.918 | 0.755 | 0.064 | 0.478 | 0/10 |

Sin residuales, las redes profundas (128 × 4 con Sigmoid y lr 0,01) apenas aprenden en 200 épocas. Las mejores son las poco profundas con lr 0,1.

### Ronda N: más capas y entrenamientos más largos

| Configuración | Accuracy | M1 | M2 | Desv. M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|---|
| `base` | 91.0 % | 0.930 | 0.278 | 0.079 | 0.000 | 0/10 |
| `400ep` | 90.8 % | 0.926 | 0.287 | 0.081 | 0.009 | 4/10 |
| `600ep` | 91.0 % | 0.930 | 0.292 | 0.094 | 0.014 | 2/10 |
| `256x4_600ep` | 92.3 % | 0.939 | 0.296 | 0.096 | 0.018 | 4/10 |
| `128x8` | 91.2 % | 0.931 | 0.303 | 0.085 | 0.025 | 4/10 |
| `256x8` | 91.0 % | 0.930 | 0.309 | 0.105 | 0.031 | 3/10 |
| `128x8_400ep` | 90.8 % | 0.931 | 0.319 | 0.099 | 0.042 | 3/10 |
| `600ep_giro10_zoom15` | 91.5 % | 0.933 | 0.347 | 0.130 | 0.069 | 1/10 |
| `128x12` | 90.3 % | 0.924 | 1.415 | 3.202 | 1.137 | 3/10 |

### Ronda O: confirmación del espejo suave (5 partes × 5 semillas)

| Configuración | Accuracy | M1 | M2 | Desv. M2 | ΔM2 vs base | Gana en |
|---|---|---|---|---|---|---|
| `espejo0.05` | 91.4 % | 0.933 | 0.272 | 0.035 | -0.017 | 13/25 |
| `256x4_espejo0.05` | 91.7 % | 0.935 | 0.275 | 0.041 | -0.015 | 11/25 |
| `base` | 90.8 % | 0.928 | 0.289 | 0.068 | 0.000 | 0/25 |

### Análisis de errores

16 de las 200 fotos de desarrollo se fallan en al menos 4 de cada 5 entrenamientos (5 semillas, ronda I) y aportan el 72 % de la M2. En las fotos que acierta, el modelo da a la clase correcta una probabilidad mediana de 0,99; en las que falla, de 0,13. Por eso promediar varias redes ayuda poco: todas fallan las mismas fotos. Casi todas estas fotos tienen la cabeza girada fuera del plano de la imagen, una iluminación muy distinta a la de las demás fotos de esa persona, o son de dos personas muy parecidas (27 y 36 se confunden en los dos sentidos). Los giros y el zoom no pueden imitar ninguno de esos casos.

## Archivos

- `competicion.py`: datos, repartos, modelo, augmentation, entrenamiento, rondas, modelo final y predicción.
- `modelos/` (no se sube): pesos de los candidatos entrenados con las 240 fotos, generados con `--final`.
- `resultados/ronda_X.csv`: una fila por entrenamiento (configuración, reparto, semilla, accuracy, top-3, M1, M2, mejor época).
- No se suben los datos (`*.npz`) ni las curvas y probabilidades por entrenamiento: el script las regenera.
