# Análisis temático de proyectos H2020 (CORDIS)

**Tratamiento de Datos — Máster en Ingeniería de Telecomunicación, UC3M (2026/27)**

Autor: Daniel Bahrami

---

## 1. Problema y conjunto de datos

[CORDIS](https://cordis.europa.eu/) es el repositorio público de la Comisión Europea con la información
de los proyectos de investigación que financia. Trabajamos con los proyectos del programa
**Horizonte 2020** (H2020, 2014–2020): `projects.xlsx` contiene **35.378 proyectos y 19 variables**
(identificador, acrónimo, título, resumen, fechas, coste, contribución de la UE, convocatoria,
esquema de financiación, países participantes, publicaciones, patentes y códigos temáticos).

Cada proyecto lleva asociada una lista de términos de **EuroSciVoc**, la taxonomía de disciplinas
científicas de la Oficina de Publicaciones de la UE. `SciVocCodes.xlsx` describe, en 1.013 filas, los
nodos que aparecen en el conjunto de datos con su camino completo desde la raíz (tres filas no tienen
código y se ignoran). En ese fichero los caminos tienen hasta siete niveles y hay seis raíces, que
corresponden a grandes campos de la OCDE (ciencias naturales, ingeniería, medicina, agricultura,
ciencias sociales y humanidades). El enunciado describe la taxonomía completa, con siete raíces, pero
una de ellas no aparece en ningún proyecto del conjunto de datos.

**Objetivo:** clasificar cada proyecto en su disciplina de **nivel 2** de EuroSciVoc a partir
únicamente del texto de su resumen (problema multiclase), comparando representaciones del texto
y modelos, y repetir el análisis con las 6 áreas de **nivel 1**.

### 1.1. Construcción de la variable objetivo

Un proyecto tiene en general varios términos EuroSciVoc, de distintos niveles. Siguiendo la
Sección 3 del enunciado:

1. Cada término se sustituye por su **ancestro de nivel 2**, recorriendo su camino en la jerarquía.
   Los términos de nivel 1 no tienen ancestro de nivel 2 y se descartan.
2. La etiqueta del proyecto es la del **primer término** de su lista que produce un nivel 2 válido, y
   la etiqueta de nivel 1 es la raíz de ese mismo nivel 2.
3. Se descartan los proyectos sin ninguna etiqueta válida: 3.326 no tienen códigos y 70 solo tienen
   códigos de nivel 1.

| | Proyectos | % |
|---|---:|---:|
| Fichero original | 35.378 | 100,00 |
| Con etiqueta de nivel 2 válida | **31.982** | **90,40** |
| Clases de nivel 2 / nivel 1 | 39 / 6 | |

El punto de control del enunciado es 90,31 %. Esa cifra (31.951 proyectos) se obtiene exactamente
si solo se mira el *primer* término y se descarta el proyecto cuando ese término es de nivel 1. La
diferencia son 31 proyectos cuyo primer término es una raíz pero que tienen términos posteriores
válidos. Hemos seguido la redacción del enunciado («la primera categoría disponible para la que
pueda extraerse un objetivo válido»). El script admite las dos reglas
(`--rule first_valid | first_code`) y la diferencia es de 31 proyectos (0,09 % del fichero). No se ha repetido todo el análisis con
la otra regla.

**Coste de la simplificación.** Asignar una sola etiqueta a cada proyecto es una decisión
arbitraria, y los datos lo confirman:

| Comprobación | Valor |
|---|---:|
| Proyectos con una única categoría de nivel 2 | 32,2 % |
| Proyectos con una única categoría de nivel 1 | 47,2 % |
| Etiquetas que cambiarían con la regla «categoría de nivel 2 más frecuente» | 12,1 % |
| Etiquetas que cambiarían con la regla «categoría de nivel 1 más frecuente» | 11,5 % |

Las cuatro cifras las calcula `scripts/01_prepare_data.py` y se guardan en `results/prepare_summary.json`.

Es decir, dos de cada tres proyectos pertenecen legítimamente a más de una disciplina de nivel 2, y
el modelo puede «equivocarse» prediciendo una categoría que el proyecto también tiene (§5.4). Esta
simplificación introduce ambigüedad en la etiqueta de referencia y limita el rendimiento medido,
aunque no fija por sí sola un máximo concreto. El análisis de errores (§5.4) y la extensión (§6)
estudian sus consecuencias. Además, como advierte el enunciado, parte de los términos EuroSciVoc se
sugirieron con herramientas automáticas de procesamiento del lenguaje sobre los propios textos, por
lo que la etiqueta tiene ruido (§2.4).

Todas las categorías de nivel 2 y nivel 1 de cada proyecto se conservan en `all_l2` / `all_l1`. El
proyecto básico no las usa para entrenar, sino para el análisis de errores (§5.4). La extensión
(§6) usa `all_l2` como objetivo multietiqueta.

### 1.2. Partición train / validación / test

| Partición | Proyectos | % |
|---|---:|---:|
| Entrenamiento | 22.387 | 70,0 |
| Validación | 4.795 | 15,0 |
| Test | 4.800 | 15,0 |

- **Estratificada por la clase de nivel 2** y con semilla fija (42), de modo que las 39 clases
  aparecen en las tres particiones, incluida la más pequeña (*other medical sciences*: 7 / 1 / 1).
- **Una única partición para todos los experimentos**: todas las combinaciones de representación y
  modelo se entrenan, ajustan y evalúan sobre exactamente los mismos proyectos, así que sus
  resultados son directamente comparables.
- **Sin fuga por duplicados**: en el fichero original hay 25 filas más que resúmenes distintos, es
  decir, algunos proyectos comparten exactamente el mismo resumen. Los proyectos se agrupan por
  resumen antes de dividir, así que un mismo texto nunca está a la vez en entrenamiento y en test.
- Todo lo que se *aprende* de los datos (vocabulario e IDF, Word2Vec, escaladores, hiperparámetros)
  se ajusta solo con entrenamiento y validación. El test se reserva para la
  evaluación final y no interviene en ninguna selección de hiperparámetros, épocas ni umbrales.

## 2. Análisis exploratorio

Todas las figuras y tablas de esta sección las genera `scripts/02_eda.py`. Las estadísticas de
vocabulario se calculan solo con la partición de entrenamiento.

### 2.1. Descripción general

El fichero original tiene 35.378 filas y 19 columnas (`results/eda_overview.csv`). El resumen, el
título y las variables económicas están completos. Los valores ausentes se concentran en variables
que no usamos como entrada del modelo:

| Variable | Ausentes | % |
|---|---:|---:|
| `patentID` | 34.499 | 97,5 |
| `masterCall` | 20.358 | 57,5 |
| `publicationID` | 18.166 | 51,4 |
| `euroSciVocCode` | 3.326 | 9,4 |
| `startDate` / `endDate` | 11 | 0,03 |

En `publicationID` y `patentID`, un valor ausente significa «sin publicaciones / patentes», no un
dato perdido. Excel limita cada celda a 32.767 caracteres y una lista de publicaciones aparece
truncada, así que las contamos con una expresión regular en lugar de interpretarlas como lista de Python.

### 2.2. Distribución de la variable objetivo

![Distribución nivel 2](figures/eda_target_l2.png)

![Distribución nivel 1](figures/eda_target_l1.png)

| | Nivel 2 | Nivel 1 |
|---|---:|---:|
| Clases | 39 | 6 |
| Clase mayoritaria | biological sciences (3.464) | natural sciences (12.523) |
| Clase minoritaria | other medical sciences (9) | agricultural sciences (647) |
| Ratio mayoritaria / minoritaria | 384,9 | 19,4 |
| Entropía normalizada | 0,851 | 0,836 |
| **Baseline (clase mayoritaria): accuracy** | **10,8 %** | **39,2 %** |
| Baseline (clase mayoritaria): macro-F1 | 0,005 | 0,094 |

El desbalance es fuerte: las tres clases mayores reúnen el 28 % de los proyectos y doce clases tienen
menos de 150. Tiene tres consecuencias para el diseño experimental:

- **La accuracy sola es engañosa.** Un modelo que ignore las clases pequeñas puede tener buena
  accuracy, así que la métrica principal será la **macro-F1**, que pondera igual todas las clases,
  acompañada de accuracy y weighted-F1.
- **Ponderación por clase** (`class_weight="balanced"` o pérdida ponderada) como hiperparámetro a
  comparar en validación.
- Las métricas de las clases con menos de 10 proyectos en test son muy inestables (un acierto más o
  menos mueve mucho su F1), lo que debe tenerse en cuenta al interpretar el desglose por clase.

### 2.3. Ambigüedad de la etiqueta

![Categorías de nivel 2 por proyecto](figures/eda_n_l2_per_project.png)

Solo el 32,2 % de los proyectos tiene una única categoría de nivel 2, el 31,8 % tiene dos y el 36 %
restante tres o más. Es la cuantificación directa del coste de la simplificación de §1.1.

### 2.4. Longitud y calidad de los resúmenes

![Longitud de los resúmenes](figures/eda_summary_length.png)

- La mediana es de **276 palabras** (1.960 caracteres). La distribución se acumula
  cerca de los **2.000 caracteres**: el 27 % de los resúmenes tiene al menos 1.990 y solo el 1,3 %
  supera los 2.000. Es compatible con un límite de longitud del campo en CORDIS, aunque los datos no
  permiten saber qué resúmenes se recortaron realmente.
- Para los modelos Transformer (límite de 512 *tokens*) esto es favorable: la longitud está acotada.
  El porcentaje exacto que supera 512 tokens se mide con el tokenizador en §3.4.
- **Ruido:** 25 resúmenes tienen menos de 30 palabras (`results/eda_short_summaries.csv`). Algunos
  repiten el título o solo dicen «H2020», y en ellos aparecen etiquetas difíciles de justificar por
  el texto (p. ej., un proyecto de historia sobre la esclavitud en el Sacro Imperio etiquetado como
  *law*). Los mantenemos: son el 0,08 % de los datos y eliminarlos solo de test sería manipular la
  evaluación.

### 2.5. Proyectos por año y por país

![Proyectos por año](figures/eda_projects_per_year.png)

![Países coordinadores](figures/eda_countries.png)

Los proyectos empiezan entre 2014 y 2023, con unos 4.500 anuales entre 2015 y 2019. Los que empiezan
en 2014 y a partir de 2022 son menos porque corresponden al arranque y al cierre del programa. Hay 57 países
coordinadores: Reino Unido, España, Alemania, Francia e Italia coordinan más de la mitad de los
proyectos.

### 2.6. Vocabulario

![Términos más frecuentes](figures/eda_top_terms.png)

![Nube de palabras](figures/eda_wordcloud.png)

Una vez eliminadas las *stopwords* generales del inglés, los términos más frecuentes (*project*,
*new*, *research*, *based*, *development*…) son propios del género «resumen de proyecto» y no
discriminan entre disciplinas. Esto justifica eliminar términos que aparecen en una fracción muy
grande de documentos (`max_df`), que se trata como hiperparámetro de TF-IDF (§3.2). Con `min_df = 5`, el vocabulario de entrenamiento tiene 21.434 términos.

En cambio, los términos con mayor TF-IDF medio en cada área frente al resto
(`results/eda_terms_by_l1.csv`) son muy característicos, lo que indica que el texto contiene
información suficiente para clasificar:

| Área (nivel 1) | Selección de los términos más característicos (train) |
|---|---|
| natural sciences | quantum, physics, data, climate, theory, molecular, dna, species, dynamics, evolution |
| engineering and technology | energy, technology, materials, power, cost, market, industrial, renewable, solar, manufacturing |
| social sciences | innovation, policy, social, smes, transport, services, political, management, european |
| medical and health sciences | patients, clinical, cancer, disease, cells, treatment, drug, immune, therapy |
| humanities | history, cultural, historical, language, century, linguistic, texts, literary, religious |
| agricultural sciences | food, wood, plant, farming, agriculture, production, farmers, crop, agricultural |

También se observan solapamientos que anticipan confusiones: *innovation*, *smes* y *market*
aparecen en ciencias sociales (proyectos de apoyo a la innovación en pymes) y en ingeniería, y
*political* / *social* aparecen tanto en ciencias sociales como en humanidades. En
`results/eda_examples.md` hay un ejemplo de resumen por área de nivel 1 y, como complemento,
`results/eda_examples_l2.md` recoge un ejemplo de cada una de las 39 disciplinas de nivel 2, tomado de
la partición de entrenamiento.

## 3. Representaciones del texto

Se comparan tres formas de convertir cada resumen en un vector. Todo lo que se aprende de los datos (vocabulario, pesos IDF, embeddings de Word2Vec, escaladores) se ajusta solo con la partición de entrenamiento y se aplica sin cambios a validación y test.

### 3.1. Preprocesamiento

TF-IDF y Word2Vec trabajan sobre el texto preprocesado con spaCy (`en_core_web_sm`, sin analizador sintáctico ni de entidades, `scripts/03_preprocess.py`). Cada resumen se convierte en la lista de sus lemas en minúsculas, conservando solo los tokens alfabéticos de tres o más caracteres que no son *stopwords*. Ejemplo de un resumen de entrenamiento (`results/preprocess_examples.md`):

> **Original.** *Planetary seismology is a key technique to image the internal structure of planetary objects, and target fundamental science objectives…*
>
> **Preprocesado.** `planetary seismology key technique image internal structure planetary object target fundamental science objective…`

| | Valor |
|---|---:|
| Lemas por resumen (media / mediana) | 156 / 163 |
| Palabras conservadas | 58,9 % |
| Resúmenes sin ningún token útil | 1 |
| Vocabulario bruto de entrenamiento | 77.389 lemas |

La lematización transforma cada documento por separado y no aprende nada del corpus, así que aplicarla a todos los proyectos a la vez, sin distinguir particiones, no filtra información de validación ni de test. El modelo RoBERTa no usa este preprocesamiento: necesita las frases completas para interpretar cada palabra en su contexto.

### 3.2. TF-IDF

Vectorizador de scikit-learn sobre los lemas, con `min_df = 5` (se descartan los términos que aparecen en menos de cinco resúmenes de entrenamiento) y `sublinear_tf = True` (se usa 1 + log(tf) para que un término repetido no domine el vector). Con unigramas, el vocabulario tiene 16.989 términos y cada documento usa 107 de media, de modo que solo el 0,63 % de la matriz es distinto de cero. Con bigramas, el vocabulario sube a 111.058 términos.

El análisis exploratorio mostró que los términos más frecuentes son propios del género y no de la disciplina (§2.6). Sin embargo, con `max_df = 0,5` solo desaparecen tres términos (*project*, *develop*, *new*), porque palabras como *research* o *innovation* no llegan a la mitad de los resúmenes. Por eso `max_df` (0,1 · 0,25 · 0,5) y el rango de n-gramas (unigramas o unigramas + bigramas) se tratan como hiperparámetros y se eligen en validación junto con el modelo (§4.4).

### 3.3. Word2Vec

Se entrena un modelo Word2Vec propio con los resúmenes lematizados de entrenamiento (skip-gram, 200 dimensiones, ventana de 5 palabras, `min_count = 5`, 10 épocas). Se prefirió a unos vectores preentrenados de uso general porque el vocabulario de los resúmenes es muy técnico y así queda cubierto: solo el 3,6 % de los tokens de validación y de test no tiene vector, y ningún documento de esas particiones se queda sin tokens conocidos. El entrenamiento usa un solo hilo, una semilla fija y una función de *hash* determinista, para que el resultado sea reproducible. En nuestras pruebas, dos ejecuciones con las versiones de `requirements.txt` dieron los mismos vectores. En otra máquina con otras bibliotecas numéricas podrían aparecer diferencias mínimas de redondeo.

Los vecinos más cercanos confirman que los vectores capturan relaciones del dominio:

| Palabra | Vecinos más cercanos |
|---|---|
| *solar* | photovoltaic, concentrating, concentrator, pvt, cpv |
| *cancer* | prostate, melanoma, malignancy, breast, colorectal |
| *quantum* | qip, polariton, qubit, entanglement, ultracold |
| *manuscript* | coptic, text, unedited, commentary, epigraphy |
| *crop* | cropping, barley, legume, tomato, agronomic |

El vector de cada documento es la media de los vectores de sus palabras. Se comparan dos variantes: la media simple y la media ponderada por el peso TF-IDF de cada palabra, que debería reducir la influencia de los términos comunes. Antes de entrar en los modelos, los vectores se estandarizan con la media y la desviación de entrenamiento.

### 3.4. Embeddings contextuales (RoBERTa congelado)

Se usa `roberta-base` (Hugging Face) como extractor de características, con sus pesos congelados (`scripts/05_contextual_embeddings.py`). Cada resumen original, sin preprocesar, se representa por la media de los vectores de la última capa de todos sus tokens, sin contar los tokens especiales de inicio y fin (*mean pooling*, 768 dimensiones). Se optó por la media porque RoBERTa no se preentrenó con ningún objetivo que concentre en el token inicial una representación del texto completo. No se compararon experimentalmente las dos formas de agregar.

![Longitud en tokens](figures/contextual_token_lengths.png)

RoBERTa admite como máximo 512 tokens, incluidos los dos especiales que marcan el inicio y el final (`<s>` y `</s>`), así que en cada trozo caben 510 tokens de texto. Con su tokenizador, la mediana es de 361 tokens por resumen y el percentil 95 de 416, así que solo 26 resúmenes (0,08 %) superan ese límite. Esos se dividen en trozos consecutivos de 510 tokens y su vector es la media de todos sus tokens de texto, sumando los de todos los trozos, de forma que no se pierde texto. El cálculo de los 31.982 vectores tarda 127 s en una GPU RTX 5050 de portátil con precisión mixta. Los vectores también se estandarizan con las estadísticas de entrenamiento.

## 4. Modelos y protocolo experimental

**Protocolo común.** Todos los modelos se entrenan con la misma partición de entrenamiento (22.387 resúmenes). Los hiperparámetros se eligen con la macro-F1 de validación (4.795), que también se usa para la parada temprana de las redes. El test (4.800) se reserva para la evaluación final (§5) y no interviene en ninguna selección. Los modelos finales se entrenan solo con entrenamiento, sin añadir validación, para que todos sigan exactamente el mismo protocolo (las redes y el fine-tuning necesitan la validación para decidir cuándo parar). Se descartó la validación cruzada porque multiplicaría por cinco el coste de una búsqueda que ya incluye cientos de entrenamientos, y una partición de validación de casi cinco mil documentos da una estimación estable.

### 4.1. Scikit-learn

Se usan dos clasificadores lineales, regresión logística multinomial y SVM lineal (`LinearSVC`). Son la referencia habitual en clasificación de texto. Con representaciones dispersas de alta dimensión, un modelo lineal bien regularizado suele igualar a otros más complejos, y es mucho más rápido. Se descartaron k-NN y *random forest*, que escalan mal con más de cien mil dimensiones dispersas. En ambos modelos se ajusta la regularización `C` y la ponderación de clases (`class_weight="balanced"`, que da a cada clase un peso inversamente proporcional a su frecuencia y así compensa el desbalance). Con los vectores densos, la SVM resuelve el problema primal (`dual=False`), mucho más rápido cuando hay muchas más muestras que dimensiones. La búsqueda se reparte entre 12 procesos (`scripts/06_select_sklearn.py`).

### 4.2. Red neuronal en PyTorch

Perceptrón multicapa con una o dos capas ocultas (Linear → ReLU → Dropout) y una capa de salida de 39 clases (`src/cordis/nn.py`). Se entrena con entropía cruzada, opcionalmente ponderada por clase con la misma fórmula que `class_weight="balanced"`, optimizador AdamW (tasa de aprendizaje 10⁻³, *weight decay* 10⁻⁴) y lotes de 256 documentos. Se detiene cuando la macro-F1 de validación no mejora en 5 épocas y se recuperan los pesos de la mejor época. Con TF-IDF, la red usa la configuración del vectorizador elegida antes en la búsqueda de scikit-learn (`max_df` 0,25 y bigramas), así que su búsqueda se centra solo en la arquitectura y el entrenamiento. La primera capa se calcula como producto disperso, sin convertir en densa la matriz TF-IDF de 111.037 términos.

![Curvas de aprendizaje](figures/mlp_learning_curves.png)

Las curvas de la mejor red de cada representación muestran dos comportamientos distintos. Con TF-IDF, la pérdida de entrenamiento cae casi a cero en cinco épocas, mientras que la macro-F1 de validación alcanza su máximo en la tercera y luego baja. La red memoriza los documentos de entrenamiento con sus decenas de miles de entradas, es decir, sobreajusta. Con los vectores densos el aprendizaje es más lento y estable, y la mejor época llega entre la 17 y la 19.

### 4.3. Fine-tuning de un Transformer (Hugging Face)

A diferencia de §3.4, aquí se actualizan todos los pesos de `roberta-base` con las etiquetas del problema. Se añade una capa de clasificación de 39 clases y se entrena con un bucle propio en PyTorch (`src/cordis/finetune.py`), escrito así para que cada paso sea explícito. Se usa entropía cruzada ponderada por clase, AdamW con tasa de aprendizaje 2·10⁻⁵ y *weight decay* 0,01, calentamiento lineal durante el 6 % de los pasos y decaimiento lineal hasta cero, lotes de 8 resúmenes con acumulación de gradiente (lote efectivo de 32), precisión mixta bf16 y recorte del gradiente a norma 1. Los resúmenes se truncan a 512 tokens, lo que solo afecta a 26 documentos. Se conserva la época con mejor macro-F1 en validación. Todo se ejecuta en local, en una GPU RTX 5050 de portátil con 8 GB.

![Curvas del fine-tuning](figures/finetune_curves.png)

| Época | Ronda 1 (4 épocas) | Ronda 2 (6 épocas) |
|---|---:|---:|
| 1 | 0,331 | 0,330 |
| 2 | 0,374 | 0,373 |
| 3 | 0,423 | 0,427 |
| 4 | 0,437 | 0,446 |
| 5 | — | 0,449 |
| 6 | — | **0,458** |
| Tiempo | 28,8 min | 43,3 min |

*Macro-F1 en validación por época.*

En la primera ronda (4 épocas) la mejor época fue la última y la curva seguía subiendo, así que se repitió con 6 épocas. La época 4 no da lo mismo en las dos rondas. Una posible causa es que la tasa de aprendizaje decae linealmente hasta cero al final del entrenamiento, así que con 6 épocas en la cuarta todavía es más alta. En la segunda ronda la mejor vuelve a ser la última (0,458), y la macro-F1 de validación seguía subiendo, aunque con mejoras menores que en las primeras épocas (+0,018, +0,004 y +0,009 en las tres últimas). Que la mejor sea la última no basta por sí solo para saber cuántas épocas más serían útiles, porque el calendario de la tasa de aprendizaje cambia con la duración del entrenamiento. No puede descartarse que una ejecución con más épocas mejorase el resultado. Se paró en 6 por coste, ya que otra ronda de 8 épocas supondría casi una hora más de GPU. Es una limitación consciente del estudio.

### 4.4. Selección de hiperparámetros

La búsqueda se hizo en dos rondas. En la primera, varios óptimos quedaron en el extremo de la rejilla: la SVM sobre TF-IDF en el valor más alto de `C` probado y los modelos sobre RoBERTa en los más bajos, y las redes sobre vectores densos en la capa oculta más grande. Cuando el mejor valor es un extremo no se sabe si más allá había uno mejor, así que en la segunda ronda se desplazaron las rejillas hacia esos extremos. También se quitaron valores que siempre eran peores y además los más lentos (la SVM sobre RoBERTa con `C = 1` tardaba 20 minutos por ajuste). Los resultados de ambas rondas están en `results/*_ronda1.*` y en los ficheros sin sufijo. En la regularización `C` de los modelos lineales, tras la segunda ronda solo un óptimo sigue en un extremo, el de la SVM sobre RoBERTa congelado (`C` = 0,0001), y con una meseta (0,304 frente a 0,303 con `C` = 0,001). Las SVM sobre Word2Vec quedan en el valor más alto de la segunda rejilla (`C` = 0,1), pero `C` = 1, probado en la primera ronda, ya era peor. En las redes, dos configuraciones ganadoras usan una capa de 1.024 neuronas, el mayor tamaño de capa simple probado. No se amplió más porque pasar de 512 a 1.024 neuronas mejora como mucho 0,006.

| Modelo | Hiperparámetro | Valores explorados (ronda 1 → ronda 2) |
|---|---|---|
| TF-IDF | `max_df` · n-gramas | 0,1 · 0,25 · 0,5 · {1}, {1, 2} |
| SVM sobre TF-IDF | `C` | 0,03 · 0,1 · 0,3 · 1 → 0,1 · 0,3 · 1 · 3 |
| Logística sobre TF-IDF | `C` | 1 · 3 · 10 · 30 → 1 · 3 · 10 |
| SVM sobre vectores densos | `C` | 0,001 · 0,01 · 0,1 · 1 → 0,0001 · 0,001 · 0,01 · 0,1 |
| Logística sobre vectores densos | `C` | 0,01 · 0,1 · 1 · 10 → 0,001 · 0,01 · 0,1 · 1 |
| Todos los anteriores | `class_weight` | ninguno · balanced |
| Red | capas ocultas | (256), (512) → (256), (512), (1024), (512, 256) |
| Red | dropout · pérdida ponderada | 0,2 · 0,5 · sí, no |

Sumando las dos rondas se evaluaron 276 combinaciones de scikit-learn y 96 configuraciones de red. Solo en la segunda ronda (132 combinaciones y 64 redes), los ajustes de scikit-learn suman 177 minutos, unos 17 minutos de reloj con 12 procesos en paralelo, y los de las redes unos 9 minutos de GPU. Las 32 configuraciones de red que se repitieron en las dos rondas dieron exactamente la misma macro-F1. Al repetir todo el pipeline (§8.3), las redes sobre vectores densos volvieron a dar los mismos valores, y las redes sobre TF-IDF variaron como mucho 0,0033 en validación, sin cambiar ninguna elección. Una posible explicación es que el producto disperso en GPU no es exactamente determinista, aunque no se ha aislado su causa.

Mejor configuración de cada representación y modelo (macro-F1 y accuracy en **validación**):

| Representación | Modelo | Configuración elegida | Macro-F1 | Accuracy |
|---|---|---|---:|---:|
| Texto original | RoBERTa con fine-tuning | 6 épocas, lr 2·10⁻⁵ | **0,458** | 0,546 |
| TF-IDF (`max_df` 0,25, bigramas) | SVM lineal | `C` = 1, balanced | 0,439 | 0,538 |
| TF-IDF (`max_df` 0,1, unigramas) | Regresión logística | `C` = 3, balanced | 0,416 | 0,505 |
| TF-IDF (`max_df` 0,25, bigramas) | Red | 1024, dropout 0,5, ponderada | 0,393 | 0,498 |
| Word2Vec (media TF-IDF) | Red | 1024, dropout 0,5, ponderada | 0,341 | 0,433 |
| RoBERTa congelado | Red | 512, dropout 0,2, ponderada | 0,339 | 0,417 |
| Word2Vec (media) | Red | 512, dropout 0,2, ponderada | 0,331 | 0,426 |
| Word2Vec (media) | Regresión logística | `C` = 0,1 | 0,315 | 0,462 |
| Word2Vec (media TF-IDF) | Regresión logística | `C` = 1 | 0,312 | 0,456 |
| RoBERTa congelado | Regresión logística | `C` = 0,01 | 0,312 | 0,456 |
| Word2Vec (media) | SVM lineal | `C` = 0,1 | 0,309 | 0,467 |
| RoBERTa congelado | SVM lineal | `C` = 0,0001, balanced | 0,304 | 0,413 |
| Word2Vec (media TF-IDF) | SVM lineal | `C` = 0,1 | 0,303 | 0,467 |

Lo que muestra la selección:

- **El fine-tuning es el mejor sistema en validación** (0,458), seguido muy de cerca por TF-IDF con SVM (0,439). Ajustar los pesos de RoBERTa mejora unos 12 puntos respecto a usarlo congelado (0,339 con la mejor red).
- **Entre las representaciones fijas, TF-IDF es claramente la mejor**, unos diez puntos por encima de Word2Vec y de RoBERTa congelado, que quedan prácticamente empatados. Una posible explicación es que los términos técnicos concretos (*qubit*, *melanoma*, *barley*) identifican la disciplina casi por sí solos, y TF-IDF los conserva como dimensiones propias, mientras que las representaciones densas los promedian con cientos de palabras.
- **La ponderación por clase es decisiva con TF-IDF** (con la misma configuración, la SVM pasa de 0,366 a 0,439). En los modelos lineales sobre vectores densos apenas influye, y en cinco de las seis combinaciones es mejor sin ponderar.
- **Los bigramas mejoran la SVM** (de 0,413 a 0,439) pero no la regresión logística. El valor de `max_df` apenas influye.
- **La red no supera a la SVM con TF-IDF**, porque sobreajusta (§4.2). **Con los vectores densos sí mejora a los modelos lineales en validación**, en unos 2–3 puntos. Una posible explicación es que combina de forma no lineal las características de entrada. En test la ventaja se reduce o desaparece, y con RoBERTa congelado la logística queda incluso por delante (§5.1).
- **Ampliar la red no compensa.** Pasar de 512 a 1024 neuronas mejora la macro-F1 como mucho 0,006 (y con RoBERTa la empeora), y añadir una segunda capa oculta empeora en todas las representaciones.

Estas diferencias son de validación. Su significancia se valora en test con intervalos de confianza (§5).

## 5. Resultados

Todos los resultados de esta sección se obtienen con `scripts/09_evaluate.py`. El script reentrena cada combinación con la configuración elegida en validación (§4.4), predice el test una única vez y calcula los intervalos de confianza. El fine-tuning no se repite, porque sus probabilidades sobre validación y test ya se guardaron al entrenarlo (§4.3). Al reentrenar, la macro-F1 de validación de algunos modelos difiere de la de la selección en la cuarta cifra decimal (por ejemplo, 0,3150 frente a 0,3148), por el cálculo en paralelo de la regresión logística y de la GPU. No cambia ninguna elección ni conclusión.

### 5.1. Comparativa representaciones × modelos (nivel 2)

**Métricas.** La métrica principal es la **macro-F1**, la media de la F1 de las 39 clases, que da el mismo peso a todas. Con un desbalance de 520 a 1 proyectos en test (§2.2), la accuracy y la F1 ponderada las dominan las clases grandes, y un modelo que ignorase las pequeñas apenas lo notaría. Se dan también la accuracy, por ser la más fácil de interpretar, y la F1 ponderada, que promedia la F1 de cada clase según su tamaño. Como referencia mínima se incluye un clasificador que predice siempre la clase mayoritaria (*biological sciences*).

![Comparativa en test](figures/test_comparison.png)

| Representación | Modelo | Macro-F1 val. | **Macro-F1 test** (IC 95 %) | Accuracy test (IC 95 %) | F1 ponderada |
|---|---|---:|---:|---:|---:|
| Texto original | RoBERTa con fine-tuning | 0,458 | **0,434** (0,411–0,461) | **0,553** (0,539–0,567) | **0,556** |
| TF-IDF | SVM lineal | 0,439 | 0,399 (0,380–0,425) | 0,544 (0,531–0,558) | 0,541 |
| TF-IDF | Regresión logística | 0,416 | 0,383 (0,363–0,409) | 0,508 (0,494–0,521) | 0,512 |
| TF-IDF | Red | 0,393 | 0,372 (0,355–0,395) | 0,504 (0,491–0,518) | 0,510 |
| Word2Vec (media TF-IDF) | Red | 0,341 | 0,321 (0,305–0,335) | 0,428 (0,414–0,441) | 0,440 |
| Word2Vec (media) | Red | 0,331 | 0,314 (0,297–0,327) | 0,424 (0,409–0,437) | 0,436 |
| Word2Vec (media TF-IDF) | Regresión logística | 0,312 | 0,314 (0,295–0,334) | 0,454 (0,441–0,468) | 0,448 |
| Word2Vec (media) | SVM lineal | 0,309 | 0,309 (0,292–0,333) | 0,476 (0,463–0,490) | 0,462 |
| Word2Vec (media TF-IDF) | SVM lineal | 0,303 | 0,307 (0,290–0,331) | 0,468 (0,454–0,482) | 0,454 |
| Word2Vec (media) | Regresión logística | 0,315 | 0,306 (0,288–0,329) | 0,456 (0,443–0,469) | 0,446 |
| RoBERTa congelado | Regresión logística | 0,312 | 0,302 (0,284–0,324) | 0,458 (0,445–0,472) | 0,449 |
| RoBERTa congelado | SVM lineal | 0,304 | 0,297 (0,283–0,310) | 0,415 (0,401–0,428) | 0,427 |
| RoBERTa congelado | Red | 0,339 | 0,297 (0,281–0,314) | 0,419 (0,405–0,433) | 0,426 |
| — | Clase mayoritaria | 0,005 | 0,005 | 0,108 | 0,021 |

- **El fine-tuning es también el mejor sistema en test**, con 0,434 de macro-F1 y 0,553 de accuracy. Le sigue TF-IDF con SVM (0,399), que es el mejor de los sistemas que no ajustan un Transformer y se entrena en segundos en CPU.
- **Los cuatro primeros mantienen el orden de validación.** Siete de los trece sistemas bajan entre 0,017 y 0,042 de validación a test, y los otros seis 0,010 como mucho (dos suben ligeramente). Bajan más las redes, el fine-tuning y los modelos sobre TF-IDF, que tienen más capacidad o más hiperparámetros ajustados, y casi nada los lineales sobre vectores densos. Puede reflejar que la configuración elegida es la que mejor funcionó en validación, lo que la sobrestima un poco, además de la variación entre muestras.
- **Las representaciones densas fijas no se distinguen entre sí.** Las nueve combinaciones de Word2Vec y RoBERTa congelado quedan entre 0,297 y 0,321, con intervalos que se solapan casi por completo. La ventaja de la red sobre los modelos lineales que se vio en validación con estas representaciones se reduce en test a menos de 0,015, por debajo de la referencia práctica de §5.3.
- **Accuracy y macro-F1 no ordenan igual.** Con Word2Vec, la SVM sin ponderar tiene más accuracy (0,476) que la red ponderada (0,428), pero menos macro-F1. La ponderación por clase sacrifica aciertos en las clases grandes a cambio de reconocer las pequeñas, que es justo lo que premia la macro-F1.

**Desglose por clase.** La figura muestra la F1 en test de cada clase con el sistema de referencia, coloreada por su área de nivel 1 (tabla completa en `results/per_class_f1.csv`).

![F1 por clase](figures/per_class_f1.png)

- **La F1 está muy asociada al tamaño de la clase** (correlación de Spearman 0,83 con el número de proyectos en test). Las 20 clases con 50 o más proyectos en test tienen una F1 media de 0,55, y las 19 restantes de 0,31.
- **Las tres clases con F1 nula son las más pequeñas** (*other medical sciences*, *environmental biotechnology* y *media and communications*, con 1, 5 y 6 proyectos en test). Con tan pocos ejemplos, su F1 depende de uno o dos aciertos, y aun así cada una pesa lo mismo que *biological sciences* en la macro-F1. Esa es buena parte de la anchura de los intervalos.
- **Por áreas**, las ciencias naturales son las mejor clasificadas (F1 media 0,57) y las ciencias agrícolas las peores (0,35). Las clases «cajón de sastre» (*other humanities*, *other engineering and technologies*) quedan por debajo de la media de su área, como cabe esperar de categorías sin un vocabulario propio.
- **Las clases pequeñas tienden a predecirse de más.** *Medical engineering* tiene una exhaustividad de 0,68 pero una precisión de 0,28. Es el efecto de ponderar la pérdida por clase, que empuja al modelo hacia las clases poco frecuentes.

### 5.2. Nivel 1 (6 clases): ¿cambia el ranking?

El enunciado pide repetir «vuestra mejor configuración» con el primer nivel y comprobar si cambia el ranking de las tres representaciones. Como la pregunta es sobre el ranking de las representaciones, se repite la mejor configuración de cada una de ellas. Se toma su mejor combinación de nivel 2 y se reentrena con la etiqueta de nivel 1, con los mismos hiperparámetros.

**El fine-tuning es la excepción, y es una decisión consciente.** No se reentrenó con seis clases, porque supondría otros 43 minutos de GPU. Su resultado de nivel 1 se obtiene sustituyendo cada predicción de nivel 2 por su área de nivel 1. Es una aproximación razonable, porque en los tres sistemas en los que se hicieron las dos cosas, agrupar y reentrenar dan resultados muy próximos (la última columna de la tabla aplica la misma sustitución a los demás sistemas). Aun así, no es un entrenamiento directo a nivel 1, y la cifra del fine-tuning debe leerse como tal.

![Nivel 1 frente a nivel 2](figures/level1_vs_level2.png)

| Representación | Sistema | Macro-F1 nivel 2 | **Macro-F1 nivel 1** (IC 95 %) | Nivel 1 a partir del nivel 2 |
|---|---|---:|---:|---:|
| RoBERTa con fine-tuning | Fine-tuning | 0,434 | **0,671** (0,651–0,689) | 0,671 |
| TF-IDF | SVM lineal | 0,399 | 0,649 (0,628–0,668) | 0,662 |
| Word2Vec (media TF-IDF) | Red | 0,321 | 0,582 (0,564–0,599) | 0,576 |
| RoBERTa congelado | Red | 0,297 | 0,569 (0,548–0,586) | 0,574 |

- **El ranking no cambia.** El orden es el mismo en los dos niveles, y TF-IDF sigue más de 6 puntos por delante de las representaciones densas fijas.
- **Con seis clases, la ventaja del fine-tuning sobre TF-IDF se diluye.** La diferencia baja a 0,022 frente a la SVM entrenada directamente con el nivel 1, y a 0,009 si las dos agrupan sus predicciones de nivel 2, que es la comparación con el mismo protocolo. Las dos quedan por debajo de la referencia práctica de §5.3, y los intervalos se solapan casi por completo. No se ha hecho una comparación pareada a nivel 1, así que no puede afirmarse que el fine-tuning sea mejor.
- **Entrenar directamente con la etiqueta de nivel 1 no ofrece una ventaja sistemática frente a agrupar las predicciones.** Las dos estrategias dan resultados próximos (diferencias de 0,013 como mucho, en uno y otro sentido), aunque no se han comparado con un test pareado. Agrupar las predicciones de nivel 2 basta para distinguir las seis áreas sin entrenar un modelo específico para ellas.
- **La macro-F1 sube entre 24 y 27 puntos** al pasar a nivel 1. Buena parte de los errores de nivel 2 se cometen entre disciplinas de la misma área, y desaparecen al agruparlas (§5.4).

### 5.3. Incertidumbre del test y significancia

**Intervalos de confianza.** Se generan 1.000 muestras *bootstrap* del test (4.800 proyectos extraídos con reemplazo) y se calcula la métrica en cada una. El intervalo al 95 % va del percentil 2,5 al 97,5. En cada muestra, la macro-F1 promedia las clases que aparecen en las etiquetas reales o en las predicciones de esa muestra, como hace scikit-learn por defecto, así que una clase con un solo proyecto en test puede no contar en algunas muestras. Con este tamaño de test, el semiancho típico del intervalo es de **±0,020 en macro-F1** y de ±1,4 puntos en accuracy.

**Comparaciones pareadas.** Dos sistemas evaluados sobre los mismos proyectos no son independientes, así que comparar sus intervalos por separado es demasiado conservador. Para cada sistema se calcula la diferencia de macro-F1 con el sistema de referencia **en cada una de las mismas muestras bootstrap**, y la diferencia se considera significativa si su intervalo al 95 % no contiene el cero. El semiancho típico de una diferencia pareada es de **±0,025**. Se usa como referencia práctica para interpretar las comparaciones que no tienen un contraste pareado propio, no como umbral de significación. Diferencias de macro-F1 menores de unos 0,025 entre dos sistemas no comparados directamente no se consideran concluyentes.

El sistema de referencia es el mejor **en validación** (el fine-tuning), elegido antes de mirar el test. Elegir como referencia el mejor en test sesgaría la comparación a su favor.

| Sistema | Diferencia de macro-F1 con el fine-tuning (IC 95 %) | ¿Significativa? |
|---|---:|:---:|
| TF-IDF + SVM lineal | −0,035 (−0,058 a −0,010) | Sí |
| TF-IDF + Regresión logística | −0,051 (−0,073 a −0,029) | Sí |
| TF-IDF + Red | −0,062 (−0,086 a −0,038) | Sí |
| Word2Vec (media TF-IDF) + Red | −0,114 (−0,142 a −0,092) | Sí |
| RoBERTa congelado + Regresión logística | −0,132 (−0,158 a −0,105) | Sí |
| RoBERTa congelado + Red | −0,137 (−0,165 a −0,114) | Sí |
| Clase mayoritaria | −0,429 (−0,456 a −0,406) | Sí |

Las 13 comparaciones están en `results/test_significance.csv`, y en todas el fine-tuning es significativamente mejor. Aplicando la referencia práctica a las conclusiones:

- **Fine-tuning frente a TF-IDF con SVM.** La ventaja es real pero modesta. El extremo del intervalo (−0,010) está cerca de cero y no se ha corregido por comparaciones múltiples, así que conviene leerla con prudencia.
- **Ajustar el Transformer frente a usarlo congelado.** La diferencia (0,137) es significativa y más de cinco veces la referencia práctica. Es la conclusión más sólida del trabajo.
- **TF-IDF frente a las representaciones densas fijas.** La diferencia (más de 0,05 con cualquier modelo) supera ampliamente la referencia práctica, aunque no se ha contrastado de forma pareada.
- **Dentro de las representaciones densas fijas y entre los modelos lineales de TF-IDF.** Las diferencias (0,024 como mucho entre las densas, 0,016 entre SVM y logística sobre TF-IDF) quedan por debajo de la referencia práctica, así que no se puede decir cuál es mejor. Estas comparaciones aplican la referencia, no un test pareado directo entre cada par de sistemas.

### 5.4. Análisis de errores

La matriz de confusión del sistema de referencia, normalizada por filas y con las clases agrupadas por su área de nivel 1, muestra que los errores se concentran en los bloques de la diagonal.

![Matriz de confusión](figures/confusion_matrix.png)

Las confusiones más frecuentes (`results/top_confusions.csv`) son pares de disciplinas que se solapan de forma natural. Destacan *basic medicine* y *clinical medicine* en los dos sentidos, *chemical sciences* con *physical sciences*, y *computer and information sciences* con *electrical engineering*. La más frecuente de todas, *biological sciences* predicha como *basic medicine* (43 proyectos), cruza de área pero no de tema, porque la frontera entre biología y biomedicina es difusa.

Para estudiar la relación de los errores con la jerarquía de disciplinas y con las etiquetas descartadas, cada error se clasifica de dos formas, que pueden solaparse.

| Errores del fine-tuning en test (2.147 de 4.800) | % de los errores |
|---|---:|
| La clase predicha es **hermana** de la real (misma área de nivel 1) | **36,0** |
| … lo que cabría esperar si el error se repartiera al azar entre las otras 38 clases | 16,4 |
| La clase predicha es **otra de las categorías que tenía el proyecto** (descartada al construir la etiqueta, §1.1) | **51,2** |
| Hermana o categoría del proyecto | 67,5 |

- **Los errores entre hermanas son más del doble de lo que daría el azar.** Es coherente con la similitud temática entre disciplinas de la misma área, aunque el modelo nunca ve la jerarquía.
- **Más de la mitad de los errores coinciden con otra categoría del proyecto.** En el 51,2 % de los errores el modelo predice una disciplina que el proyecto también tiene, pero que no fue la elegida como etiqueta. Respecto a la etiqueta de referencia siguen siendo errores, pero muestran el coste de reducir cada proyecto a una sola etiqueta. Si se diera por buena cualquiera de las categorías del proyecto, la accuracy pasaría de 0,553 a **0,782**. Esta cifra no sustituye a la evaluación principal, solo sirve para estimar cuánto del error se debe a las etiquetas descartadas.
- **El patrón es el mismo en todos los sistemas.** Los 13 tienen entre un 34 % y un 36 % de errores entre hermanas y entre un 41 % y un 54 % de errores en categorías del proyecto (`results/error_analysis.json`). TF-IDF con SVM llega incluso a una accuracy algo mayor que el fine-tuning (0,788) cuando se acepta cualquier categoría del proyecto. Sus errores se concentran todavía más en categorías del proyecto, aunque acierte menos la etiqueta elegida.

Este análisis confirma el coste de la simplificación anticipado en §1.1. Dos de cada tres proyectos pertenecen a más de una disciplina, y elegir una sola es en parte arbitrario. Una parte del margen de mejora no está en el modelo sino en la formulación del problema, por ejemplo tratándolo como clasificación multietiqueta.

## 6. Extensión: clasificación multietiqueta

### 6.1. Pregunta y motivación

Todo el proyecto básico parte de una simplificación. Cada proyecto se reduce a una sola disciplina de nivel 2, aunque dos de cada tres tienen varias (§1.1). El análisis de errores mostró el coste de esa decisión. El 51 % de los errores del mejor sistema consiste en predecir otra disciplina que el proyecto también tiene, y si se da por buena cualquiera de ellas la accuracy pasa de 0,553 a 0,782 (§5.4).

La extensión pregunta **cuánto rendimiento esconde la formulación de etiqueta única**. Para responderla, el problema se plantea como lo que realmente es, una clasificación multietiqueta en la que cada proyecto puede tener varias disciplinas, y se mide cuánto se gana. Se separan además dos efectos que suelen mezclarse, lo que se gana solo por **predecir** varias disciplinas y lo que se gana por **entrenar** con todas ellas.

### 6.2. Método

**Objetivo.** Cada proyecto se representa con un vector binario de 39 posiciones, con un 1 en cada una de sus disciplinas de nivel 2 que pertenece a las 39 clases del proyecto básico (de media 2,21 por proyecto). Se mantienen la misma partición y el mismo espacio de clases para que la comparación sea directa. Se excluye una disciplina adicional que solo aparece en 2 proyectos y nunca como etiqueta principal. Ningún proyecto se queda sin disciplinas, porque todos conservan al menos su etiqueta principal.

**Representación.** TF-IDF con la configuración ganadora del proyecto básico (`max_df` 0,25 y bigramas), ajustado solo con entrenamiento y sin volver a buscar sus parámetros. Así la representación queda fija y se estudia el efecto de cambiar la formulación, aunque los hiperparámetros de los clasificadores multietiqueta sí se eligen de nuevo en validación.

**Sistemas comparados.** Todos se evalúan contra el conjunto de disciplinas de cada proyecto dentro de las 39 clases.

| Sistema | Entrenamiento | Predicción |
|---|---|---|
| Etiqueta única (1 disciplina) | Solo la etiqueta principal (los modelos de §5) | La disciplina con mayor puntuación |
| Etiqueta única con umbral | Solo la etiqueta principal | Todas las disciplinas cuya puntuación supera un umbral |
| Multietiqueta con umbral | Todas las disciplinas del proyecto | Todas las disciplinas cuya puntuación supera un umbral |

Los sistemas de etiqueta única son la SVM sobre TF-IDF y el fine-tuning de §4. Los multietiqueta entrenan un clasificador binario independiente por disciplina (*one-vs-rest*), con SVM lineal o regresión logística. Cada clasificador decide "sí o no" para su disciplina, en lugar de repartir una probabilidad entre las 39 como hace la softmax. El umbral se aplica sobre puntuaciones de distinta escala según el modelo. En la SVM son los márgenes de decisión (`decision_function`), en la regresión logística las probabilidades de cada disciplina (`predict_proba`) y en el fine-tuning las probabilidades de la softmax. En los sistemas con umbral, si ninguna disciplina lo supera se predice la de mayor puntuación, porque todo proyecto tiene al menos una.

**Selección en validación.** El umbral es común a todas las disciplinas y se elige en validación, igual que los hiperparámetros, maximizando la macro-F1. Para la SVM se prueban márgenes de −1 a 1 en pasos de 0,02, y para las probabilidades valores de 0,01 a 0,95 en pasos de 0,01. Una disciplina se predice si su puntuación es mayor o igual que el umbral. La rejilla de los modelos multietiqueta cubre C y la ponderación por clase. En una primera prueba el óptimo de los dos modelos quedó en el valor más alto de C, así que la rejilla se amplió hasta que quedó dentro (SVM con C entre 0,3 y 10, logística entre 3 y 30, en total 14 configuraciones). La SVM alcanza una meseta entre C=3 y C=10.

**Métricas.** La principal sigue siendo la **macro-F1**, ahora como media de la F1 de cada disciplina, por coherencia con el resto del trabajo. Se añaden la **micro-F1**, que agrupa todas las decisiones proyecto-disciplina y por tanto la dominan las disciplinas frecuentes, la **F1 por proyecto** y la ***subset accuracy***, la proporción de proyectos cuyo conjunto se acierta exactamente. El test solo se usa para la evaluación final, con intervalos bootstrap de 1.000 remuestreos y diferencias pareadas, como en §5.3. A diferencia del bootstrap de etiqueta única, aquí la macro-F1 mantiene las 39 disciplinas en todas las remuestras. Se compara el mejor sistema en validación con cada uno de los demás y, para separar los dos efectos, cada modelo de etiqueta única con umbral con el mismo modelo prediciendo una sola disciplina.

![Elección del umbral en validación](figures/multilabel_threshold.png)

La figura muestra cómo cambian la macro-F1 y la micro-F1 de validación con el umbral. Los umbrales elegidos para la SVM son negativos (−0,42 en la multietiqueta). Cada clasificador binario ve muchos más ejemplos negativos que positivos, así que con la frontera por defecto (0) predice demasiado pocas disciplinas. En la SVM multietiqueta, la macro-F1 alcanza su máximo con un umbral más bajo que la micro-F1. Es coherente con que las disciplinas pequeñas, a las que la macro-F1 da el mismo peso que a las frecuentes, necesiten umbrales más permisivos para recuperar sus positivos, aunque la curva agregada no lo demuestra clase a clase. La logística es menos sensible a la elección del umbral que la SVM.

### 6.3. Resultados

| Sistema | Configuración | Umbral | Macro-F1 val. | **Macro-F1 test** (IC 95 %) | Micro-F1 | F1 por proyecto | *Subset accuracy* | Disciplinas predichas |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Multietiqueta, SVM | C=3 | −0,42 | 0,604 | **0,584** (0,565–0,598) | 0,670 | 0,671 | 0,210 | 2,59 |
| Multietiqueta, regresión logística | C=10, ponderada | 0,54 | 0,593 | 0,572 (0,553–0,586) | **0,671** | **0,673** | **0,261** | 2,10 |
| Etiqueta única, SVM con umbral | §4.4 | −0,72 | 0,526 | 0,489 (0,471–0,503) | 0,595 | 0,607 | 0,200 | 1,90 |
| Etiqueta única, fine-tuning con umbral | §4.3 | 0,06 | 0,497 | 0,473 (0,458–0,485) | 0,573 | 0,600 | 0,184 | 2,08 |
| Etiqueta única, fine-tuning (1 disciplina) | §4.3 | — | 0,443 | 0,416 (0,399–0,431) | 0,486 | 0,527 | 0,218 | 1 |
| Etiqueta única, SVM (1 disciplina) | §4.4 | — | 0,404 | 0,373 (0,360–0,383) | 0,490 | 0,532 | 0,221 | 1 |

Los proyectos del test tienen 2,22 disciplinas de media. La macro-F1 de los sistemas de una disciplina es menor que en §5 (0,373 frente a 0,399 para la SVM). Con el objetivo ampliado cambian los aciertos y errores de cada clase, así que estas cifras no son directamente comparables con las de §5.

| Comparación (a − b) | Macro-F1 (IC 95 %) | Micro-F1 (IC 95 %) | *Subset accuracy* (IC 95 %) |
|---|---:|---:|---:|
| SVM multietiqueta − SVM de etiqueta única (1 disciplina) | **+0,211** (0,193–0,227) | +0,180 (0,171–0,188) | −0,012 (−0,027–0,003) |
| SVM de etiqueta única con umbral − la misma con 1 disciplina | **+0,116** (0,099–0,131) | +0,105 (0,098–0,113) | −0,021 (−0,034 a −0,010) |
| SVM multietiqueta − SVM de etiqueta única con umbral | **+0,096** (0,077–0,114) | +0,075 (0,067–0,082) | +0,010 (−0,004–0,022) |
| SVM multietiqueta − fine-tuning con umbral | +0,112 (0,092–0,129) | +0,097 (0,089–0,105) | +0,025 (0,011–0,039) |
| SVM multietiqueta − fine-tuning (1 disciplina) | +0,168 (0,147–0,189) | +0,184 (0,175–0,193) | −0,008 (−0,023–0,007) |
| Fine-tuning con umbral − fine-tuning (1 disciplina) | +0,057 (0,046–0,069) | +0,087 (0,080–0,094) | −0,033 (−0,044 a −0,022) |
| SVM multietiqueta − regresión logística multietiqueta | +0,013 (0,005–0,021) | −0,001 (−0,006–0,004) | −0,051 (−0,062 a −0,041) |

Una diferencia es significativa cuando su intervalo no contiene el cero. Como en §5.3, no se corrige por comparaciones múltiples. Las tablas completas están en `results/multilabel_test.csv` y `results/multilabel_significance.csv`.

![F1 por disciplina](figures/multilabel_per_class.png)

![Número de disciplinas por proyecto](figures/multilabel_cardinality.png)

### 6.4. Discusión

- **La formulación de etiqueta única limita mucho el rendimiento medido.** Con la misma representación y la misma familia de modelos, la macro-F1 pasa de 0,373 a 0,584 (+0,211) cuando el problema se plantea como multietiqueta. Algo más de la mitad de la mejora se obtiene solo por dejar que el modelo de etiqueta única prediga varias disciplinas con un umbral (+0,116). El resto corresponde a entrenar con todas las disciplinas, con hiperparámetros y ponderación elegidos de nuevo en validación (+0,096). Las dos partes son significativas en comparaciones pareadas directas (las cifras redondeadas no suman exactamente 0,211).
- **En los sistemas estudiados, la formulación pesa más que el modelo.** La SVM multietiqueta sobre TF-IDF supera en 0,112 al fine-tuning de etiqueta única, incluso cuando este también predice varias disciplinas con umbral. Adaptar el objetivo de entrenamiento a la naturaleza multietiqueta de los datos aporta una mejora considerable incluso con un modelo clásico. No se ha entrenado un Transformer multietiqueta, así que no puede decirse cuánto ganaría el fine-tuning con la misma formulación.
- **Mejoran 38 de las 39 disciplinas** respecto a la SVM de etiqueta única que predice una sola. Las mayores ganancias están en disciplinas que casi nunca son la etiqueta principal pero acompañan a muchas otras, como *agricultural biotechnology* (de 0,05 a 0,58), *other humanities* (de 0,06 a 0,56) o *health sciences* (de 0,29 a 0,65). Con etiqueta única el modelo apenas aprendía a reconocerlas, probablemente porque en entrenamiento casi siempre aparecían como "otra clase". La única que no mejora es *veterinary sciences*, con solo 4 proyectos en test.
- **Macro-F1 y conjunto exacto.** Las dos variantes multietiqueta ilustran el compromiso entre métricas. La SVM, elegida por macro-F1, predice más disciplinas de las reales (2,59 frente a 2,22), y su *subset accuracy* (0,210) no es significativamente distinta de la de predecir una sola disciplina. La logística ponderada predice un número de disciplinas más cercano al real (2,10) y acierta el conjunto exacto en el 26 % de los proyectos, 0,051 más que la SVM (significativo). En micro-F1 no hay diferencia significativa entre ambas, y en macro-F1 la SVM es 0,013 mejor. La elección depende del uso. La SVM es preferible si se prioriza la macro-F1, aunque su ventaja es pequeña, y la logística si importa acertar el conjunto completo de cada proyecto.
- **Coherencia con §5.4.** La disciplina más probable del modelo de etiqueta única está entre las del proyecto en el 78,8 % de los casos (SVM) y el 78,2 % (fine-tuning), las mismas cifras del análisis de errores. El modelo de etiqueta única ya "sabía" más de lo que su accuracy reflejaba, y la extensión lo hace aflorar.

**Limitaciones.** El umbral es el mismo para todas las disciplinas. Uno por disciplina podría mejorar algunas, aunque con riesgo de sobreajuste en las que tienen pocos ejemplos de validación. Los clasificadores *one-vs-rest* son independientes y no aprovechan que ciertas disciplinas suelen aparecer juntas, algo que métodos como las cadenas de clasificadores sí modelan. La extensión se limita a TF-IDF. Una ampliación natural sería un fine-tuning multietiqueta de RoBERTa, con una salida sigmoide por disciplina y pérdida de entropía cruzada binaria, para comprobar si la ventaja del fine-tuning en §5 se mantiene con esta formulación. Se mantienen las 39 clases del proyecto básico, así que la disciplina excluida no se modela. Por último, las disciplinas secundarias heredan el posible sesgo del etiquetado automático (§7.2).

## 7. Conclusiones y limitaciones

### 7.1. Conclusiones

**¿Qué representación funciona mejor?** Entre las representaciones fijas, TF-IDF, con más de 0,05 de macro-F1 sobre Word2Vec y RoBERTa congelado con cualquier modelo (§5.1), una diferencia que supera con holgura la referencia práctica de §5.3. Una posible explicación es que la disciplina de un proyecto se reconoce sobre todo por unos pocos términos técnicos muy específicos, que TF-IDF conserva como dimensiones propias y que Word2Vec y RoBERTa congelado promedian con cientos de palabras. Que RoBERTa congelado no supere a un Word2Vec entrenado con el propio corpus indica que un modelo preentrenado de uso general, sin adaptar, no aporta por sí solo una representación mejor para este problema.

**¿Qué modelo funciona mejor?** Con TF-IDF, los modelos lineales son la mejor opción. La SVM queda por delante de la regresión logística, pero la diferencia (0,016) está por debajo de la referencia práctica de §5.3 y no se ha contrastado con un test pareado entre ambas. La red en PyTorch sobreajusta y queda por debajo (§4.2). Con los vectores densos la red mejoraba a los modelos lineales en validación, pero en test la ventaja queda por debajo de esa referencia. La ponderación por clase es la decisión de modelado que más influye con TF-IDF (§4.4).

**¿Compensa el fine-tuning?** En la clasificación de etiqueta única es el mejor sistema en validación y en test (macro-F1 0,458 y 0,434), y supera a todos los demás en las comparaciones pareadas individuales, sin corrección por comparaciones múltiples. Frente a TF-IDF con SVM la diferencia es significativa pero modesta (+0,035, con un intervalo de 0,010 a 0,058) y cuesta 43 minutos de GPU frente a unos segundos de CPU. La conclusión más sólida del trabajo es otra. Frente a la mejor combinación con RoBERTa congelado según validación (la red, 0,297 en test), ajustar los pesos del Transformer mejora 0,137, más de cinco veces la referencia práctica. En los sistemas evaluados, adaptar RoBERTa a la tarea aporta una ventaja clara frente a usar sus representaciones congeladas.

**¿Cambia el ranking en el nivel 1?** No. El orden de las representaciones es el mismo con 6 clases que con 39 (§5.2). Lo que cambia es la distancia entre los dos mejores sistemas. A nivel 1 la ventaja del fine-tuning sobre TF-IDF queda por debajo de la referencia práctica, posiblemente porque para distinguir seis grandes áreas bastan los términos técnicos que TF-IDF ya captura. Agrupar las predicciones de un modelo de nivel 2 da resultados muy próximos a entrenar directamente con la etiqueta de nivel 1 (diferencias de 0,013 como mucho).

**¿Dónde fallan los modelos?** En el fine-tuning, los errores entre disciplinas hermanas son más frecuentes de lo esperado si se repartieran al azar entre las demás clases (36 % frente a 16 %), y el 51 % de los errores coincide con otra categoría del proyecto. El patrón es el mismo en los 13 sistemas (§5.4). Una parte importante del error medido está asociada a la simplificación de quedarse con una sola etiqueta, aunque no todos esos errores pueden atribuirse a ella.

**¿Qué aporta la formulación multietiqueta?** La extensión (§6) muestra que buena parte de las limitaciones del proyecto básico viene de reducir cada proyecto a una sola disciplina. Evaluadas todas contra el conjunto de disciplinas de cada proyecto, la SVM sobre TF-IDF pasa de 0,373 de macro-F1 prediciendo una disciplina a 0,489 si se le deja predecir varias con un umbral, y a 0,584 si además se entrena con todas las disciplinas y se eligen de nuevo sus hiperparámetros en validación. La SVM multietiqueta supera también al fine-tuning de etiqueta única, incluso cuando este predice varias disciplinas. Adaptar la formulación a la naturaleza de los datos importa tanto como elegir bien la representación y el modelo.

En la práctica, para clasificar cada proyecto en una sola disciplina, TF-IDF con una SVM lineal ponderada es una solución muy competitiva, rápida y fácil de interpretar, y el fine-tuning da el mayor rendimiento observado si se dispone de GPU. Si el objetivo es identificar todas las disciplinas de un proyecto, la formulación multietiqueta es más adecuada. En ese caso la SVM obtiene la mayor macro-F1 y la regresión logística acierta más conjuntos completos.

### 7.2. Limitaciones

- **Simplificación a una etiqueta única.** El proyecto básico representa cada proyecto con una sola disciplina de nivel 2, la primera categoría de su lista que tiene un ancestro de nivel 2, aunque dos de cada tres tienen varias (§1.1). Sus métricas miden el acuerdo con esa elección, no necesariamente con el conjunto de disciplinas del proyecto. La extensión de §6 aborda esta limitación y cuantifica su efecto, manteniendo las 39 clases del proyecto básico.
- **El etiquetado puede estar sesgado hacia el propio texto.** Según el enunciado, parte de los términos EuroSciVoc se sugirieron con herramientas automáticas, y la propia taxonomía se construyó con un proceso semiautomático a partir del contenido de CORDIS. Las etiquetas pueden por tanto no ser del todo independientes del texto que usan los modelos. El diseño experimental no permite cuantificar este posible sesgo, y las métricas obtenidas tampoco permiten descartarlo.
- **Una sola partición y una sola semilla.** Los intervalos de confianza recogen la incertidumbre por la muestra de test, pero no la variabilidad que introducirían otras particiones, semillas o ejecuciones del entrenamiento. En particular, no se ha medido cuánto cambiaría el fine-tuning con otra semilla.
- **Búsqueda de hiperparámetros limitada.** Las rejillas se ampliaron cuando el óptimo quedó en un extremo, pero son rejillas pequeñas. El fine-tuning no se ajustó (tasa de aprendizaje y tamaño de lote fijos) y se paró en 6 épocas por coste, aunque la macro-F1 de validación seguía subiendo (§4.3).
- **El fine-tuning no se reentrenó a nivel 1.** Su resultado de nivel 1 sale de agrupar sus predicciones de nivel 2 (§5.2). En los demás sistemas las dos estrategias dan resultados muy próximos, pero no se ha comprobado con el fine-tuning.
- **Los modelos finales se entrenan solo con la partición de entrenamiento.** La validación se reservó para elegir configuraciones y para la parada temprana, con el mismo protocolo en todos los sistemas, así que esos datos no se usan para ajustar los modelos finales.
- **Clases con muy pocos ejemplos.** Tres clases tienen entre 1 y 6 proyectos en test, así que su F1 es muy inestable y la macro-F1 es sensible a uno o dos aciertos (§5.1).
- **Sin corrección por comparaciones múltiples.** El proyecto básico hace 13 comparaciones con el sistema de referencia (incluida la clase mayoritaria) y la extensión 7 pares en cuatro métricas. Las diferencias más ajustadas deben leerse con prudencia (§5.3, §6.3).
- **Alternativas no exploradas en las representaciones.** Para los vectores densos solo se probó la media (simple o ponderada por TF-IDF). Otras opciones, como el vector del token inicial o modelos entrenados específicamente para representar frases, podrían cambiar la comparación.
- **Posible recorte de los resúmenes en origen.** La acumulación de longitudes cerca de los 2.000 caracteres (§2.4) sugiere un límite del campo. Si es así, parte del texto original no está disponible para ningún modelo, pero sin los textos completos no puede cuantificarse.

## 8. Autoría y fuentes externas

### 8.1. Autoría

Proyecto realizado en solitario por Daniel Bahrami, con conocimiento del profesor de la asignatura.

### 8.2. Datos, modelos y bibliotecas

- **Datos.** Proyectos H2020 publicados como datos abiertos por CORDIS (<https://cordis.europa.eu/projects>), en la versión proporcionada con el enunciado (`projects.xlsx`, `SciVocCodes.xlsx`). La jerarquía de categorías es la taxonomía EuroSciVoc, el Vocabulario Europeo de Ciencia, gestionada por la Oficina de Publicaciones de la UE (<https://op.europa.eu/web/eu-vocabularies/euroscivoc>).
- **Modelos preentrenados.** `roberta-base` (<https://huggingface.co/FacebookAI/roberta-base>), de Liu et al. (2019), *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (<https://arxiv.org/abs/1907.11692>). Para la lematización, el modelo `en_core_web_sm` de spaCy (<https://spacy.io/models/en#en_core_web_sm>).
- **Bibliotecas.** Entre otras, numpy, pandas, scikit-learn, scipy, spaCy, gensim, PyTorch, Hugging Face Transformers, joblib, matplotlib, seaborn y wordcloud. Las versiones de las dependencias principales están fijadas en `requirements.txt`. joblib se instala como dependencia de scikit-learn, y el modelo `en_core_web_sm` de spaCy se descarga aparte.
- **Código de partida.** El preprocesamiento con spaCy, los parámetros iniciales de `TfidfVectorizer` y el cálculo del vector medio de Word2Vec parten de los ejemplos del Apéndice A del enunciado, adaptados en `src/cordis/preprocess.py` y `src/cordis/features.py`. El resto del código se desarrolló para este proyecto, con el apoyo de IA descrito en §8.3.

### 8.3. Uso de herramientas de inteligencia artificial

#### 8.3.1. Herramientas utilizadas y finalidad

Durante el desarrollo del proyecto he utilizado herramientas de IA, principalmente Claude y ChatGPT, como apoyo para comprender el enunciado, organizar la estructura del proyecto y valorar las distintas alternativas de representación del texto y modelado. Su uso también ha incluido la revisión de código y la resolución de errores durante las ejecuciones, la interpretación de los resultados experimentales y la preparación de pruebas.

Asimismo, estas herramientas me han ayudado a elaborar y revisar la documentación del proyecto, contrastando las explicaciones metodológicas y las conclusiones con el código y los resultados obtenidos.

En la fase final, el código se revisó con Claude Code y Codex, ambos en modo de solo lectura, sin permiso para modificar el repositorio. Las dos herramientas analizaron el proyecto de forma independiente en dos pasadas, una para detectar posibles errores, fugas de información e incoherencias entre el código, los resultados y esta memoria, y otra para revisar los comentarios y la documentación del código. Sus propuestas se consolidaron y revisé cada una antes de decidir cuáles se aplicaban.

#### 8.3.2. Ejemplos de consultas realizadas

A continuación, se recogen dos ejemplos representativos, resumidos a partir de las consultas realizadas durante el desarrollo del proyecto.

**Ejemplo 1. Construcción de la variable objetivo**

- Consulta: «El enunciado indica que aproximadamente el 90,31 % de los proyectos tiene una etiqueta válida de nivel 2, pero el script obtiene un 90,40 %. ¿A qué puede deberse esta diferencia?»
- Respuesta resumida de la IA: «Revisa los proyectos cuyo primer término EuroSciVoc corresponde a una categoría de nivel 1. La diferencia puede deberse a que el script busca el primer término que permite obtener una categoría válida de nivel 2, en lugar de considerar únicamente el primer término de la lista. Implementa ambas reglas y compara sus resultados».

**Ejemplo 2. Interpretación de los resultados experimentales**

- Consulta: «La SVM sobre TF-IDF obtiene una macro-F1 de 0,399 y el fine-tuning de RoBERTa de 0,434. ¿Podemos afirmar que el segundo modelo es significativamente mejor?»
- Respuesta resumida de la IA: «La diferencia entre las métricas no es suficiente por sí sola para determinar su significación estadística. Comprueba el intervalo de confianza de la diferencia mediante bootstrap pareado. Si el intervalo no contiene el cero, existe evidencia de una diferencia estadísticamente significativa en esa comparación, aunque también debe valorarse su relevancia práctica y el coste computacional adicional».

#### 8.3.3. Proceso de revisión y validación

Las respuestas y propuestas de las herramientas de IA se utilizaron como apoyo y se contrastaron con el código, el enunciado y las ejecuciones reales. Cuando se detectaba una discrepancia o un resultado inesperado, se revisaba la implementación, se analizaba su posible origen y se realizaban las comprobaciones necesarias.

La documentación también se sometió a un proceso de revisión, contrastando las cifras y las conclusiones con los ficheros de resultados generados durante los experimentos.

Tras aplicar los cambios de la revisión final, se volvió a ejecutar el pipeline completo siguiendo la tabla de Reproducibilidad. El fine-tuning no se volvió a entrenar, se reutilizaron sus probabilidades guardadas. Se reprodujeron las cifras del conjunto de datos y los resultados de test, y se mantuvieron las configuraciones seleccionadas. Las únicas diferencias fueron los tiempos de ejecución y pequeñas variaciones en las métricas de validación de algunas redes sobre TF-IDF (hasta 0,0033 en macro-F1), que no cambiaron ninguna configuración seleccionada ni conclusión.

De esta manera, la IA sirvió como herramienta de apoyo en la comprensión del problema, la experimentación y la documentación del proyecto, mientras que la revisión de las propuestas, la comprobación de los resultados y la gestión del repositorio quedaron bajo mi responsabilidad.

---

## Reproducibilidad

```bash
python -m venv .venv            # Python 3.12
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
# Opcional, con GPU NVIDIA (pasos 5, 7 y 8), antes del resto:
# pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install -e .
```

Los datos **no** están en el repositorio. Copia `projects.xlsx` y `SciVocCodes.xlsx`
en `data/raw/` (o define la variable de entorno `CORDIS_DATA_DIR` con su ruta).

Sin GPU, los pasos 5, 7 y 8 se ejecutan en CPU, aunque tardan considerablemente más.

| Paso | Script | Qué hace | Salida principal | Tiempo* |
|---|---|---|---|---:|
| 0 | `python scripts/00_check_env.py` | Comprueba versiones, GPU y datos | — | segundos |
| 1 | `python scripts/01_prepare_data.py` | Etiqueta de nivel 2 y 1, partición | `data/processed/dataset.parquet`, `results/labels_*`, `results/split_sizes.csv`, `results/prepare_summary.json` | breve |
| 2 | `python scripts/02_eda.py` | Análisis exploratorio | `figures/eda_*.png`, `results/eda_*` | breve |
| 3 | `python scripts/03_preprocess.py --n-process 8` | Lematización con spaCy | `data/processed/tokens.parquet` | 2 min |
| 4 | `python scripts/04_representations.py` | TF-IDF y Word2Vec (solo train) | `data/processed/w2v*` | 3 min |
| 5 | `python scripts/05_contextual_embeddings.py` | RoBERTa congelado | `data/processed/emb_roberta-base.npy` | 2 min (GPU) |
| 6 | `python scripts/06_select_sklearn.py --n-jobs 12` | Búsqueda de hiperparámetros de scikit-learn | `results/sklearn_*` | 17 min |
| 7 | `python scripts/07_train_mlp.py` | Búsqueda de la red en PyTorch | `results/mlp_*`, `figures/mlp_learning_curves.png` | 9 min (GPU) |
| 8 | `python scripts/08_finetune.py --epochs 6` | Fine-tuning de roberta-base | `data/processed/finetune_probs_{val,test}.npy`, `results/finetune_*` | 43 min (GPU) |
| 9 | `python scripts/09_evaluate.py` | Evaluación en test, nivel 1 y errores | `results/test_*`, `results/level1_results.csv`, `results/error_analysis.json`, 4 figuras | 5 min |
| 10 | `python scripts/10_multilabel.py` | Extensión multietiqueta (14 configuraciones *one-vs-rest* sobre TF-IDF) | `results/multilabel_*`, `figures/multilabel_*.png` | 2 min |

\* Tiempos aproximados de la ejecución original, en un portátil con 16 hilos de CPU y una GPU RTX 5050 de 8 GB. Pueden variar entre ejecuciones y entornos.

Los scripts de búsqueda contienen las rejillas de la segunda ronda (§4.4). Los resultados de la primera ronda se conservan en los ficheros con sufijo `_ronda1`, y la primera ronda del fine-tuning se hizo con `--epochs 4`.

Estructura del repositorio:

```
src/cordis/      código reutilizable (config, datos, features, modelos, redes, fine-tuning, evaluación, multietiqueta)
scripts/         pasos del pipeline, numerados en orden de ejecución
figures/         figuras que se enlazan en este README
results/         tablas de resultados (csv/json)
data/            datos locales (ignorados por git)
```
