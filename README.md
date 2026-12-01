# Análisis temático de proyectos H2020 (CORDIS)

**Tratamiento de Datos — Máster en Ingeniería de Telecomunicación, UC3M (2026/27)**

Autor: Daniel Bahrami

> Este README es el **informe del proyecto** (no una guía de instalación). Las
> instrucciones para reproducir los experimentos están al final, en
> [Reproducibilidad](#reproducibilidad).

<!--
REGLAS DE REDACCIÓN (borrar este bloque antes de entregar)
- Lo que se evalúa es la corrección metodológica y la discusión crítica, NO la accuracy.
- Toda afirmación del análisis debe apoyarse en una figura o tabla incluida AQUÍ
  (no solo en los notebooks): ![](figures/xxx.png) o tabla markdown.
- El lector debe saber qué se ejecutó realmente: decisiones, hiperparámetros probados,
  rango de búsqueda, valor elegido y por qué.
- Cada decisión, con su justificación ("hicimos X porque Y").
- Un resultado negativo bien explicado es válido.
- No interpretar diferencias menores que la incertidumbre del test (§5.3).
- Citar todo código o material externo (§8).
-->

---

## 1. Problema y conjunto de datos

[CORDIS](https://cordis.europa.eu/) es el repositorio público de la Comisión Europea con la información
de los proyectos de investigación que financia. Trabajamos con los proyectos del programa
**Horizonte 2020** (H2020, 2014–2020): `projects.xlsx` contiene **35.378 proyectos y 19 variables**
(identificador, acrónimo, título, resumen, fechas, coste, contribución de la UE, convocatoria,
esquema de financiación, países participantes, publicaciones, patentes y códigos temáticos).

Cada proyecto lleva asociada una lista de términos de **EuroSciVoc**, la taxonomía de disciplinas
científicas de la Oficina de Publicaciones de la UE. Es una jerarquía de hasta siete niveles cuyas
raíces son los grandes campos de la OCDE (ciencias naturales, ingeniería, medicina, agricultura,
ciencias sociales y humanidades). `SciVocCodes.xlsx` describe los 1.013 nodos que aparecen en el
conjunto de datos, con su camino completo desde la raíz.

**Objetivo:** clasificar cada proyecto en su disciplina de **nivel 2** de EuroSciVoc a partir
únicamente del texto de su resumen (problema multiclase), comparando representaciones del texto
y modelos, y repetir el análisis con las 6 áreas de **nivel 1**.

### 1.1. Construcción de la variable objetivo

Un proyecto tiene en general varios términos EuroSciVoc, de distintos niveles. Siguiendo la
Sección 3 del enunciado:

1. Cada término se sustituye por su **ancestro de nivel 2**, recorriendo su camino en la jerarquía.
   Los términos de nivel 1 no tienen ancestro de nivel 2 y se descartan.
2. La etiqueta del proyecto es la del **primer término** de su lista que produce un nivel 2 válido;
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
pueda extraerse un objetivo válido»); el script admite las dos reglas
(`--rule first_valid | first_code`) y la diferencia (0,1 %) no altera ninguna conclusión.

**Coste de la simplificación.** Asignar una sola etiqueta a cada proyecto es una decisión
arbitraria, y los datos lo confirman:

| Comprobación | Valor |
|---|---:|
| Proyectos con una única categoría de nivel 2 | 32,2 % |
| Proyectos con una única categoría de nivel 1 | 47,2 % |
| Etiquetas que cambiarían con la regla «categoría de nivel 2 más frecuente» | 12,1 % |

Es decir, dos de cada tres proyectos pertenecen legítimamente a más de una disciplina de nivel 2, y
el modelo puede «equivocarse» prediciendo una categoría que el proyecto también tiene (§5.4). Esto
impone un **techo** a cualquier métrica de clasificación de etiqueta única. Además, como advierte el
enunciado, parte de los términos EuroSciVoc se sugirieron con herramientas automáticas de
procesamiento del lenguaje sobre los propios textos, por lo que la etiqueta tiene ruido (§2.4).

Todas las categorías de nivel 2 y nivel 1 de cada proyecto se conservan en `all_l2` / `all_l1`, que no
se usan para entrenar, sino para el análisis de errores.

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
- **Sin fuga por duplicados**: hay 25 resúmenes idénticos con distinto identificador (proyectos
  reenviados). La partición se hace sobre textos únicos, así que un mismo resumen nunca está a la
  vez en entrenamiento y en test.
- Todo lo que se *aprende* de los datos (vocabulario e IDF, Word2Vec, escaladores, hiperparámetros)
  se ajusta solo con entrenamiento y validación. El test se usa una única vez, al final.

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
truncada; las contamos con una expresión regular en lugar de interpretarlas como lista de Python.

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

Solo el 32,2 % de los proyectos tiene una única categoría de nivel 2; el 31,8 % tiene dos y el 36 %
restante tres o más. Es la cuantificación directa del coste de la simplificación de §1.1.

### 2.4. Longitud y calidad de los resúmenes

![Longitud de los resúmenes](figures/eda_summary_length.png)

- La mediana es de **276 palabras** (1.960 caracteres). La distribución está cortada en
  **≈2.000 caracteres**: el 27 % de los resúmenes llega a ese tope y solo el 1,3 % lo supera. Es casi
  con seguridad un límite de longitud del campo en CORDIS, no una propiedad del texto.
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
grande de documentos (`max_df`) o usar una lista de *stopwords* del dominio en el preprocesamiento
para TF-IDF (§3.1). Con `min_df = 5`, el vocabulario de entrenamiento tiene 21.434 términos.

En cambio, los términos con mayor TF-IDF medio en cada área frente al resto
(`results/eda_terms_by_l1.csv`) son muy característicos, lo que indica que el texto contiene
información suficiente para clasificar:

| Área (nivel 1) | Términos más característicos (train) |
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
`results/eda_examples.md` hay un ejemplo de resumen por área.

## 3. Representaciones del texto

### 3.1. Preprocesamiento
<!-- Pipeline exacto: tokenización, minúsculas, stopwords, lematización (spaCy) o stemming,
     filtrado por longitud, min_df / max_df. Ejemplo de un resumen antes y después.
     Tamaño del vocabulario resultante. -->

### 3.2. TF-IDF
<!-- Parámetros (min_df, max_df, ngram_range, sublinear_tf), |V|, dispersión de la matriz.
     Ajustado solo con train. -->

### 3.3. Word2Vec
<!-- ¿Entrenado con el corpus (solo train) o preentrenado? Parámetros.
     Tratamiento de OOV y % de documentos sin ningún token utilizable.
     Agregación (media / media ponderada TF-IDF). StandardScaler. -->

### 3.4. Embeddings contextuales (Transformer congelado)
<!-- Modelo usado (p. ej. bert-base / roberta-base), texto SIN preprocesar.
     Cómo se pasa de tokens a un vector por documento ([CLS] vs mean pooling).
     % de resúmenes que superan 512 tokens y qué se hace (truncado / ventanas). -->

## 4. Modelos y protocolo experimental

### 4.1. Scikit-learn
### 4.2. Red neuronal en PyTorch
<!-- Arquitectura, función de pérdida (¿ponderada por clase?), optimizador, early stopping
     sobre validación, curvas de aprendizaje (figura). -->
### 4.3. Fine-tuning de un Transformer (Hugging Face)
<!-- Modelo, épocas, lr, batch, longitud máxima, hardware (Colab GPU), tiempo.
     Diferencia con §3.4: aquí se actualizan los pesos. -->
### 4.4. Selección de hiperparámetros
<!-- Tabla por modelo: hiperparámetros, rango explorado, valor elegido.
     Criterio de selección (macro-F1 en validación). El test solo se usa al final. -->

## 5. Resultados

### 5.1. Comparativa representaciones × modelos (nivel 2)
<!-- Tabla: accuracy, macro-F1, weighted-F1 (+ IC) para cada combinación y para el baseline.
     Justificar las métricas (desbalance → macro-F1). Desglose por clase (tabla/figura). -->
### 5.2. Nivel 1 (6 clases): ¿cambia el ranking?
### 5.3. Incertidumbre del test y significancia
<!-- Cuánto debe valer una diferencia para ser significativa (p. ej. bootstrap sobre test,
     IC 95 % ≈ ±1,4 pp en accuracy con n=4.800) y aplicar ese criterio a las conclusiones. -->
### 5.4. Análisis de errores
<!-- Matriz de confusión de la mejor configuración (figura).
     ¿Confusiones entre hermanas (mismo nivel 1) o entre categorías no relacionadas? (cifra)
     % de errores en los que la clase predicha es una de las categorías descartadas del
     proyecto (all_l2) → ambigüedad de la etiqueta vs. fallo real del modelo. -->

## 6. Extensión

<!-- Pregunta, motivación (originalidad), método, resultados con figuras/tablas y discusión. -->

## 7. Conclusiones y limitaciones

<!-- Respuesta a las preguntas del enunciado, limitaciones conocidas (etiqueta arbitraria,
     techo, sesgo del etiquetado automático, recursos de cómputo, ...). -->

## 8. Autoría y fuentes externas

<!-- Código, modelos preentrenados, tutoriales o material externo utilizado, con referencia. -->

---

## Reproducibilidad

```bash
python -m venv .venv            # Python 3.12
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install -e .
```

Los datos **no** están en el repositorio. Copia `projects.xlsx` y `SciVocCodes.xlsx`
en `data/raw/` (o define la variable de entorno `CORDIS_DATA_DIR` con su ruta).

| Paso | Script | Salida |
|---|---|---|
| 0 | `python scripts/00_check_env.py` | comprueba entorno y datos |
| 1 | `python scripts/01_prepare_data.py` | `data/processed/dataset.parquet` |
| 2 | `python scripts/02_eda.py` | `figures/eda_*.png`, `results/eda_*` |

Estructura del repositorio:

```
src/cordis/      código reutilizable (config, datos, features, modelos, evaluación)
scripts/         pasos del pipeline, numerados en orden de ejecución
notebooks/       análisis exploratorio y figuras
colab/           notebook de fine-tuning (GPU de Google Colab)
figures/         figuras que se enlazan en este README
results/         tablas de resultados (csv/json)
data/            datos locales (ignorados por git)
```
