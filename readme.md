# Nubbix Assist

Asistente de conocimiento interno para empleados de Nubbix. Responde preguntas sobre tres documentos
(`hr_policies.md`, `it_manual.md`, `finance_processes.md`) con **búsqueda híbrida** (vectorial + BM25 + RRF)
y **respuestas con citas** en un contrato JSON. El proyecto compara dos estrategias de chunking con un
golden dataset y mide el retrieval y la generación por separado.

> Los puntos marcados con **[COMPLETAR]** dependen de datos que solo tenés vos. Revisalos antes de entregar.

## Contenido

1. [Cómo correrlo](#cómo-correrlo)
2. [Arquitectura](#arquitectura)
3. [Golden dataset](#golden-dataset)
4. [Evals: qué se mide y cómo](#evals-qué-se-mide-y-cómo)
5. [Resultados de retrieval](#resultados-de-retrieval)
6. [Comparación de chunking y decisión](#comparación-de-chunking-y-decisión)
7. [Resultados de generación](#resultados-de-generación)
8. [El juez LLM: un defecto encontrado y corregido](#el-juez-llm-un-defecto-encontrado-y-corregido)
9. [Rechazo honesto (bonus)](#rechazo-honesto-bonus)
10. [Limitaciones](#limitaciones)
11. [Uso de IA en el proyecto](#uso-de-ia-en-el-proyecto)

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # completar OPENAI_API_KEY y LLM_MODEL

python -m ingest.ingest --strategy seccion              # indexa en la colección nubbix_seccion
python -m ingest.ingest --strategy fijo                 # indexa en la colección nubbix_fijo

python -m src.cli "¿Hasta qué día del mes puedo cargar una rendición de gastos?"
python -m src.retriever "ExpenseHub" --strategy seccion # imprime vector, léxico e híbrido

python -m evals.validate_dataset                        # la evidencia existe en el corpus
python -m evals.runner --retrieval-only --modes vector lexical hybrid
python -m evals.runner --strategies seccion fijo --modes hybrid
```

Modelos usados en las corridas de generación: `LLM_MODEL=gpt-6-luna`, y el mismo modelo como juez
(`JUDGE_MODEL` sin definir; el JSON de resultados registra `modelo` y `juez`).
Embeddings: OpenAI, 1536 dimensiones. **[COMPLETAR: nombre exacto del modelo de embeddings]**

## Arquitectura

```
data/corpus/*.md ──► ingest/chunking.py ──► embeddings ──► Chroma (una colección por estrategia)
                                                              │
pregunta ──► src/retriever.py ──► vectorial (top-20) ─┐
                                 BM25 en memoria      ├─► RRF (k=60) ──► top_k chunks
                                                      ┘
top_k chunks ──► src/generator.py (prompt en prompts/generation.yaml) ──► JSON
{user_question, system_answer, chunks_related}
```

**Chunking** (`ingest/chunking.py`), dos estrategias sobre el mismo corpus:

- `seccion`: un chunk por encabezado `##`, con la ruta "Título > Sección" antepuesta. Tope de 350 tokens
  (nunca se activó: el chunk más largo tiene 168).
- `fijo`: ventanas de 100 tokens con overlap de 25, sin considerar la estructura del documento.

**Búsqueda híbrida** (`src/retriever.py`, `src/lexical.py`):

- Vectorial: Chroma con coseno, top-20 candidatos.
- Léxica: BM25 (k1=1.5, b=0.75) en memoria sobre los mismos chunks. Tokeniza en minúsculas, sin tildes,
  sin stopwords y con plural simple. **No hay stemming real** (ver Limitaciones).
- Fusión: RRF con k=60, usando solo posiciones, porque el coseno y el puntaje de BM25 no son comparables.
  Cada resultado trae `vector_rank` y `lexical_rank`.
- `retrieve(question, strategy, top_k, mode)` acepta `vector`, `lexical` o `hybrid`, para medir los tres.
- `score` en modo híbrido es el valor RRF (~0.03): no es una similitud interpretable.

**Generación con citas** (`src/generator.py`, `prompts/generation.yaml`):

- Retrieval y generación son funciones independientes, para evaluar cada etapa por separado.
- El prompt vive en YAML versionado, con `temperature: 0`.
- `chunks_related` incluye solo los chunks que la respuesta cita **y** que existen en el contexto: una cita
  inventada se descarta, así nunca se certifica una fuente falsa.
- Frase fija de abstención: "No encontré esa información en la documentación de Nubbix.", detectable con
  `is_refusal()` sin necesitar un juez.

## Golden dataset

`evals/dataset.jsonl`: 30 preguntas, 26 con respuesta en el corpus y 4 fuera de la base. 35 piezas de evidencia.

| Tipo | Cantidad | Para qué |
|---|---|---|
| directa | 5 | control |
| sinonimos | 7 | la pregunta no repite las palabras del documento |
| codigo | 2 | términos exactos (`ExpenseHub`, `#people-avisos`) |
| hard_negative | 8 | existe una regla parecida que compite (matrimonio vs nacimiento, 90 días de contraseñas vs backups) |
| cruza_docs | 4 | necesitan chunks de dos documentos (notebook robada, VPN + cena, home office + bono) |
| fuera_de_base | 4 | rechazo honesto, con vocabulario que sí existe en el corpus |

**Etiquetado por evidencia textual, no por `chunk_id`.** Cada pregunta guarda frases copiadas del documento,
y un chunk "acierta" si contiene la pieza completa. Así la misma etiqueta sirve para las dos estrategias, y si
`fijo` parte una regla entre dos chunks, eso cuenta como una falla real. Algunas piezas aceptan alternativas
textuales (el crédito de capacitación aparece en HR y en Finance).

`python -m evals.validate_dataset` comprueba que toda la evidencia existe en el corpus y cuenta las piezas
partidas por estrategia:

| Estrategia | Chunks | Piezas de evidencia partidas |
|---|---|---|
| seccion | 18 | 0 / 35 |
| fijo | 30 | 3 / 35 (G-06, G-24, G-26) |

Este resultado no usa embeddings ni LLM: es una propiedad del chunking.

## Evals: qué se mide y cómo

| Etapa | Métricas |
|---|---|
| Retrieval (sin LLM) | precision@k, recall@k, hit@k, MRR, recall completo (% de preguntas con toda la evidencia en el top-k), desagregado por tipo |
| Generación | faithfulness (LLM-as-judge), citas válidas, hechos clave (chequeo determinista por texto) |
| Rechazo | correcto (preguntas fuera de la base) e indebido (preguntas con respuesta) |
| Diagnóstico | para cada falla: `retrieval`, `generacion (infiel)`, `generacion (incompleta)` o `rechazo indebido` |

Misma comparación siempre: mismo dataset, mismo `top_k`, mismo modelo. Las respuestas del LLM se cachean en
`evals/cache/`.

**Cómo leer precision@k.** Con una sola pieza de evidencia en la mayoría de las preguntas, precision@5 tiene un
techo cercano a 0.2 aunque el sistema funcione perfecto. Se lee junto con recall, hit y MRR.

## Resultados de retrieval

Corridas: `run_20261129_210846.json` (k=5) y `run_20261129_211322.json` (k=3). 26 preguntas con evidencia.

**top_k = 5**

| Estrategia | Modo | prec@5 | recall@5 | hit@5 | MRR | recall completo |
|---|---|---|---|---|---|---|
| seccion | vector | 0.254 | 1.000 | 1.000 | 0.981 | 1.000 |
| seccion | lexical | 0.238 | 0.946 | 0.962 | 0.904 | 0.923 |
| seccion | hybrid | 0.254 | 1.000 | 1.000 | 0.974 | 1.000 |
| fijo | vector | 0.238 | 0.877 | 0.923 | 0.782 | 0.808 |
| fijo | lexical | 0.215 | 0.831 | 0.885 | 0.699 | 0.769 |
| fijo | hybrid | 0.238 | 0.908 | 0.962 | 0.772 | 0.846 |

**top_k = 3**

| Estrategia | Modo | prec@3 | recall@3 | hit@3 | MRR | recall completo |
|---|---|---|---|---|---|---|
| seccion | vector | 0.410 | 0.981 | 1.000 | 0.981 | 0.962 |
| seccion | lexical | 0.397 | 0.946 | 0.962 | 0.904 | 0.923 |
| seccion | hybrid | 0.423 | 1.000 | 1.000 | 0.974 | 1.000 |
| fijo | vector | 0.385 | 0.877 | 0.923 | 0.782 | 0.808 |
| fijo | lexical | 0.333 | 0.804 | 0.885 | 0.699 | 0.731 |
| fijo | hybrid | 0.372 | 0.862 | 0.923 | 0.763 | 0.808 |

### ¿La búsqueda híbrida aporta?

Respuesta honesta: **en este corpus, la vectorial sola ya es muy fuerte, y la híbrida no empeora de forma
consistente y rescata casos puntuales en ambos sentidos.** Las diferencias entre vectorial e híbrida son de una
sola pregunta (con 26 preguntas, una pregunta mueve ~3.8 puntos), así que no se presentan como una ventaja:

- `fijo`, k=5: recall 0.877 → 0.908 con híbrida (una pregunta). Con k=3 la híbrida sale levemente peor
  (0.877 → 0.862), también una pregunta.
- `seccion`, k=3: recall 0.981 → 1.000 con híbrida (G-24, una pregunta).

Evidencia cualitativa (casos concretos, en `fijo`):

- **G-02**: la vectorial falla y la léxica lo rescata; la híbrida lo trae.
- **G-11 y G-16**: la léxica falla y la vectorial lo rescata; la híbrida lo trae.
- **G-23 (notebook robada)**: la léxica pura falla en `seccion`. La pregunta dice "roban" y el documento "robo",
  y sin stemming no coinciden; la vectorial lo salva y la híbrida también.
- **G-10**: la léxica pura también falla en `seccion`. No se investigó la causa.

La léxica pura es la más débil en las dos estrategias; la híbrida la usa como complemento, no como reemplazo.

## Comparación de chunking y decisión

Búsqueda híbrida, mismo dataset, mismo top_k:

| Métrica | seccion (18 chunks) | fijo (30 chunks) |
|---|---|---|
| Piezas de evidencia partidas | 0 / 35 | 3 / 35 |
| recall@3 / @5 | 1.000 / 1.000 | 0.862 / 0.908 |
| hit@3 / @5 | 1.000 / 1.000 | 0.923 / 0.962 |
| MRR @3 / @5 | 0.974 / 0.974 | 0.763 / 0.772 |
| recall completo @3 / @5 | 1.000 / 1.000 | 0.808 / 0.846 |
| recall en `cruza_docs` @3 / @5 | 1.000 / 1.000 | 0.600 / 0.650 |
| Tokens por chunk (mín / máx / prom) | 85 / 168 / 130 | 29 / 101 / 95 |
| Contexto por consulta (k=5), estimado | ~650 tokens | ~475 tokens |

### Decisión: `seccion`

- Mejora el retrieval en todas las métricas y en ambos k.
- Las fallas de `fijo` (G-06, G-24, G-26) coinciden con las 3 reglas que parte entre dos chunks: son
  estructurales, y ningún buscador puede traer una regla que no existe entera en un chunk.
- La diferencia más marcada está en las preguntas que cruzan documentos, que son las que más importan en un
  asistente interno.

### Trade-offs

- `seccion` manda ~175 tokens más de contexto por consulta (~37%, estimado a partir de promedios), y sus
  tamaños son desparejos (85 a 168). Con un modelo chico el costo adicional es marginal frente a la mejora
  de recall. Verificar precios vigentes antes de poner un monto.
- `fijo` genera chunks muy cortos (mínimo 29 tokens: un fragmento final que difícilmente se entiende solo) y
  guarda ~22% más tokens en total por el overlap.
- El overlap de 25 tokens es menor que las frases que se parten (por ejemplo, la del estipendio de Home Office).
  Un overlap mayor probablemente las salvaría, a costa de más redundancia. **No se probó** como tercera configuración.

### Matiz: retrieval estricto vs. respuesta final

La métrica de recall exige que la pieza completa esté en **un** chunk. De las 3 piezas partidas de `fijo`, en
G-06 y G-26 las dos mitades llegaron al top-5 y el LLM las unió: ambas respuestas finales salieron correctas.
Solo G-24 salió incompleta. Por eso, de punta a punta, la brecha es mucho menor que en retrieval
(hechos clave 0.987 contra 0.960) y no es concluyente por sí sola. La decisión se apoya en el retrieval y en
las preguntas que cruzan documentos, no en las respuestas finales.

## Resultados de generación

Híbrida, top_k=5, `gpt-6-luna` generando y juzgando. Mismas respuestas en las dos versiones del juez
(vienen de caché), por lo que la comparación v1 contra v2 aísla el cambio del juez.

| | seccion | fijo |
|---|---|---|
| hechos clave | 0.987 | 0.960 |
| citas válidas | 1.000 | 1.000 |
| faithfulness, juez v1 | 0.888 | 0.903 |
| faithfulness, juez v2 | 0.981 | 0.995 |
| rechazo correcto (fuera de la base) | 1.000 | 1.000 |
| rechazo indebido (con respuesta) | 0.000 | 0.000 |

**Diagnóstico por pregunta (juez v2):**

| | Fallas |
|---|---|
| seccion | G-23 (generación incompleta), G-08 (marca del juez, ver abajo) |
| fijo | G-06, G-23, G-24, G-26, todas de retrieval |

**G-23 (notebook robada) falla por causas distintas según la estrategia**, y es el mejor ejemplo del valor de
medir cada etapa por separado:

- En `seccion`: el chunk de Finance (`finance_processes.md_0`, con facturas A o B y carga en ExpenseHub antes
  del día 25) llegó 2º en el ranking, pero el modelo no lo usó: dejó "gestionar con Finance" sin explicar
  cómo. Falla de **generación** (hechos clave 0.667).
- En `fijo`: el chunk del robo no llegó al contexto. Falla de **retrieval** (hechos clave 0.333). El modelo
  cerró con "la documentación no detalla pasos específicos adicionales para un robo": avisó que le faltaba
  información en lugar de inventar.

Es una sola pregunta, así que se documenta como falla conocida y no como tendencia. El prompt no se modificó.

## El juez LLM: un defecto encontrado y corregido

La primera versión del juez (`prompts/judge_v1.yaml`) recibía solo contexto y respuesta, sin ver la pregunta.
Marcó como infieles 7 respuestas (4 en `seccion`, 3 en `fijo`).

**Revisión manual.** Se leyeron las respuestas contra el corpus y el dataset. En 6 de las 7 marcas el dato de la
respuesta era correcto y estaba en el contexto; lo que faltaba era un calificador que la pregunta daba por
sobreentendido:

| Caso | Qué pasaba |
|---|---|
| G-03 (ambas) | "4 horas hábiles" aplica a *permisos de lectura*; la respuesta no lo decía |
| G-21 (seccion) | la respuesta no mencionaba el monto, y la regla tiene tres tramos (<200, 200-2000, >2000) |
| G-17 (ambas) | faltaba la condición "4 días o más" |
| G-05 (fijo) | respuesta elíptica ("deben aprobarlo"); la misma respuesta en `seccion` pasaba |
| G-08 (seccion) | inferencia no literal (ver abajo) |

Ninguna era una alucinación de datos. **[COMPLETAR: confirmá con tu propia lectura del corpus G-03, G-17 y
G-21, y anotá cuántas revisaste vos.]**

**Corrección.** `prompts/judge.yaml` v2 le da la pregunta al juez solo para interpretar respuestas cortas, con la
regla explícita de que lo que dice la pregunta no cuenta como respaldo.

**Control negativo.** Para comprobar que el juez no se volvió permisivo: con el contexto "4 horas hábiles para
permisos de lectura", la respuesta correcta puntúa 1.0 y la respuesta "5 horas hábiles" puntúa 0.0.

**Resultado.** De 7 marcas quedó 1 (G-08, en `seccion`), y la faithfulness pasó de 0.888 a 0.981 (`seccion`)
y de 0.903 a 0.995 (`fijo`). Corridas: `run_20261129_212110.json` (juez v1) y `run_20261129_215343.json` (juez v2,
con el bloque `juez` registrado en el JSON).

**G-08, la marca que queda.** El juez rechaza una afirmación: que se *pueda* trabajar un mes entero desde otro
país con aprobación. El documento dice que más de 14 días *requiere* aprobación, no que con aprobación se
pueda. Es una inferencia razonable, pero no literal. La versión de `fijo`, casi idéntica, pasó: es una
inconsistencia del juez que queda documentada.

**Lectura.** La diferencia de faithfulness entre estrategias (0.981 contra 0.995) es de una pregunta y no se
interpreta. Los números de generación no cambian la decisión de chunking.

## Rechazo honesto (bonus)

Las 4 preguntas fuera de la base (G-27 a G-30) usan vocabulario que sí existe en el corpus (hotel, celular,
mudanza), para que el retrieval traiga chunks "parecidos" y el sistema tenga que abstenerse igual.
Resultado en ambas estrategias: **4 de 4 rechazadas con la frase fija y 0 rechazos indebidos**.
`chunks_related` queda vacío en esos casos.

## Limitaciones

- **Resolución del dataset.** 26 preguntas con evidencia: una pregunta mueve ~3.8 puntos. Las diferencias de
  una sola pregunta se consideran ruido y no se usan para concluir.
- **Efecto techo.** Con 18 chunks, un top-5 cubre el 28% del índice. Por eso se reporta también k=3, siempre con
  el mismo valor para ambas estrategias.
- **El dataset es un borrador generado con IA** y revisado por mí (ver "Uso de IA"). Un dataset mal etiquetado
  invalida las métricas. **[COMPLETAR: cuántas preguntas propias sumaste, si sumaste alguna.]**
- **Juez LLM.** Es el mismo modelo que genera las respuestas (`gpt-6-luna`), lo que puede sesgarlo a favor de
  su propio estilo. Además es inconsistente con frases casi idénticas (G-08) y la v1 tenía falsos positivos.
  La faithfulness se usa como señal de alerta, no para rankear estrategias.
- **Faithfulness sobre contexto incompleto.** En `fijo`, las respuestas de G-06, G-23, G-24 y G-26 se juzgan
  sobre un contexto al que le falta evidencia, así que la comparación de faithfulness entre estrategias no
  es del todo limpia.
- **Citas válidas solo verifica existencia.** Comprueba que el id citado esté en el contexto, no que ese chunk
  sostenga la afirmación.
- **Hechos clave es un chequeo textual**, no semántico, y G-10 no tiene hecho clave definido, por lo que queda
  fuera de ese promedio.
- **Sin stemming real en BM25.** "rendición" se tokeniza como `rendicion` y el documento dice "rendiciones"
  (`rendicione`): no coinciden, y ahí la vectorial tiene que rescatar. La misma causa explica "roban" vs "robo".
- **Modelo de razonamiento.** `gpt-6-luna` puede ignorar `temperature`, así que dos corridas pueden diferir
  levemente. Por eso las respuestas se cachean y el modelo no se cambió entre corridas comparables.
- **Recall estricto.** Cuenta como falla una regla partida aunque las dos mitades lleguen al contexto (ver Matiz).
- No se implementaron los extras (re-ranking, UI).

## Uso de IA en el proyecto

- **Código y diseño.** El código del pipeline, los scripts de evaluación y los prompts se desarrollaron con
  asistencia de Claude (Anthropic) en conversación. Probó el flujo con embeddings y LLM simulados; los resultados
  reales los generé yo corriendo cada paso.
- **Golden dataset.** El borrador de las 30 preguntas, con evidencia textual y respuesta de referencia, lo generó
  Claude a partir del contenido de los tres documentos, con estos criterios: tipos de pregunta definidos (directa,
  sinónimos, código, hard negative, cruza_docs, fuera de la base), evidencia copiada textualmente, y hard
  negatives con una regla parecida que compita.
- **Revisión humana del dataset.** **[COMPLETAR: describí qué revisaste, cómo (por ejemplo, pregunta por pregunta
  contra el corpus) y qué cambiaste.]** Además, `evals/validate_dataset.py` comprueba automáticamente que toda la
  evidencia existe en el corpus.
- **Juez v2.** El cambio de prompt lo propuso Claude a partir de mi revisión de los chunks; lo validé con el
  control negativo y una nueva corrida completa.