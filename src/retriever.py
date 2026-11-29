"""Retriever: vectorial, léxico o híbrido (RRF).

Híbrido = búsqueda vectorial (Chroma) + BM25 (en la aplicación), fusionadas con
Reciprocal Rank Fusion: score(chunk) = suma de 1 / (RRF_K + posición) por cada ranking.
RRF usa solo posiciones (los puntajes de coseno y BM25 no son comparables).

Uso para inspeccionar:
    python -m src.retriever "¿Dónde cargo la rendición de gastos?" --strategy seccion
"""
import argparse
from collections import defaultdict

from src.embeddings import embed_query
from src.lexical import search_lexical
from src.vector_store import search_vector

RRF_K = 60
CANDIDATOS = 20   # candidatos que aporta cada buscador antes de fusionar
MODES = ("vector", "lexical", "hybrid")


def fusion_rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    puntajes = defaultdict(float)
    for ranking in rankings:
        for posicion, id_ in enumerate(ranking, 1):
            puntajes[id_] += 1 / (k + posicion)
    return sorted(puntajes.items(), key=lambda x: -x[1])


def retrieve(question: str, strategy: str, top_k: int = 5, mode: str = "hybrid",
             candidates: int = CANDIDATOS, rrf_k: int = RRF_K) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode inválido: {mode!r}. Opciones: {MODES}")

    if mode == "vector":
        return search_vector(strategy, embed_query(question), top_k)
    if mode == "lexical":
        return search_lexical(strategy, question, top_k)

    vec = search_vector(strategy, embed_query(question), candidates)
    lex = search_lexical(strategy, question, candidates)
    por_id = {c["chunk_id"]: c for c in vec + lex}
    rank_vec = {c["chunk_id"]: i for i, c in enumerate(vec, 1)}
    rank_lex = {c["chunk_id"]: i for i, c in enumerate(lex, 1)}

    fusionados = fusion_rrf([[c["chunk_id"] for c in vec], [c["chunk_id"] for c in lex]], rrf_k)
    return [
        {**por_id[id_], "score": round(puntaje, 4),
         "vector_rank": rank_vec.get(id_), "lexical_rank": rank_lex.get(id_)}
        for id_, puntaje in fusionados[:top_k]
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--strategy", default="seccion", choices=["seccion", "fijo"])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    for mode in MODES:
        print(f"\n== {mode} ==")
        for r in retrieve(args.question, args.strategy, args.top_k, mode):
            extra = f"  (vec #{r['vector_rank']}, lex #{r['lexical_rank']})" if mode == "hybrid" else ""
            print(f"  {r['score']:.4f}  {r['chunk_id']:<26} {r['section']}{extra}")
