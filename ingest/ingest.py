"""Ingesta: corpus -> chunks -> embeddings -> Chroma.

Uso (un comando por estrategia):
    python -m ingest.ingest --strategy seccion
    python -m ingest.ingest --strategy fijo
"""
import argparse
import time

from ingest.chunking import ESTRATEGIAS, chunkear_corpus
from src import vector_store
from src.embeddings import describe, embed_documents, embed_query

SMOKE_QUERY = "¿Cuánta plata me dan por mes para pagar internet en casa?"


def main():
    parser = argparse.ArgumentParser(description="Construye el índice de una estrategia de chunking.")
    parser.add_argument("--strategy", required=True, choices=list(ESTRATEGIAS))
    parser.add_argument("--corpus", default="data/corpus")
    args = parser.parse_args()

    t0 = time.time()
    chunks = chunkear_corpus(args.strategy, args.corpus)
    print(f"[1/3] {len(chunks)} chunks con la estrategia '{args.strategy}'")

    vectores = embed_documents([c.content for c in chunks])
    print(f"[2/3] embeddings generados: {vectores.shape[0]} x {vectores.shape[1]} dimensiones")

    info = {**describe(), "dimensions": int(vectores.shape[1]), "n_chunks": len(chunks)}
    coleccion = vector_store.rebuild_collection(args.strategy, info)
    coleccion.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectores.tolist(),
        documents=[c.content for c in chunks],
        metadatas=[{"source": c.source, "section": c.section,
                    "strategy": c.strategy, "n_tokens": c.n_tokens} for c in chunks],
    )
    print(f"[3/3] indexado en la colección '{vector_store.collection_name(args.strategy)}' "
          f"({coleccion.count()} registros) en {time.time() - t0:.1f}s")

    # Prueba de humo: una consulta con sinónimos, para ver que el índice responde
    print(f"\nPrueba de humo: {SMOKE_QUERY}")
    for r in vector_store.search_vector(args.strategy, embed_query(SMOKE_QUERY), k=3):
        print(f"  {r['score']:.3f}  {r['chunk_id']}  ({r['section']})")


if __name__ == "__main__":
    main()
