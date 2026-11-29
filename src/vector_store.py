"""Acceso a Chroma. El resto del sistema no habla con chromadb directamente.

Una colección por estrategia de chunking, con métrica coseno explícita y sin
función de embedding propia de Chroma (los vectores los ponemos nosotros).
"""
import os

import chromadb

from src.embeddings import describe

DB_PATH = os.getenv("CHROMA_PATH", "chroma_db")


def _client():
    return chromadb.PersistentClient(path=DB_PATH)


def collection_name(strategy: str) -> str:
    return f"nubbix_{strategy}"


def rebuild_collection(strategy: str, info: dict):
    """Borra la colección si existe y la crea de cero (la ingesta es reproducible)."""
    client = _client()
    try:
        client.delete_collection(collection_name(strategy))
    except Exception:
        pass
    return client.create_collection(
        collection_name(strategy),
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
        metadata={**info, "strategy": strategy},
    )


def get_collection(strategy: str):
    col = _client().get_collection(collection_name(strategy), embedding_function=None)
    # El índice recuerda con qué modelo se construyó: consultar con otro rompe la búsqueda sin avisar.
    esperado = describe()["embedding_model"]
    if col.metadata.get("embedding_model") != esperado:
        raise RuntimeError(
            f"El índice '{strategy}' se construyó con {col.metadata.get('embedding_model')!r} "
            f"pero ahora se configuró {esperado!r}. Re-indexá con el mismo modelo."
        )
    return col


def search_vector(strategy: str, query_vector: list[float], k: int = 5) -> list[dict]:
    """Búsqueda vectorial. `score` es similitud coseno (Chroma devuelve distancia)."""
    r = get_collection(strategy).query(
        query_embeddings=[query_vector], n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"chunk_id": id_, "source": meta["source"], "section": meta["section"],
         "content": doc, "score": round(1 - dist, 4)}
        for id_, doc, meta, dist in zip(r["ids"][0], r["documents"][0],
                                        r["metadatas"][0], r["distances"][0])
    ]


def get_all_chunks(strategy: str) -> list[dict]:
    """Todos los chunks de la colección (para construir el índice léxico sobre los MISMOS chunks)."""
    col = _client().get_collection(collection_name(strategy), embedding_function=None)
    r = col.get(include=["documents", "metadatas"])
    return [
        {"chunk_id": id_, "source": meta["source"], "section": meta["section"], "content": doc}
        for id_, doc, meta in zip(r["ids"], r["documents"], r["metadatas"])
    ]
