"""Embeddings detrás de una única interfaz: el resto del sistema no sabe qué modelo se usa.

Proveedor por variable de entorno (EMBEDDING_PROVIDER):
  - "openai": text-embedding-3-small (1536 dim, límite 8191 tokens). Requiere OPENAI_API_KEY.
  - "local":  intfloat/multilingual-e5-small (384 dim, límite 512 tokens). Sin costo ni API.

Ingesta y consulta usan SIEMPRE este mismo módulo, así que usan el mismo modelo.
"""
import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
OPENAI_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LOCAL_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
BATCH_SIZE = 256

# e5 necesita prefijos distintos para documentos y consultas
_PREFIJOS = {"openai": ("", ""), "local": ("passage: ", "query: ")}

_openai_client = None
_local_model = None


def describe() -> dict:
    """Qué modelo se está usando; el índice lo guarda para validar en la consulta."""
    modelo = OPENAI_MODEL if PROVIDER == "openai" else LOCAL_MODEL
    return {"embedding_provider": PROVIDER, "embedding_model": modelo}


def _embed_openai(textos: list[str]) -> np.ndarray:
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI()  # lee OPENAI_API_KEY del entorno
    vectores = []
    for i in range(0, len(textos), BATCH_SIZE):
        r = _openai_client.embeddings.create(model=OPENAI_MODEL, input=textos[i:i + BATCH_SIZE])
        # se ordena por index en lugar de confiar en el orden de llegada
        vectores.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
    return np.array(vectores, dtype=np.float32)


def _embed_local(textos: list[str]) -> np.ndarray:
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(LOCAL_MODEL)
    return _local_model.encode(textos, normalize_embeddings=True)


def _embed(textos: list[str], prefijo: str) -> np.ndarray:
    if PROVIDER == "openai":
        return _embed_openai(textos)
    if PROVIDER == "local":
        return _embed_local([prefijo + t for t in textos])
    raise ValueError(f"EMBEDDING_PROVIDER inválido: {PROVIDER!r} (usar 'openai' o 'local')")


def embed_documents(textos: list[str]) -> np.ndarray:
    """Matriz n x dim, una fila por texto, en el orden original."""
    return _embed(textos, _PREFIJOS[PROVIDER][0])


@lru_cache(maxsize=1024)
def _embed_query_cached(texto: str) -> tuple:
    return tuple(_embed([texto], _PREFIJOS[PROVIDER][1])[0].tolist())


def embed_query(texto: str) -> list[float]:
    return list(_embed_query_cached(texto))
