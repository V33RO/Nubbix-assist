"""Búsqueda léxica BM25 sobre los mismos chunks que están en Chroma.

Tokenización: minúsculas, sin tildes, sin stopwords, plural simple (quita la "s" final).
Los números como "45,000" quedan como un solo token.
Sin stemming real: "bici" y "bicicletas" serían términos distintos (limitación conocida).
"""
import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from src import vector_store

K1, B = 1.5, 0.75

STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "los", "las", "un", "una", "por", "para", "con", "que",
    "se", "mi", "me", "es", "del", "al", "lo", "su", "o", "como", "cuanto", "cuanta", "cuantos",
    "cuantas", "hay", "si", "no", "mas", "sus", "le", "te", "tengo", "puedo", "dan", "ser",
}
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


def tokenize(texto: str) -> list[str]:
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    tokens = []
    for tok in TOKEN_RE.findall(t):
        if tok in STOPWORDS:
            continue
        if tok.isalpha() and len(tok) > 4 and tok.endswith("s"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


@lru_cache(maxsize=None)
def _indice(strategy: str):
    chunks = vector_store.get_all_chunks(strategy)
    return chunks, BM25Okapi([tokenize(c["content"]) for c in chunks], k1=K1, b=B)


def search_lexical(strategy: str, query: str, k: int = 20) -> list[dict]:
    """Top-k por BM25. Descarta chunks con puntaje 0 (sin ningún término en común)."""
    chunks, bm25 = _indice(strategy)
    puntajes = bm25.get_scores(tokenize(query))
    orden = sorted(range(len(chunks)), key=lambda i: -puntajes[i])[:k]
    return [{**chunks[i], "score": round(float(puntajes[i]), 4)} for i in orden if puntajes[i] > 0]
