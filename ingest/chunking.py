"""Estrategias de chunking de Nubbix Assist.

- "seccion": un chunk por sección (##), con la ruta de headers antepuesta.
- "fijo":    ventanas de tamaño fijo en tokens con overlap, sin mirar la estructura.

Uso para inspeccionar los chunks a ojo:
    python -m ingest.chunking seccion
    python -m ingest.chunking fijo
"""
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")

# Parámetros de cada estrategia (documentarlos en el README)
SECCION_MAX_TOKENS = 350
FIJO_TAMANIO = 100
FIJO_OVERLAP = 25


@dataclass
class Chunk:
    chunk_id: str      # "<archivo>_<n>", determinista
    source: str        # documento de origen
    section: str       # sección (en "fijo": sección donde empieza el chunk)
    strategy: str      # "seccion" | "fijo"
    content: str       # texto que se embeddea y se devuelve en chunks_related
    n_tokens: int

    def to_dict(self):
        return asdict(self)


def contar_tokens(texto: str) -> int:
    return len(ENC.encode(texto))


def cargar_corpus(ruta: str = "data/corpus") -> dict[str, str]:
    """{nombre_archivo: texto}, en orden alfabético para que sea reproducible."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(ruta).glob("*.md"))}


# ---------- helpers de estructura ----------

def _titulo_doc(texto: str) -> str:
    m = re.search(r"^# (.+)$", texto, re.M)
    return m.group(1).strip() if m else ""


def _secciones(texto: str) -> list[tuple[str, str]]:
    """[(titulo_seccion, cuerpo)] para cada encabezado '## '."""
    partes = re.split(r"^## (.+)$", texto, flags=re.M)
    # partes = [preámbulo, titulo1, cuerpo1, titulo2, cuerpo2, ...]
    return [(partes[i].strip(), partes[i + 1].strip()) for i in range(1, len(partes), 2)]


def _seccion_en(texto: str, posicion: int) -> str:
    """Sección que contiene el carácter `posicion`."""
    actual = "(encabezado)"
    for m in re.finditer(r"^## (.+)$", texto, re.M):
        if m.start() <= posicion:
            actual = m.group(1).strip()
        else:
            break
    return actual


def _partir_por_bloques(texto: str, max_tokens: int) -> list[str]:
    """Agrupa bloques enteros (separados por línea en blanco) sin pasar max_tokens."""
    bloques = [b.strip() for b in re.split(r"\n\s*\n", texto) if b.strip()]
    partes, actual = [], []
    for b in bloques:
        if actual and contar_tokens("\n\n".join(actual + [b])) > max_tokens:
            partes.append("\n\n".join(actual))
            actual = []
        actual.append(b)
    if actual:
        partes.append("\n\n".join(actual))
    return partes


# ---------- estrategia 1: por estructura ----------

def chunk_por_seccion(source: str, texto: str, max_tokens: int = SECCION_MAX_TOKENS) -> list[Chunk]:
    doc = _titulo_doc(texto)
    chunks = []
    for titulo, cuerpo in _secciones(texto):
        partes = [cuerpo] if contar_tokens(cuerpo) <= max_tokens else _partir_por_bloques(cuerpo, max_tokens)
        for parte in partes:
            contenido = f"{doc} > {titulo}\n\n{parte}"   # ruta de headers: el chunk se entiende solo
            chunks.append(Chunk(f"{source}_{len(chunks)}", source, titulo, "seccion",
                                contenido, contar_tokens(contenido)))
    return chunks


# ---------- estrategia 2: tamaño fijo con overlap ----------

def chunk_fijo(source: str, texto: str, tamanio: int = FIJO_TAMANIO, overlap: int = FIJO_OVERLAP) -> list[Chunk]:
    if not 0 <= overlap < tamanio:
        raise ValueError("overlap tiene que ser >= 0 y menor que tamanio")
    tokens = ENC.encode(texto)
    _, offsets = ENC.decode_with_offsets(tokens)   # carácter donde empieza cada token
    paso = tamanio - overlap
    chunks = []
    for inicio in range(0, len(tokens), paso):
        fin = min(inicio + tamanio, len(tokens))
        hasta = offsets[fin] if fin < len(tokens) else len(texto)
        contenido = texto[offsets[inicio]:hasta].strip()
        chunks.append(Chunk(f"{source}_{len(chunks)}", source,
                            _seccion_en(texto, offsets[inicio]), "fijo",
                            contenido, contar_tokens(contenido)))
        if fin == len(tokens):
            break
    return chunks


ESTRATEGIAS = {"seccion": chunk_por_seccion, "fijo": chunk_fijo}


def chunkear_corpus(estrategia: str, ruta: str = "data/corpus") -> list[Chunk]:
    if estrategia not in ESTRATEGIAS:
        raise ValueError(f"Estrategia desconocida: {estrategia}. Opciones: {list(ESTRATEGIAS)}")
    chunks = []
    for source, texto in cargar_corpus(ruta).items():
        chunks.extend(ESTRATEGIAS[estrategia](source, texto))
    return chunks


if __name__ == "__main__":
    estrategia = sys.argv[1] if len(sys.argv) > 1 else "seccion"
    chunks = chunkear_corpus(estrategia)
    for c in chunks:
        print(f"--- {c.chunk_id} | {c.section} | {c.n_tokens} tokens ---\n{c.content}\n")
    tokens = [c.n_tokens for c in chunks]
    print(f"TOTAL: {len(chunks)} chunks | min {min(tokens)} | max {max(tokens)} | prom {sum(tokens)/len(tokens):.0f}")
