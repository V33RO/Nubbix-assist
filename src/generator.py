"""Generación con citas. Separada del retrieval: los evals miden cada etapa por su lado."""
import re
from pathlib import Path

import yaml

from src import llm
from src.retriever import retrieve

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(nombre: str = "generation") -> dict:
    return yaml.safe_load((PROMPTS_DIR / f"{nombre}.yaml").read_text(encoding="utf-8"))


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{c['chunk_id']}] ({c['source']} · {c['section']})\n{c['content']}" for c in chunks
    )


def extract_citations(respuesta: str, ids_validos: set[str]) -> list[str]:
    """Identificadores citados que existen en el contexto, sin repetir y en orden de aparición."""
    citados = []
    for grupo in re.findall(r"\[([^\]]+)\]", respuesta):
        for parte in re.split(r"[,;]", grupo):
            parte = parte.strip()
            if parte in ids_validos and parte not in citados:
                citados.append(parte)
    return citados


def is_refusal(respuesta: str) -> bool:
    frase = load_prompt()["refusal_phrase"]
    return frase.lower() in respuesta.lower()


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Redacta la respuesta usando SOLO los chunks recibidos."""
    prompt = load_prompt()
    system = prompt["system"].replace("{refusal_phrase}", prompt["refusal_phrase"])
    user = prompt["user"].replace("{context}", format_context(chunks)).replace("{question}", question)
    return llm.complete(system, user, **prompt["params"])


def answer_question(question: str, strategy: str = "seccion", top_k: int = 5, mode: str = "hybrid") -> dict:
    """Contrato de salida: {user_question, system_answer, chunks_related}.

    chunks_related: los chunks que la respuesta efectivamente cita (en orden de ranking).
    score: el puntaje del retrieval (RRF en modo híbrido, coseno en vectorial, BM25 en léxico).
    """
    recuperados = retrieve(question, strategy, top_k, mode)
    respuesta = generate_answer(question, recuperados)
    citados = set(extract_citations(respuesta, {c["chunk_id"] for c in recuperados}))
    return {
        "user_question": question,
        "system_answer": respuesta,
        "chunks_related": [
            {"chunk_id": c["chunk_id"], "source": c["source"], "content": c["content"], "score": c["score"]}
            for c in recuperados if c["chunk_id"] in citados
        ],
    }
