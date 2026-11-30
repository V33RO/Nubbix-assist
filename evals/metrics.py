"""Métricas de evaluación RAG: funciones puras, sin llamadas a LLM (salvo el parseo del veredicto del juez)."""
import json
import re
import unicodedata


def norm(texto: str) -> str:
    """Minúsculas y espacios colapsados (para comparar evidencia contra chunks)."""
    return re.sub(r"\s+", " ", texto.lower()).strip()


def norm_hecho(texto: str) -> str:
    """Minúsculas, sin tildes ni puntuación: '$45,000' y '$45.000' quedan iguales."""
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]", "", t)


# ---------- retrieval ----------

def metricas_retrieval(textos_top_k: list[str], piezas: list[list[str]], k: int) -> dict:
    """`piezas`: evidencia; cada pieza es una lista de alternativas textuales (basta cubrir una).
    Un chunk cubre una pieza si la contiene completa."""
    textos = [norm(t) for t in textos_top_k[:k]]
    cubre_alguna = [any(norm(alt) in t for pieza in piezas for alt in pieza) for t in textos]
    cubiertas = [p for p in piezas if any(norm(alt) in t for alt in p for t in textos)]
    primera = next((i for i, c in enumerate(cubre_alguna, 1) if c), None)
    return {
        "precision": sum(cubre_alguna) / k,
        "recall": len(cubiertas) / len(piezas),
        "hit": primera is not None,
        "rr": 1 / primera if primera else 0.0,
        "recall_completo": len(cubiertas) == len(piezas),
    }


# ---------- generación: chequeos deterministas ----------

def hechos_clave(respuesta: str, hechos: list[str]) -> float | None:
    """Fracción de hechos clave que aparecen en la respuesta. None si la pregunta no define hechos."""
    if not hechos:
        return None
    r = norm_hecho(respuesta)
    return sum(norm_hecho(h) in r for h in hechos) / len(hechos)


def citas_validas(respuesta: str, ids_contexto: set[str]) -> dict:
    """Cuántas citas hay y cuántas apuntan a un chunk que estaba realmente en el contexto."""
    citas = []
    for grupo in re.findall(r"\[([^\]]+)\]", respuesta):
        for parte in re.split(r"[,;]", grupo):
            parte = parte.strip()
            if re.fullmatch(r"[\w.\-]+_\d+", parte):
                citas.append(parte)
    return {"total": len(citas), "validas": sum(c in ids_contexto for c in citas)}


# ---------- generación: faithfulness (veredicto del juez) ----------

def faithfulness(veredicto: str) -> float | None:
    """Fracción de afirmaciones respaldadas. None si no hay afirmaciones o el JSON es ilegible."""
    try:
        limpio = re.sub(r"^```(?:json)?|```$", "", veredicto.strip(), flags=re.M).strip()
        afirmaciones = json.loads(limpio)["afirmaciones"]
        if not afirmaciones:
            return None
        return sum(bool(a["respaldada"]) for a in afirmaciones) / len(afirmaciones)
    except (ValueError, KeyError, TypeError):
        return None


def media(valores) -> float | None:
    vals = [v for v in valores if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None
