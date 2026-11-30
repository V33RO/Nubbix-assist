"""Valida el golden dataset ANTES de medir nada.

1. La evidencia de cada pregunta existe textualmente en el corpus (si no, es un error de etiqueta).
2. Para cada estrategia, cuántas piezas de evidencia quedan partidas entre chunks
   (ningún chunk las contiene completas): es el costo de chunking que luego miden las métricas.

    python -m evals.validate_dataset
"""
import json
import re
import sys
from collections import Counter

from ingest.chunking import ESTRATEGIAS, cargar_corpus, chunkear_corpus

RUTA = "evals/dataset.jsonl"


def norm(texto: str) -> str:
    return re.sub(r"\s+", " ", texto.lower()).strip()


def cargar_dataset(ruta: str = RUTA) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dataset = cargar_dataset()
    errores = []

    ids = [d["id"] for d in dataset]
    if len(ids) != len(set(ids)):
        errores.append("Hay ids repetidos.")
    if len(dataset) < 25:
        errores.append(f"Hay {len(dataset)} preguntas; la consigna pide al menos 25.")

    corpus = [norm(t) for t in cargar_corpus().values()]
    for d in dataset:
        if d["fuera_de_base"] and d["evidencia"]:
            errores.append(f"{d['id']}: fuera_de_base no debería tener evidencia.")
        if not d["fuera_de_base"] and not d["evidencia"]:
            errores.append(f"{d['id']}: sin evidencia.")
        for pieza in d["evidencia"]:
            if not any(norm(alt) in doc for alt in pieza for doc in corpus):
                errores.append(f"{d['id']}: la evidencia NO existe en el corpus -> {pieza[0][:70]}...")

    print(f"{len(dataset)} preguntas | por tipo: {dict(Counter(d['tipo'] for d in dataset))}")
    n_piezas = sum(len(d["evidencia"]) for d in dataset)
    print(f"{n_piezas} piezas de evidencia\n")

    for estrategia in ESTRATEGIAS:
        chunks = [norm(c.content) for c in chunkear_corpus(estrategia)]
        partidas = [
            (d["id"], pieza[0][:60])
            for d in dataset for pieza in d["evidencia"]
            if not any(norm(alt) in c for alt in pieza for c in chunks)
        ]
        print(f"[{estrategia}] {len(chunks)} chunks | piezas partidas o sin cubrir: {len(partidas)}/{n_piezas}")
        for id_, texto in partidas:
            print(f"    {id_}: {texto}...")

    if errores:
        print("\nERRORES:")
        for e in errores:
            print(" -", e)
        sys.exit(1)
    print("\nDataset válido: toda la evidencia existe en el corpus.")


if __name__ == "__main__":
    main()
