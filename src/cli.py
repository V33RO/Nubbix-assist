"""CLI de consulta. Solo lee el índice (no re-indexa).

    python -m src.cli "¿Hasta qué día del mes puedo cargar una rendición de gastos?"
    python -m src.cli "..." --strategy fijo --mode vector --top-k 3
"""
import argparse
import json
import sys

from src.generator import answer_question


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Nubbix Assist: preguntas sobre la documentación interna.")
    parser.add_argument("question")
    parser.add_argument("--strategy", default="seccion", choices=["seccion", "fijo"])
    parser.add_argument("--mode", default="hybrid", choices=["vector", "lexical", "hybrid"])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    resultado = answer_question(args.question, args.strategy, args.top_k, args.mode)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
