"""Suite de evals: retrieval y generación por separado, para cada estrategia de chunking.

    python -m evals.runner                              # ambas estrategias, híbrido, top_k=5
    python -m evals.runner --retrieval-only --modes vector lexical hybrid
    python -m evals.runner --strategies seccion --limit 5   # prueba rápida
    python -m evals.runner --no-cache                   # ignora la caché de respuestas del LLM

Mismo dataset y mismo top_k para todas las configuraciones: así la comparación es válida.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from evals.metrics import citas_validas, faithfulness, hechos_clave, media, metricas_retrieval
from evals.validate_dataset import cargar_dataset
from ingest.chunking import ESTRATEGIAS
from src import llm
from src.generator import format_context, generate_answer, is_refusal, load_prompt
from src.retriever import MODES, retrieve

RESULTS_DIR = Path("evals/results")
CACHE_PATH = "evals/cache/llm_cache.json"


def juzgar_faithfulness(pregunta: str, contexto: str, respuesta: str) -> float | None:
    """El juez recibe contexto y respuesta. La pregunta (v2) solo sirve para interpretar
    respuestas cortas; los datos tienen que estar respaldados por el contexto."""
    jp = load_prompt("judge")
    user = (jp["user"].replace("{question}", pregunta)
                      .replace("{context}", contexto)
                      .replace("{answer}", respuesta))
    salida = llm.complete(jp["system"], user, model=os.getenv("JUDGE_MODEL") or None,
                          json_mode=True, **jp["params"])
    return faithfulness(salida)


def diagnostico(r: dict) -> str:
    """¿Dónde está el problema? (tabla de la Clase 5)"""
    if r["recall"] < 1:
        return "retrieval"
    if r.get("rechazo"):
        return "generacion (rechazo indebido)"
    if r.get("faithfulness") is not None and r["faithfulness"] < 1:
        return "generacion (infiel al contexto)"
    if r.get("hechos") is not None and r["hechos"] < 1:
        return "generacion (incompleta/incorrecta)"
    return "ok"


def evaluar(strategy: str, mode: str, top_k: int, dataset: list[dict], con_generacion: bool) -> dict:
    filas = []
    for d in dataset:
        recuperados = retrieve(d["pregunta"], strategy, top_k, mode)
        fila = {"id": d["id"], "tipo": d["tipo"], "fuera": d["fuera_de_base"],
                "recuperados": [c["chunk_id"] for c in recuperados]}
        if not d["fuera_de_base"]:
            fila.update(metricas_retrieval([c["content"] for c in recuperados], d["evidencia"], top_k))
        if con_generacion:
            respuesta = generate_answer(d["pregunta"], recuperados)
            fila["respuesta"] = respuesta
            fila["rechazo"] = is_refusal(respuesta)
            if not fila["rechazo"]:
                fila["citas"] = citas_validas(respuesta, {c["chunk_id"] for c in recuperados})
                fila["hechos"] = hechos_clave(respuesta, d["hechos_clave"])
                fila["faithfulness"] = juzgar_faithfulness(d["pregunta"], format_context(recuperados), respuesta)
        if not d["fuera_de_base"]:
            fila["diagnostico"] = diagnostico(fila)
        filas.append(fila)
        print(f"  {d['id']} listo", end="\r", flush=True)
    return {"strategy": strategy, "mode": mode, "top_k": top_k, "filas": filas, "resumen": resumir(filas)}


def resumir(filas: list[dict]) -> dict:
    con = [f for f in filas if not f["fuera"]]
    fuera = [f for f in filas if f["fuera"]]
    s = {
        "n_con_evidencia": len(con), "n_fuera_de_base": len(fuera),
        "precision": media(f["precision"] for f in con),
        "recall": media(f["recall"] for f in con),
        "hit": media(float(f["hit"]) for f in con),
        "mrr": media(f["rr"] for f in con),
        "recall_completo": media(float(f["recall_completo"]) for f in con),
    }
    por_tipo = defaultdict(list)
    for f in con:
        por_tipo[f["tipo"]].append(f["recall"])
    s["recall_por_tipo"] = {t: media(v) for t, v in por_tipo.items()}
    if con and "rechazo" in con[0]:
        contestadas = [f for f in con if not f["rechazo"]]
        s["faithfulness"] = media(f["faithfulness"] for f in contestadas)
        s["faithfulness_sin_veredicto"] = sum(f["faithfulness"] is None for f in contestadas)
        s["hechos_clave"] = media(f["hechos"] for f in contestadas)
        total = sum(f["citas"]["total"] for f in contestadas)
        s["citas_validas"] = round(sum(f["citas"]["validas"] for f in contestadas) / total, 3) if total else None
        s["sin_citas"] = sum(f["citas"]["total"] == 0 for f in contestadas)
        s["rechazo_correcto"] = media(float(f["rechazo"]) for f in fuera)
        s["rechazo_indebido"] = media(float(f["rechazo"]) for f in con)
    return s


def fmt(v) -> str:
    return "  -  " if v is None else f"{v:.3f}"


def imprimir(res: dict) -> None:
    s = res["resumen"]
    print(f"\n=== {res['strategy']} | {res['mode']} | top_k={res['top_k']} "
          f"({s['n_con_evidencia']} preguntas con evidencia, {s['n_fuera_de_base']} fuera de la base) ===")
    print(f"RETRIEVAL   precision@k {fmt(s['precision'])} | recall@k {fmt(s['recall'])} | hit@k {fmt(s['hit'])} "
          f"| MRR {fmt(s['mrr'])} | recall completo {fmt(s['recall_completo'])}")
    print("            recall por tipo: " + " | ".join(f"{t} {fmt(v)}" for t, v in s["recall_por_tipo"].items()))
    if "faithfulness" in s:
        print(f"GENERACION  faithfulness {fmt(s['faithfulness'])} (sin veredicto: {s['faithfulness_sin_veredicto']}) "
              f"| hechos clave {fmt(s['hechos_clave'])} | citas válidas {fmt(s['citas_validas'])} (respuestas sin citas: {s['sin_citas']})")
        print(f"RECHAZO     correcto (fuera de la base) {fmt(s['rechazo_correcto'])} | indebido (con respuesta) {fmt(s['rechazo_indebido'])}")
    fallas = [f for f in res["filas"] if f.get("diagnostico") not in (None, "ok")]
    if fallas:
        print("DIAGNOSTICO " + " | ".join(f"{f['id']}: {f['diagnostico']}" for f in fallas))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Evals de Nubbix Assist (retrieval y generación por separado).")
    p.add_argument("--strategies", nargs="+", default=list(ESTRATEGIAS), choices=list(ESTRATEGIAS))
    p.add_argument("--modes", nargs="+", default=["hybrid"], choices=list(MODES))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--retrieval-only", action="store_true", help="No llama al LLM (solo métricas de retrieval).")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--limit", type=int, help="Solo las primeras N preguntas (prueba rápida).")
    args = p.parse_args()

    dataset = cargar_dataset()[: args.limit] if args.limit else cargar_dataset()
    if not args.retrieval_only and not args.no_cache:
        llm.enable_cache(CACHE_PATH)

    resultados = []
    t0 = time.time()
    for strategy in args.strategies:
        for mode in args.modes:
            print(f"Evaluando {strategy} | {mode} ...")
            res = evaluar(strategy, mode, args.top_k, dataset, not args.retrieval_only)
            imprimir(res)
            resultados.append(res)

    if len(resultados) > 1:
        print("\n=== COMPARACION (mismo dataset, mismo top_k) ===")
        print(f"{'estrategia':<10} {'modo':<8} {'prec@k':>7} {'rec@k':>7} {'hit@k':>7} {'MRR':>7} {'rec.compl':>10}")
        for r in resultados:
            s = r["resumen"]
            print(f"{r['strategy']:<10} {r['mode']:<8} {fmt(s['precision']):>7} {fmt(s['recall']):>7} "
                  f"{fmt(s['hit']):>7} {fmt(s['mrr']):>7} {fmt(s['recall_completo']):>10}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    salida = RESULTS_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    salida.write_text(json.dumps({
    "args": vars(args), "modelo": llm.MODEL,
    "juez": {"version": load_prompt("judge").get("version"),
             "modelo": os.getenv("JUDGE_MODEL") or llm.MODEL},
    "resultados": resultados}, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
