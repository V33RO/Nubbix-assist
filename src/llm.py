"""Cliente LLM (OpenAI): generación y juez. Con caché opcional en disco para los evals."""
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
_client = None
_cache = None
_cache_path = None


def enable_cache(path: str) -> None:
    """Guarda cada respuesta en disco, indexada por (modelo, prompts): re-correr no vuelve a pagar."""
    global _cache, _cache_path
    _cache_path = Path(path)
    _cache_path.parent.mkdir(parents=True, exist_ok=True)
    _cache = json.loads(_cache_path.read_text(encoding="utf-8")) if _cache_path.exists() else {}


def _call(model, system, user, temperature, max_tokens, json_mode) -> str:
    global _client
    if _client is None:
        _client = OpenAI()  # lee OPENAI_API_KEY del entorno
    kwargs = dict(
        model=model,
        max_completion_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        r = _client.chat.completions.create(temperature=temperature, **kwargs)
    except BadRequestError as e:
        if "temperature" not in str(e):
            raise
        r = _client.chat.completions.create(**kwargs)  # modelos que solo admiten el valor por defecto
    return (r.choices[0].message.content or "").strip()


def complete(system: str, user: str, temperature: float = 0.0, max_tokens: int = 500,
             model: str | None = None, json_mode: bool = False) -> str:
    model = model or MODEL
    clave = hashlib.sha256(json.dumps([model, system, user, json_mode], ensure_ascii=False).encode()).hexdigest()
    if _cache is not None and clave in _cache:
        return _cache[clave]
    salida = _call(model, system, user, temperature, max_tokens, json_mode)
    if _cache is not None and salida:
        _cache[clave] = salida
        _cache_path.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")
    return salida
