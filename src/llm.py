"""Cliente LLM (OpenAI). Un solo punto de entrada para generación y, más adelante, para el juez."""
import os

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
_client = None


def complete(system: str, user: str, temperature: float = 0.0, max_tokens: int = 2000) -> str:
    global _client
    if _client is None:
        _client = OpenAI()  # lee OPENAI_API_KEY del entorno
    kwargs = dict(
        model=MODEL,
        max_completion_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    try:
        r = _client.chat.completions.create(temperature=temperature, **kwargs)
    except BadRequestError as e:
        if "temperature" not in str(e):
            raise
        r = _client.chat.completions.create(**kwargs)  # modelos que solo admiten el valor por defecto
    return (r.choices[0].message.content or "").strip()