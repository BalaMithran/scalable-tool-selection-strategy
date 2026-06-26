import hashlib
import json

import redis
from openai import OpenAI

from app.config import settings

_client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None
_redis = redis.from_url(settings.redis_url)


def _key(text: str) -> str:
    h = hashlib.sha256(f"{settings.embed_model}:{text}".encode()).hexdigest()
    return f"emb:{h}"


def embed(text: str) -> list[float]:
    return embed_batch([text])[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch, using Redis as a persistent cache so eval reruns are free."""
    out: list[list[float] | None] = [None] * len(texts)
    misses: list[int] = []
    for i, t in enumerate(texts):
        cached = _redis.get(_key(t))
        if cached:
            out[i] = json.loads(cached)
        else:
            misses.append(i)

    if misses:
        if _client is None:
            raise RuntimeError("OPENAI_API_KEY not set; cannot compute embeddings.")
        # OpenAI accepts up to 2048 inputs per call.
        for chunk_start in range(0, len(misses), 2048):
            idxs = misses[chunk_start:chunk_start + 2048]
            resp = _client.embeddings.create(
                model=settings.embed_model,
                input=[texts[i] for i in idxs],
            )
            for j, item in zip(idxs, resp.data):
                vec = item.embedding
                out[j] = vec
                _redis.set(_key(texts[j]), json.dumps(vec))

    return out  # type: ignore[return-value]
