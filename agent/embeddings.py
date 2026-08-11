import hashlib
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .text import tokenize

DEFAULT_DIM = 256


def embed_tokens(tokens: list[str], dim: int = DEFAULT_DIM) -> list[float]:
    """本地哈希向量，确定性、可离线。"""
    if not tokens:
        return [0.0] * dim

    vector = [0.0] * dim
    for token in tokens:
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], 'big') % dim
        sign = 1 if (digest[4] & 1) == 0 else -1
        vector[idx] += sign

    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


def embed_text(text: str, settings: dict | None = None) -> list[float]:
    """按配置生成向量：默认 auto，有 key 用 API，否则本地。"""
    settings = settings or {}
    provider = (
        settings.get('embedding_provider')
        or os.environ.get('EMBEDDING_PROVIDER', 'auto')
    ).lower()
    api_key = settings.get('openai_api_key') or os.environ.get('OPENAI_API_KEY', '')

    if provider == 'openai' or (provider == 'auto' and api_key):
        return openai_embed(text, settings, api_key)
    return embed_tokens(tokenize(text))


def openai_embed(text: str, settings: dict, api_key: str = '') -> list[float]:
    """调用 OpenAI 兼容的 /embeddings 接口。"""
    if not api_key:
        raise RuntimeError('未设置 OPENAI_API_KEY，无法使用 openai embedding')

    base_url = (
        settings.get('openai_base_url')
        or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    ).rstrip('/')
    model = (
        settings.get('embedding_model')
        or os.environ.get('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
    )

    body = json.dumps({'model': model, 'input': text}).encode('utf-8')
    request = Request(
        f'{base_url}/embeddings',
        data=body,
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
        },
    )

    try:
        with urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'OpenAI embeddings 请求失败 ({exc.code}): {detail[:300]}') from exc
    except URLError as exc:
        raise RuntimeError(f'OpenAI embeddings 网络错误: {exc.reason}') from exc

    return payload['data'][0]['embedding']
