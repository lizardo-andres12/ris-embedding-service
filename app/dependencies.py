from functools import lru_cache

from fastapi import Request


@lru_cache
def get_embedder(request: Request):
    return request.app.state.embedder

