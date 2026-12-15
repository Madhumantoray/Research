"""Tests for the search cache key.

The ranking weight (lambda_param) changes the response, so it has to be part of
the key; otherwise a request with a new weight is served the cached response
from the previous one.
"""

from app.services.cache_service import CacheService

cache = CacheService()


def key(**overrides):
    kwargs = dict(
        query="quantum computing",
        language="en",
        offset=0,
        limit=20,
        lambda_param=0.65,
    )
    kwargs.update(overrides)
    return cache.make_search_key(**kwargs)


def test_same_request_produces_the_same_key():
    assert key() == key()


def test_lambda_param_is_part_of_the_key():
    assert key(lambda_param=0.65) != key(lambda_param=0.2)


def test_lambda_param_is_rounded_so_noise_does_not_miss_the_cache():
    assert key(lambda_param=0.65) == key(lambda_param=0.6500000000000001)
    assert key(lambda_param=0.65) == key(lambda_param=0.65004)
    assert key(lambda_param=0.65) != key(lambda_param=0.651)


def test_query_language_and_pagination_change_the_key():
    base = key()
    assert key(query="quantum chemistry") != base
    assert key(language="es") != base
    assert key(offset=20) != base
    assert key(limit=10) != base


def test_search_and_translation_keys_do_not_collide():
    assert key(query="https://example.com/paper", language="en") != cache.make_translation_key(
        url="https://example.com/paper", language="en"
    )
