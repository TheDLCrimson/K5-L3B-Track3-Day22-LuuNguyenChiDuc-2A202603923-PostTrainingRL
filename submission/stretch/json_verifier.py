"""S3: accepts only a reply that is exactly {"net_quantity": <integer>}."""

import json

import pytest

from rlvr.verifiers import verify_integer


def _unique_keys(pairs):
    # json.loads would silently keep the last of two equal keys.
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _integer(digits):
    if digits == "-0":
        raise ValueError("-0 is not a canonical integer")
    return int(digits)


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if truncated is not False:
        return 0.0
    try:
        reply = json.loads(text, object_pairs_hook=_unique_keys, parse_int=_integer)
    except (TypeError, ValueError, RecursionError):
        return 0.0
    if not isinstance(reply, dict) or set(reply) != {"net_quantity"} or type(reply["net_quantity"]) is not int:
        return 0.0
    return verify_integer(str(reply["net_quantity"]), answer)


@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 12}', "12"),
    (' {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_accepts_correct_reply(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 5, "net_quantity": 12}', "12"),
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),
    ('{"net_quantity": 12.0}', "12"),
    ('{"net_quantity": "12"}', "12"),
    ('{"net_quantity": -0}', "0"),
    ('{"net_quantity": 12, "unit": "box"}', "12"),
    ('[{"net_quantity": 12}]', "12"),
    ('Đáp số: {"net_quantity": 12}', "12"),
    (None, "12"),
])
def test_rejects(text, answer):
    assert verify_json(text, answer) == 0.0


def test_rejects_truncated_reply():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
