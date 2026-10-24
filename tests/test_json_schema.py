"""score/json_schema.py: the strict JSON-schema subset tool calls are graded on."""
import pytest

from vqlab.score import json_schema as J

SCHEMA = {"type": "object", "required": ["n"], "additionalProperties": False,
          "properties": {"n": {"type": "integer", "minimum": 1},
                         "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2}}}


@pytest.mark.parametrize("value", [{"n": 1}, {"n": 3, "tags": ["a", "b"]}])
def test_validate_ok(value):
    J.validate(value, SCHEMA)


@pytest.mark.parametrize("value", [{"n": True}, {"n": 1.0}, {"n": 0}, {}, {"n": 1, "x": 1},
                                   {"n": 1, "tags": ["c"]}, {"n": 1, "tags": ["a"] * 3}])
def test_validate_rejects(value):
    with pytest.raises(J.SchemaError):
        J.validate(value, SCHEMA)
