"""Strict validation of a value against the JSON-schema subset tool
definitions use (stdlib only: jsonschema is not a dependency). `score
gen-evals` grades a model's tool call with it."""
from __future__ import annotations

import math
from collections.abc import Callable


class SchemaError(ValueError):
    """A value that does not satisfy its JSON schema."""


_TYPES: dict[str, Callable[[object], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(value: object, schema: dict, where: str = "$") -> None:
    """Strict validation for the JSON-schema subset tool definitions use:
    type, enum, properties / required / additionalProperties (default
    false: an unknown argument fails), items, min/max, min/maxLength,
    min/maxItems. Raises SchemaError naming the first violation."""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    if kinds and not any(_TYPES[k](value) for k in kinds):
        raise SchemaError(f"{where}: expected {kind}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{where}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        _validate_object(value, schema, where)
    elif isinstance(value, list):
        _validate_array(value, schema, where)
    else:
        _validate_scalar(value, schema, where)


def _validate_object(value: dict, schema: dict, where: str) -> None:
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in value:
            raise SchemaError(f"{where}: missing {key!r}")
    for key, sub in value.items():
        if key in props:
            validate(sub, props[key], f"{where}.{key}")
        elif schema.get("additionalProperties", False) is False:
            raise SchemaError(f"{where}: unexpected {key!r}")


def _validate_array(value: list, schema: dict, where: str) -> None:
    if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
        raise SchemaError(f"{where}: {len(value)} items")
    for i, sub in enumerate(value):
        validate(sub, schema.get("items", {}), f"{where}[{i}]")


def _validate_scalar(value: object, schema: dict, where: str) -> None:
    if isinstance(value, str) and not (schema.get("minLength", 0) <= len(value)
                                       <= schema.get("maxLength", math.inf)):
        raise SchemaError(f"{where}: length {len(value)}")
    if isinstance(value, int | float) and not isinstance(value, bool) and not (
            schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)):
        raise SchemaError(f"{where}: {value} out of range")
