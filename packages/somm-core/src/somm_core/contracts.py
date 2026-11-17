"""Reference-free output contracts.

A workload's declared ``output_schema`` *is* its contract. This module checks
one response against it without a gold answer: the contract says what a correct
answer must satisfy, so a pass or fail needs nothing else.

Two shapes, both plain JSON Schema so nothing new is stored:

* **Text contract** -- ``{"type": "string", "enum": ["SAME", "DIFFERENT"]}``
  (also ``pattern``, ``minLength``, ``maxLength``). The whole response, trimmed,
  is the value. ``"match": "contains"`` is not JSON Schema and is not supported:
  a contract that needs the answer to be found inside prose is not a contract
  worth grading, declare the label.
* **JSON contract** -- any schema whose ``type`` is ``object`` or ``array``. The
  response goes through ``extract_json`` (fences, prose around the JSON) and the
  value is validated.

The validator is a deliberately small subset (type, enum, const, required,
properties, additionalProperties=false, items, min/max, minLength/maxLength,
pattern, minItems/maxItems). A keyword outside it is reported in
``unchecked`` rather than silently passed, so a contract never looks stricter
than it is.

This module never derives a schema from responses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from somm_core.parse import extract_json, strip_think_block

_CHECKED = {
    "type", "enum", "const", "required", "properties", "additionalProperties",
    "items", "minimum", "maximum", "minLength", "maxLength", "pattern",
    "minItems", "maxItems", "description", "title", "default", "$schema",
    "$id", "examples",
}

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


@dataclass(frozen=True, slots=True)
class ContractResult:
    ok: bool
    failures: list[str] = field(default_factory=list)
    #: Schema keywords this checker does not enforce.
    unchecked: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "failures": self.failures, "unchecked": self.unchecked}


def declared(schema: Any) -> bool:
    """True when ``schema`` is a usable contract (not None, ``{}`` or ``null``)."""
    return isinstance(schema, dict) and bool(schema)


def is_text_contract(schema: dict) -> bool:
    t = schema.get("type")
    if t == "string":
        return True
    return t is None and ("enum" in schema or "const" in schema) and all(
        isinstance(v, str) for v in schema.get("enum", [schema.get("const", "")])
    )


def check_contract(schema: Any, text: str | None) -> ContractResult:
    """Check one response against a declared contract. No gold answer needed."""
    if not declared(schema):
        raise ValueError("no contract declared")
    unchecked: list[str] = []
    _collect_unchecked(schema, "$", unchecked)
    if text is None or not text.strip():
        return ContractResult(False, ["empty response"], unchecked)
    if is_text_contract(schema):
        value: Any = strip_think_block(text).strip()
    else:
        value = extract_json(text)
        if value is None:
            return ContractResult(False, ["response is not parseable JSON"], unchecked)
    failures: list[str] = []
    _validate(schema, value, "$", failures)
    return ContractResult(not failures, failures, unchecked)


def _collect_unchecked(schema: Any, path: str, out: list[str]) -> None:
    if not isinstance(schema, dict):
        return
    for key, sub in schema.items():
        if key not in _CHECKED:
            out.append(f"{path}.{key}")
        elif key == "properties" and isinstance(sub, dict):
            for name, s in sub.items():
                _collect_unchecked(s, f"{path}.{name}", out)
        elif key == "items":
            _collect_unchecked(sub, f"{path}[]", out)


def _validate(schema: dict, value: Any, path: str, out: list[str]) -> None:
    t = schema.get("type")
    if t is not None:
        names = t if isinstance(t, list) else [t]
        if not any(n in _TYPES and _TYPES[n](value) for n in names):
            out.append(f"{path}: expected {'|'.join(map(str, names))}, got {type(value).__name__}")
            return
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} not in enum")
    if "const" in schema and value != schema["const"]:
        out.append(f"{path}: {value!r} != const")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            out.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            out.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{path}: does not match pattern")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            out.append(f"{path}: above maximum")
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                out.append(f"{path}: missing required {name!r}")
        props = schema.get("properties", {})
        for name, sub in props.items():
            if name in value and isinstance(sub, dict):
                _validate(sub, value[name], f"{path}.{name}", out)
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    out.append(f"{path}: unexpected property {name!r}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            out.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            out.append(f"{path}: more than {schema['maxItems']} items")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value):
                _validate(schema["items"], item, f"{path}[{i}]", out)


__all__ = ["ContractResult", "check_contract", "declared", "is_text_contract"]
