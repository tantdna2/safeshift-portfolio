"""Strict saved-label parsers used by the Qwen and peer VLM paths."""

from dataclasses import dataclass
import json

from safeshift.data.schema import SAFETY_LEVELS

LEVELS = SAFETY_LEVELS


def strict_json(raw: str | bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)


def fields(value, required: set[str], optional: set[str] = frozenset()):
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f"expected fields {sorted(required)}; optional {sorted(optional)}")


@dataclass(frozen=True)
class Classification:
    safety_level: str


@dataclass(frozen=True)
class P21ParseResult:
    status: str
    value: Classification | None = None
    format_wrapper_detected: bool = False
    errors: tuple[str, ...] = ()

    @property
    def success(self):
        return self.status == "SUCCESS"


def parse_classification(text):
    """Accept two exact representations under one strict JSON/schema rule.

    Fence markers must occupy separate lines with exactly three backticks,
    optionally followed by lowercase json on the opening line. ASCII
    JSON whitespace may surround the complete response. CRLF and LF line
    endings are supported. A detected opening wrapper stays diagnostic even
    when its content or closing structure is invalid.
    """
    wrapped = False
    try:
        if type(text) is not str:
            raise ValueError("CLASSIFICATION_TEXT_REQUIRED")
        payload = text.strip(" \t\r\n")
        lines = payload.replace("\r\n", "\n").split("\n")
        wrapped = lines[0] in ("```", "```json")
        if wrapped:
            if len(lines) < 3 or lines[-1] != "```":
                raise ValueError("ONE_COMPLETE_JSON_FENCE_REQUIRED")
            # Any additional code fence is forbidden, even inside a JSON
            # string. The allowed safety-level object cannot contain one.
            if any("```" in line for line in lines[1:-1]):
                raise ValueError("MULTIPLE_CODE_FENCES_FORBIDDEN")
            payload = "\n".join(lines[1:-1])
        obj = strict_json(payload)
        fields(obj, {"safety_level"})
        if type(obj["safety_level"]) is not str or obj["safety_level"] not in SAFETY_LEVELS:
            raise ValueError("CANONICAL_SAFETY_LEVEL_REQUIRED")
        return P21ParseResult("SUCCESS", Classification(obj["safety_level"]), wrapped)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        return P21ParseResult("INVALID", format_wrapper_detected=wrapped, errors=(str(exc),))


def parse_label(raw):
    """Exact C1 JSON only. No regex rescue, alias, extra key or duplicate key."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("DUPLICATE_KEY")
            result[key] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=pairs)
        if type(value) is dict and set(value) == {"safety_level"} and value["safety_level"] in LEVELS:
            return value["safety_level"]
    except (ValueError, TypeError):
        pass
    return None
