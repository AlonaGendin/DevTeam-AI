"""

סכמות לפלטי המודל, הרשאות וסכמות קלטי הכלים נאכפות בנפרד בנתב

"""

import json
from jsonschema import Draft202012Validator, ValidationError


NONBLANK = {"type": "string", "pattern": r"\S"}
DECISION_SCHEMA = {
    "oneOf": [
        {
            "type": "object",
            "properties": {"action": {"const": "tool"}, "tool_name": NONBLANK,
                           "inputs": {"type": "object"}},
            "required": ["action", "tool_name", "inputs"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action": {"enum": ["final", "clarify", "out_of_scope"]},
                           "message": NONBLANK},
            "required": ["action", "message"],
            "additionalProperties": False,
        },
    ],
}
CONTEXT_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": NONBLANK, "estimated_hours": {"type": "number", "exclusiveMinimum": 0}},
            "required": ["title", "estimated_hours"], "additionalProperties": False,
        }},
        "team": {"type": "object", "propertyNames": NONBLANK,
                 "additionalProperties": {"type": "number", "minimum": 0}},
        "required_hours": {"type": "number", "minimum": 0},
        "available_hours": {"type": "number", "minimum": 0},
        "remaining_hours": {"type": "number"},
        "capacity_sufficient": {"type": "boolean"},
    },
    "required": ["tasks", "team", "required_hours", "available_hours", "remaining_hours", "capacity_sufficient"],
    "additionalProperties": False,
}
_DECISION_VALIDATOR = Draft202012Validator(DECISION_SCHEMA)
_ANSWER_VALIDATOR = Draft202012Validator(CONTEXT_ANSWER_SCHEMA)


class InvalidModelOutput(ValueError):
    """חריגה ללא שיקוף התוכן שנדחה, כדי שלא לחשוף מידע רגיש."""


def parse_model_json(text):
    def reject_constant(value):
        raise InvalidModelOutput("Model JSON must not contain non-finite numbers.")
    return json.loads(text, parse_constant=reject_constant)


def validate_model_decision(value):
    try:
        _DECISION_VALIDATOR.validate(value)
    except ValidationError:
        raise InvalidModelOutput("Model decision does not match its JSON Schema.") from None


def validate_context_answer(value):
    try:
        _ANSWER_VALIDATOR.validate(value)
    except ValidationError:
        raise InvalidModelOutput("Context answer does not match its JSON Schema.") from None
