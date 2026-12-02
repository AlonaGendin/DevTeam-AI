import json
from jsonschema import validate, ValidationError


WRITE_RESPONSE_ERROR = "Invalid client response; the write may already have occurred. Verify its outcome before requesting a new approval."
TRANSIENT_ERROR_TYPES = {"timeout", "connection_error", "transient_failure"}


def json_error(error_type, message):
    return {"status": "error", "data": None, "error": {
        "type": error_type, "message": message, "retryable": False,
    }}


def is_json_data(value):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def validate_tool_output(result, schema, error_type="invalid_output", message=None):
    if not is_json_data(result):
        return json_error(error_type, message or "Tool output must contain only valid JSON values.")
    try:
        validate(instance=result, schema=schema)
    except ValidationError as error:
        return json_error(error_type, message or error.message)
    return result


def is_transient_error(error):
    error_type = getattr(error, "error_type", None)
    return (isinstance(error, (TimeoutError, ConnectionError))
            or isinstance(error_type, str) and error_type in TRANSIENT_ERROR_TYPES)


def client_error_type(error):
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, ConnectionError):
        return "connection_error"
    error_type = getattr(error, "error_type", None)
    return error_type if isinstance(error_type, str) else "invalid_output"
