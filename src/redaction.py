"""

סינון בסיסי של סודות בתוכן ובדוחות; אינו תחליף לניהול סודות והרשאות

"""

import json
import os
from pathlib import Path
import re


REDACTED = "[REDACTED]"
_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{15,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(r"-----BEGIN (?P<kind>(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY)-----"
               r".*?-----END (?P=kind)-----", re.DOTALL),
]
_FIELDS = {"api_key", "apikey", "access_token", "auth_token", "refresh_token",
           "token", "password", "passwd", "secret_key", "authorization"}
_ASSIGNMENT = re.compile(
    r'''(?i)(\b(?:[A-Za-z][A-Za-z0-9]*_)*(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|password|passwd|secret[_-]?key)\b["']?\s*[:=]\s*["']?)([A-Za-z0-9_./+=-]{8,})'''
)
_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9_./+=-]{8,}")
_URL_CREDENTIALS = re.compile(r"(https?://)[^\s/:\"<>]+:[^\s/@\"<>]+@")
_ENV_NAME = re.compile(r"(?i)(?:^|_)(?:API_KEY|TOKEN|PASSWORD|SECRET|SECRET_KEY)$")


def redact_secrets(value):
    """מחזיר עותק מסונן של טקסט או מבנה נתונים, ללא שינוי המקור."""
    if isinstance(value, str):
        # גם ערך מוגדר ללא קידומת מוכרת מסונן. אין טעינה של קובצי env כאן.
        secrets = {v for k, v in os.environ.items() if _ENV_NAME.search(k) and len(v) >= 8}
        for secret in sorted(secrets, key=len, reverse=True):
            value = value.replace(secret, REDACTED)
        for pattern in _PATTERNS:
            value = pattern.sub(REDACTED, value)
        value = _ASSIGNMENT.sub(lambda m: m.group(1) + REDACTED, value)
        value = _BEARER.sub(lambda m: m.group(1) + REDACTED, value)
        return _URL_CREDENTIALS.sub(lambda m: m.group(1) + REDACTED + "@", value)
    if isinstance(value, dict):
        return {redact_secrets(k): (
            REDACTED if isinstance(k, str) and (k.casefold().replace("-", "_") in _FIELDS
                                               or _ENV_NAME.search(k))
            and isinstance(v, str) and v else redact_secrets(v)
        ) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value


def write_trace(path, report):
    """סינון נוסף בגבול כתיבת דוח JSON, גם עבור בקשה או נתוני לקוח גולמיים."""
    content = json.dumps(redact_secrets(report), ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
