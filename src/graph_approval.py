"""

קישור החלטה אנושית לפעולה שמורה והגבלת ניסיון כתיבה לפעם אחת לכל אישור
רישום הניסיונות הוא הגנה חיצונית בזיכרון ואינו חלק מתמונות המצב
אין כאן תחליף לאימות זהות או להרשאות הכלים

"""

import json
from copy import deepcopy
from threading import Lock

from src.tool_validation import is_json_data


def same_action(first, second) -> bool:
    """

    משווה פעולות במדויק בלי להתייחס לערך בוליאני ולמספר כאילו היו זהים

    """
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    if not is_json_data(first) or not is_json_data(second):
        return False
    try:
        return json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(second, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def current_approval(state) -> dict:
    """

    שולף עותק של בקשת האישור האחרונה מהעקבות של הבקשה הנוכחית

    """
    for event in reversed(state["trace"]):
        if event["event"] == "approval_requested":
            return {"approval_id": event["approval_id"], "action": deepcopy(event["action"])}
    raise ValueError("No approval request is recorded.")


def validate_approval_reply(state, reply) -> dict:
    """

    מאמת החלטה בוליאנית מפורשת והתאמה למזהה ולפעולה הממתינה
    הממשק המהימן חייב לבדוק גם בעלות על השיחה ועצירה אמיתית

    """
    if not isinstance(reply, dict) or set(reply) != {"approval_id", "action", "approved"}:
        raise ValueError("Invalid approval reply.")
    if type(reply["approved"]) is not bool:
        raise ValueError("Approval must be a boolean.")
    request = current_approval(state)
    if (not isinstance(reply["approval_id"], str)
            or reply["approval_id"] != request["approval_id"]
            or not same_action(reply["action"], request["action"])
            or not same_action(request["action"], state["pending_action"])):
        raise ValueError("Approval does not match the pending action.")
    return deepcopy(reply)


def approved_request(state) -> dict:
    """

    מאמת שקיימת החלטה אנושית חיובית עבור הפעולה הממתינה הנוכחית

    """
    request = current_approval(state)
    for event in reversed(state["trace"]):
        if event["event"] == "human_decision" and event.get("approval_id") == request["approval_id"]:
            reply = validate_approval_reply(state, {
                **request, "action": event["action"], "approved": event["approved"],
            })
            if reply["approved"] is True:
                return reply
            break
    raise ValueError("Matching human approval is required.")


class WriteOnceGuard:
    """

    מגביל ניסיון כתיבה לפעם אחת לכל מזהה אישור באותו מנהל שיחות
    המזהה מסומן לפני הקריאה החיצונית ולא נמחק גם כאשר הקריאה נכשלת
    אובדן התהליך מאבד גם את הרישום ואין תמיכה בשחזורו מאחסון קבוע

    """

    def __init__(self):
        """

        יוצר רישום פרטי ונעילה להגבלת ניסיונות מקבילים

        """
        self._attempted = set()
        self._lock = Lock()

    def claim(self, approval_id: str) -> bool:
        """

        מסמן ניסיון לפני ביצועו ומחזיר שקר אם אותו אישור כבר נוצל לניסיון

        """
        with self._lock:
            if approval_id in self._attempted:
                return False
            self._attempted.add(approval_id)
            return True
