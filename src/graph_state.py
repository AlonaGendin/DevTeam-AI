"""

הגדרת מבנה המצב של הסוכן ב
LangGraph

המצב מכיל את המידע הנדרש לניהול ההרצה
לשמירתה ולהמשכה לאחר עצירה

המודל, החיבור ל-גיטהב והגדרות ההרשאות
מנוהלים מחוץ למצב הגרף

TypedDict 
מגדיר את מבנה הנתונים הצפוי
אך אינו מחליף את מנגנוני אימות הנתונים
שפיתחנו באבן דרך 1

"""

import operator
from copy import deepcopy
from typing import Annotated, Literal, TypeAlias, TypedDict, Union


# אין לשכפל כאן את סכמות הקלט והפלט של הכלים. המבנים הגמישים שומרים
# את הנתונים כפי שאומתו בחוזים הקיימים, לרבות שדות ייחודיים לכל כלי
JSONValue: TypeAlias = Union[
    None, bool, int, float, str, list["JSONValue"], dict[str, "JSONValue"]
]
JSONObject: TypeAlias = dict[str, JSONValue]
TraceEvent: TypeAlias = JSONObject


class Message(TypedDict):
    role: Literal["user", "assistant", "tool"]
    content: str


class ToolAction(TypedDict):
    tool_name: str
    inputs: JSONObject


class RunPolicy(TypedDict):
    # צילום התצורה לבקשה, בחידוש אין לטעון מחדש את ברירות המחדל
    max_steps: int
    context_mode: Literal["full", "reduced"]


RunStatus: TypeAlias = Literal[
    "idle", "running", "awaiting_approval", "completed",
    "needs_clarification", "out_of_scope", "incomplete",
    "approval_rejected", "step_limit", "invalid_decision",
    "model_error", "tool_error",
]


class TraceReset(TypedDict):
    """עדכון בקרה לאיפוס, המצב הנשמר עצמו נשאר רשימת אירועים"""

    reset: Literal[True]
    events: list[TraceEvent]


def reset_trace() -> TraceReset:
    """מחזיר עדכון לאיפוס בתחילת בקשה חדשה בלבד, ולא בחידוש הרצה"""
    return {"reset": True, "events": []}


def reduce_trace(
    current: list[TraceEvent], update: list[TraceEvent] | TraceReset
) -> list[TraceEvent]:
    """צובר רק אירועים חדשים, או מאפס במפורש, בלי לשנות את הקלט

    כל אירוע מכיל event_id יציב וייחודי בבקשה, למשל request-id:node:1.
    המזהה נוצר אצל יצרן האירוע ונשמר בעדכון, אין ליצור מזהה חדש ב־Reducer.
    שידור חוזר של אותו מזהה ואותו תוכן אינו מוסיף אירוע. אותו מזהה עם
    תוכן שונה הוא שגיאה. שני אירועים אמיתיים בעלי תוכן דומה יקבלו מזהים
    שונים, ולכן שניהם יישמרו. שאר שדות האירוע נשמרים ללא שינוי.

    עדכון רגיל הוא רשימת התוספות בלבד. [] אינו מאפס. reset_trace() הוא
    עדכון בקרה פנימי שיש להפיק בגבול בקשה חדשה, בנפרד מצומת interrupt.
    יש לשמור על סדר עדכונים סדרתי, איפוס וצבירה אינם פעולות חילופיות.
    """
    if isinstance(update, dict):
        if set(update) != {"reset", "events"} or update["reset"] is not True:
            raise ValueError("Invalid trace reset update.")
        events = update["events"]
        previous = []
    else:
        events = update
        previous = current
    if not isinstance(previous, list) or not isinstance(events, list):
        raise ValueError("Trace events must be lists.")

    result = []
    seen = {}
    for event in previous + events:
        if not isinstance(event, dict):
            raise ValueError("A trace event must be an object.")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("A trace event requires a nonempty event_id.")
        if event_id in seen:
            if seen[event_id] != event:
                raise ValueError("Conflicting trace events share an event_id.")
            continue
        copied = deepcopy(event)
        seen[event_id] = copied
        result.append(copied)
    return result


class DevTeamGraphState(TypedDict):
    user_id: str
    session_id: str
    run_policy: RunPolicy

    # שדות ללא Annotated מתעדכנים בהחלפה, לרבות מונה הצעדים והאישור.
    steps_used: int
    status: RunStatus
    messages: Annotated[list[Message], operator.add]

    # המבנה הקיים נשמר: current_request ופתקים כלליים באותה רמה.
    # גם completed_writes נשאר בתוך notes, מעדכנים עותק של notes בשלמותו.
    notes: dict[str, JSONValue]
    required_tools: list[str]
    required_writes: list[ToolAction]
    decision: JSONObject | None
    pending_action: ToolAction | None
    approved_action: ToolAction | None
    last_tool_result: JSONObject | None
    source_issues: dict[str, str] | None
    trace: Annotated[list[TraceEvent], reduce_trace]
    final_message: str | None


def create_graph_state(
    user_id: str,
    session_id: str,
    *,
    max_steps: int = 25,
    context_mode: Literal["full", "reduced"] = "reduced",
) -> DevTeamGraphState:
    """יוצר מצב חדש ועצמאי לשיחה, אינו פונקציית חידוש או איפוס בקשה.

    כמו בבניית AgentState, notes מתחיל ריק. current_request ייווצר
    בעת התחלת בקשה עתידית באותו מבנה שהלולאה הקיימת יוצרת כיום.
    מזהי הבעלות מתקבלים מהיישום, הפונקציה אינה מאמתת זהות או הרשאות.
    בחידוש ייטען המצב מה־Checkpointer, כולל steps_used והאישור הממתין.
    """
    if context_mode not in ("full", "reduced"):
        raise ValueError("context_mode must be full or reduced.")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer.")
    return {
        "user_id": user_id,
        "session_id": session_id,
        "run_policy": {"max_steps": max_steps, "context_mode": context_mode},
        "steps_used": 0,
        "status": "idle",
        "messages": [],
        "notes": {},
        "required_tools": [],
        "required_writes": [],
        "decision": None,
        "pending_action": None,
        "approved_action": None,
        "last_tool_result": None,
        "source_issues": None,
        "trace": [],
        "final_message": None,
    }
