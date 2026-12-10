"""

צמתים לגרף הראשוני, עם שימוש חוזר בלוגיקה מאבן דרך 1

מצב הגרף הוא מקור המצב היחיד
מתאמי הסוכן והנתב נוצרים כעותקים זמניים
בכל צומת ונזרקים לאחר החזרת עדכון חלקי.
הבהרה אנושית נעצרת בצומת ייעודי ללא ביצוע כתיבה

"""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass

from src.agent import ProjectManagerAgent
from src.graph_state import DevTeamGraphState, reset_trace
from src.model_schemas import InvalidModelOutput, validate_model_decision
from src.redaction import redact_secrets
from src.state import AgentState
from src.tools import ToolDispatcher, WRITE_NAMES, get_tool_contracts


@dataclass(frozen=True)
class GraphRequest:
    """בקשה ודרישות מהיישום בלבד; הצומת הראשון מצלם אותן לתוך המצב."""

    user_message: str
    required_tools: tuple = ()
    required_writes: tuple = ()


@dataclass(frozen=True)
class GraphContext:
    """תצורה ותלויות חיצוניות לכל הפעלה, שאינן נשמרות במצב הגרף.

    יש לספק מודל ולקוח מתאימים לשיחה. frozen אינו מקפיא אובייקטים פנימיים;
    המתאם מעתיק את נתוני הפרויקט והבקשה ואינו משנה אותם.
    """

    request: GraphRequest
    model: object
    client: object
    allowed_repo: tuple[str, str]
    project: dict
    existing_tasks_only: bool = False


class _InitializeOnlyAgent(ProjectManagerAgent):
    """משתמש באימות ובאתחול המקוריים בלי להפעיל את הלולאה המקורית."""

    def _loop(self):
        """עוצר אחרי run המקורי; הגרף אחראי לכל ההחלטות הבאות."""
        return self._result("running")


def _legacy_view(state, context, agent_type=ProjectManagerAgent):
    """בונה מתאם זמני ומנותק למנגנוני הזיכרון, ההרשאות וההשלמה הקיימים."""
    local = AgentState(
        user_id=state["user_id"], session_id=state["session_id"],
        max_steps=state["run_policy"]["max_steps"], steps_used=state["steps_used"],
        messages=deepcopy(state["messages"]), notes=deepcopy(state["notes"]),
        pending_action=deepcopy(state["pending_action"]),
        approved_action=deepcopy(state["approved_action"]),
    )
    dispatcher = ToolDispatcher(local, context.client, context.allowed_repo,
                                context.project, context.existing_tasks_only)
    # גשר מבודד לשדה הפרטי הקיים; אין נתב מתמשך עם עותק מצב נוסף.
    dispatcher._source_issues = deepcopy(state["source_issues"])
    agent = agent_type(dispatcher, context.model, state["run_policy"]["context_mode"])
    agent.required_tools = tuple(deepcopy(state["required_tools"]))
    agent.required_writes = tuple(deepcopy(state["required_writes"]))
    agent.last_tool_result = deepcopy(state["last_tool_result"])
    agent.active = state["status"] == "running"
    return agent


def _event(state, node, event, *, step=None, **details):
    """יוצר אירוע מסונן עם מזהה דטרמיניסטי עבור אותו מעבר ואותו מצב קלט.

    אורך ההיסטוריה מבדיל בין בקשות באותה שיחה; מספר הצעד מבדיל בין
    סיבובי הלולאה. אין UUID או זמן אקראי שעלולים להשתנות בשידור חוזר.
    """
    step = state["steps_used"] if step is None else step
    key = [state["user_id"], state["session_id"], len(state["messages"]),
           node, step, event]
    event_id = hashlib.sha256(json.dumps(key, ensure_ascii=True).encode()).hexdigest()
    return redact_secrets({"event_id": event_id, "node": node, "step": step,
                           "event": event, **deepcopy(details)})


def _budget_exhausted(state, node):
    """מחזיר עצירה מבוקרת ומנקה אישורים, לפי מדיניות הלולאה המקורית."""
    return {"status": "step_limit", "final_message": "Step budget exhausted.",
            "pending_action": None, "approved_action": None,
            "trace": [_event(state, node, "budget_exhausted")]}


def initialize_request(state: DevTeamGraphState, context: GraphContext) -> dict:
    """מאתחל בקשה חדשה תוך שמירת היסטוריה ופתקים כלליים.

    האימות והאיפוס נעשים באמצעות run המקורי עם לולאה מושבתת. קלט יישום
    שגוי או בקשה פעילה נדחים ב־ValueError לפני החלת עדכון לצומת.
    פעולה ממתינה אינה נמחקת ואינה נחשבת לאישור או לבקשה חדשה.
    """
    agent = _legacy_view(state, context, _InitializeOnlyAgent)
    request = context.request
    result = agent.run(request.user_message, request.required_tools, request.required_writes)
    if result["status"] == "awaiting_approval":
        return {"status": "awaiting_approval", "final_message": result["message"]}
    if result["status"] != "running":
        raise ValueError(result["message"])
    trace_reset = reset_trace()
    trace_reset["events"] = [_event(state, "initialize_request", "request_initialized", step=0)]
    return {
        "steps_used": 0, "status": "running", "decision": None,
        "notes": deepcopy(agent.state.notes),
        "messages": deepcopy(agent.state.messages[len(state["messages"]):]),
        "required_tools": list(agent.required_tools),
        "required_writes": deepcopy(list(agent.required_writes)),
        "last_tool_result": None, "source_issues": None, "final_message": None,
        "trace": trace_reset,
    }


def check_budget(state: DevTeamGraphState, context: GraphContext) -> dict:
    """בודק תקציב לפני המודל בלי לצרוך צעד עבור צומת הבקרה עצמו."""
    if state["steps_used"] >= state["run_policy"]["max_steps"]:
        return _budget_exhausted(state, "check_budget")
    return {"trace": [_event(state, "check_budget", "budget_available")]}


def call_model(state: DevTeamGraphState, context: GraphContext) -> dict:
    """בונה הקשר מלא או מצומצם, צורך צעד מודל ומאמת את ההחלטה המקורית."""
    agent = _legacy_view(state, context)
    agent.state.steps_used += 1
    step = agent.state.steps_used
    try:
        decision = redact_secrets(context.model.decide(agent._context(), get_tool_contracts()))
    except InvalidModelOutput:
        return {"steps_used": step, "status": "invalid_decision", "decision": None,
                "final_message": "Invalid model decision.",
                "trace": [_event(state, "call_model", "invalid_decision", step=step)]}
    except Exception as error:
        return {"steps_used": step, "status": "model_error", "decision": None,
                "final_message": "Model call failed.", "trace": [_event(
                    state, "call_model", "model_error", step=step,
                    error_type=type(error).__name__, error_code=getattr(error, "code", None))]}
    trace = [_event(state, "call_model", "model_decision", step=step, decision=decision)]
    try:
        validate_model_decision(decision)
    except InvalidModelOutput:
        return {"steps_used": step, "status": "invalid_decision", "decision": None,
                "final_message": "Invalid model decision.", "trace": trace}
    return {"steps_used": step, "decision": deepcopy(decision), "trace": trace}


def execute_tool(state: DevTeamGraphState, context: GraphContext) -> dict:
    """מפעיל את הנתב הקיים; כתיבה רק מבקשת אישור ואינה מבוצעת בגרף הזה."""
    decision = state["decision"]
    name, inputs = decision["tool_name"], decision["inputs"]
    needed = 2 if name in WRITE_NAMES else 1
    if state["run_policy"]["max_steps"] - state["steps_used"] < needed:
        return _budget_exhausted(state, "execute_tool")
    agent = _legacy_view(state, context)
    agent.state.steps_used += 1
    step = agent.state.steps_used
    agent.state.add_message("assistant", json.dumps(decision, ensure_ascii=False))
    trace = [_event(state, "execute_tool", "tool_call", step=step,
                    tool_name=name, inputs=inputs)]
    try:
        result = agent.dispatcher.execute(name, inputs)
    except Exception:
        return {"steps_used": step, "status": "tool_error",
                "final_message": "Tool execution failed.",
                "pending_action": None, "approved_action": None,
                "source_issues": deepcopy(agent.dispatcher._source_issues),
                "messages": deepcopy(agent.state.messages[len(state["messages"]):]),
                "trace": trace}
    # שימוש באותה מדיניות שמירת תוצאות: רק הצלחות נכנסות לפתקים.
    agent._save_tool_result(name, result, inputs)
    result = agent.last_tool_result
    trace.append(_event(state, "execute_tool", "tool_result", step=step,
                        tool_name=name, result=result))
    status, message = "running", None
    if result["status"] != "ok":
        if result["error"]["type"] == "approval_required" and agent.state.pending_action is not None:
            status, message = "awaiting_approval", agent._waiting()["message"]
        else:
            status, message = "tool_error", result["error"]["message"]
    return {
        "steps_used": step, "status": status, "final_message": message,
        "messages": deepcopy(agent.state.messages[len(state["messages"]):]),
        "notes": deepcopy(agent.state.notes), "last_tool_result": deepcopy(result),
        "pending_action": deepcopy(agent.state.pending_action),
        "approved_action": deepcopy(agent.state.approved_action),
        "source_issues": deepcopy(agent.dispatcher._source_issues), "trace": trace,
    }


def prepare_clarification(state: DevTeamGraphState, context: GraphContext) -> dict:
    """

    שומר את השאלה ואת אירוע הבקשה להבהרה לפני המעבר לצומת שעוצר
    ההפרדה מונעת רישום כפול כאשר צומת העצירה מתחיל מחדש בעת החידוש
    התקציב ותוצאות הכלים אינם משתנים

    """
    question = state["decision"]["message"]
    return {
        "status": "needs_clarification", "final_message": question,
        "messages": [{"role": "assistant", "content": question}],
        "trace": [_event(state, "prepare_clarification", "clarification_requested", question=question)],
    }


def ask_user(state: DevTeamGraphState, context: GraphContext) -> dict:
    """

    עוצר לקבלת תשובה אנושית ומחזיר עדכון רק לאחר תשובה תקינה
    לפני העצירה אין הוספת הודעות או עקבות ואין שינוי תקציב או הפעלת כלי
    לאחר החידוש נשמרת תשובה אחת והבקרה חוזרת לבדיקת התקציב

    """
    from langgraph.types import interrupt

    reply = interrupt({"question": state["decision"]["message"]})
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("A nonempty clarification reply is required.")
    reply = redact_secrets(reply)
    return {
        "status": "running", "decision": None, "final_message": None,
        "messages": [{"role": "user", "content": reply}],
        "trace": [_event(state, "ask_user", "clarification_received", reply=reply)],
    }


def finalize(state: DevTeamGraphState, context: GraphContext) -> dict:
    """מסיים באופן מבוקר ובודק השלמה רק כאשר המודל הכריז final.

    המתנה לאישור שומרת את הפעולה, התוצאות והתקציב ללא הודעת היסטוריה
    נוספת, בדומה למימוש הקיים. אין כאן נקודת חידוש פעילה בשלב זה.
    """
    status, message = state["status"], state["final_message"]
    trace = []
    if status == "running":
        decision = state["decision"]
        status = {"final": "completed", "clarify": "needs_clarification",
                  "out_of_scope": "out_of_scope"}[decision["action"]]
        message = decision["message"]
        if status == "completed":
            agent = _legacy_view(state, context)
            missing, writes = agent._missing_required_tools(), agent._missing_required_writes()
            if missing or writes:
                status = "incomplete"
                message = "Required tools not completed: " + ", ".join(missing)
                if writes:
                    message += f"; required writes remaining: {len(writes)}"
                trace.append(_event(state, "finalize", "completion_check_failed",
                                    missing_required_tools=missing, missing_required_writes=writes))
    message = redact_secrets(message)
    trace.append(_event(state, "finalize", "stop", status=status, message=message))
    update = {"status": status, "final_message": message, "trace": trace}
    if status != "awaiting_approval":
        update["messages"] = [{"role": "assistant", "content": message}]
    return update
