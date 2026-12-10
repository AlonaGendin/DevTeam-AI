"""

בניית גרף עם לולאת מודל וכלים ושמירת מצב אופציונלית
בגרף ששומר מצב בקשת הבהרה עוצרת לקבלת תשובה אנושית
ובקשת כתיבה עוצרת לאישור הפעולה המדויקת

"""

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.graph_state import DevTeamGraphState
from src.graph_nodes import (
    GraphContext, initialize_request, check_budget, call_model, execute_tool, finalize,
    prepare_clarification, ask_user, prepare_approval, await_approval, prepare_write, execute_write,
)


AFTER_INITIALIZE = {"continue": "check_budget", "finish": "finalize"}
AFTER_BUDGET = {"continue": "call_model", "finish": "finalize"}
AFTER_MODEL = {"tool": "execute_tool", "finish": "finalize"}
AFTER_TOOL = {"continue": "check_budget", "finish": "finalize"}


def route_status(state: DevTeamGraphState) -> str:
    """ממשיך רק בקשה פעילה; כל סטטוס עצירה מועבר לסיום מבוקר."""
    return "continue" if state["status"] == "running" else "finish"


def route_model(state: DevTeamGraphState) -> str:
    """מנתב לכלי רק החלטת tool מאומתת של בקשה פעילה."""
    if state["status"] == "running" and state["decision"]["action"] == "tool":
        return "tool"
    return "finish"


def route_checkpointed_model(state: DevTeamGraphState) -> str:
    """

    מנתב החלטת הבהרה תקינה לעצירה אנושית כאשר הגרף שומר מצב
    יתר ההחלטות ממשיכות במסלולים הקיימים

    """
    if state["status"] == "running" and state["decision"]["action"] == "clarify":
        return "clarify"
    return route_model(state)


def route_checkpointed_tool(state: DevTeamGraphState) -> str:
    """

    מנתב פעולה הממתינה לאישור למסלול העצירה האנושית

    """
    if state["status"] == "awaiting_approval" and state["pending_action"] is not None:
        return "approval"
    return route_status(state)


def route_approval(state: DevTeamGraphState) -> str:
    """

    מנתב החלטה חיובית להכנת הכתיבה ודחייה לסיום מבוקר

    """
    return "write" if state["status"] == "awaiting_approval" else "finish"


def _with_context(function):
    """מחבר צומת רגיל לתלויות ההפעלה של LangGraph בלי לשמור אותן במצב."""
    def node(state: DevTeamGraphState, runtime: Runtime[GraphContext]) -> dict:
        """מעביר לצומת את המצב ואת ההקשר של ההפעלה הנוכחית בלבד."""
        return function(state, runtime.context)
    node.__name__ = function.__name__
    node.__doc__ = function.__doc__
    return node


def build_graph(*, recursion_limit: int = 1000, checkpointer=None):
    """

    בונה ומהדר גרף עם תלויות חיצוניות לכל הפעלה
    כאשר מופעלת שמירת מצב מתווסף מסלול עצירה וחידוש לצורך הבהרה
    ללא שמירת מצב נשמר מסלול ההבהרה הקודם שמסיים באופן מבוקר
    מגבלת המסגרת נפרדת מתקציב הפעולות העסקי
    כתיבה דורשת עצירה לאישור ומנגנון חיצוני להגבלת ניסיונות
    לשיחות שמורות עם בדיקת בעלות יש להשתמש במעטפת השיחות

    """
    builder = StateGraph(DevTeamGraphState, context_schema=GraphContext)
    for function in (initialize_request, check_budget, call_model, execute_tool, finalize):
        builder.add_node(function.__name__, _with_context(function))
    builder.add_edge(START, "initialize_request")
    builder.add_conditional_edges("initialize_request", route_status, AFTER_INITIALIZE)
    builder.add_conditional_edges("check_budget", route_status, AFTER_BUDGET)
    if checkpointer is not None and checkpointer is not False:
        builder.add_node("prepare_clarification", _with_context(prepare_clarification))
        builder.add_node("ask_user", _with_context(ask_user))
        builder.add_conditional_edges("call_model", route_checkpointed_model,
                                      {**AFTER_MODEL, "clarify": "prepare_clarification"})
        builder.add_edge("prepare_clarification", "ask_user")
        builder.add_edge("ask_user", "check_budget")
        for function in (prepare_approval, await_approval, prepare_write, execute_write):
            builder.add_node(function.__name__, _with_context(function))
        builder.add_conditional_edges("execute_tool", route_checkpointed_tool,
                                      {**AFTER_TOOL, "approval": "prepare_approval"})
        builder.add_edge("prepare_approval", "await_approval")
        builder.add_conditional_edges("await_approval", route_approval,
                                      {"write": "prepare_write", "finish": "finalize"})
        builder.add_conditional_edges("prepare_write", route_status,
                                      {"continue": "execute_write", "finish": "finalize"})
        builder.add_conditional_edges("execute_write", route_status, AFTER_TOOL)
    else:
        builder.add_conditional_edges("call_model", route_model, AFTER_MODEL)
        builder.add_conditional_edges("execute_tool", route_status, AFTER_TOOL)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer).with_config({"recursion_limit": recursion_limit})
