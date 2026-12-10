"""

בניית גרף עם לולאת מודל–כלים ו
Checkpointer
 אופציונלי, ללא 
 interrupt

"""

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.graph_state import DevTeamGraphState
from src.graph_nodes import (
    GraphContext, initialize_request, check_budget, call_model, execute_tool, finalize,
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


def _with_context(function):
    """מחבר צומת רגיל לתלויות ההפעלה של LangGraph בלי לשמור אותן במצב."""
    def node(state: DevTeamGraphState, runtime: Runtime[GraphContext]) -> dict:
        """מעביר לצומת את המצב ואת ההקשר של ההפעלה הנוכחית בלבד."""
        return function(state, runtime.context)
    node.__name__ = function.__name__
    node.__doc__ = function.__doc__
    return node


def build_graph(*, recursion_limit: int = 1000, checkpointer=None):
    """בונה ומהדר גרף לשימוש עם context=GraphContext בכל invoke.

    מגבלת המסגרת היא רשת ביטחון נפרדת מתקציב הצעדים העסקי. ברירת
    המחדל גבוהה מספיק לתקציב הרגיל של 25 פעולות ולצמתי הבקרה הנוספים.
    אין להעביר אישורים ב־context; בגרסה זו אין מסלול לביצוע כתיבה.
    ברירת המחדל אינה שומרת מצב, לשמירת התאימות לממשק הקיים.
    לשיחות שמורות עם בדיקת בעלות יש להשתמש במעטפת CheckpointedAgent.
    """
    builder = StateGraph(DevTeamGraphState, context_schema=GraphContext)
    for function in (initialize_request, check_budget, call_model, execute_tool, finalize):
        builder.add_node(function.__name__, _with_context(function))
    builder.add_edge(START, "initialize_request")
    builder.add_conditional_edges("initialize_request", route_status, AFTER_INITIALIZE)
    builder.add_conditional_edges("check_budget", route_status, AFTER_BUDGET)
    builder.add_conditional_edges("call_model", route_model, AFTER_MODEL)
    builder.add_conditional_edges("execute_tool", route_status, AFTER_TOOL)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer).with_config({"recursion_limit": recursion_limit})
