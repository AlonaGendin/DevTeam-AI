"""

הדגמת שתי שיחות באותו סוכן עם שמירת מצב ומודל מדומה
התוצאות והאימותים מופקים בהרצה בלבד ללא כתיבת קובצי עקבות

"""

import json
from copy import deepcopy

from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel


def _context(project_id, login, hours, message, *, clarify=False):
    """

    יוצר נתוני דמה ומודל נפרדים לכל שיחה באמצעות הרכיבים הקיימים

    """
    decisions = [{"action": "tool", "tool_name": "get_team_members",
                  "inputs": {"project_id": project_id}}]
    if clarify:
        decisions.append({"action": "clarify", "message": "כמה שעות נדרשות ללוח הבקרה"})
    decisions.append({"action": "final", "message": f"הושלם הטיפול בבקשה {message}"})
    return GraphContext(
        request=GraphRequest(message, ("get_team_members",)),
        model=MockModel(decisions), client=MockGitHubClient(),
        allowed_repo=("test-owner", "demo"),
        project={"project_id": project_id, "members": [{"login": login, "hours": hours}]},
    )


def run_conversation_isolation_demo():
    """

    עוצר שיחה ראשונה מריץ שיחה שנייה ומחדש את הראשונה באותו מופע סוכן
    כל אימות מבוסס על המצב ונקודות השמירה שהתקבלו בפועל
    כישלון באימות עוצר את ההדגמה עם הסבר ואינו מוצג כהצלחה

    """
    agent = CheckpointedAgent()
    user_id = "demo-user"
    first_id, second_id = "isolation-first", "isolation-second"
    first = _context("project-first", "demo-first", 8, "לוח הבקרה", clarify=True)
    second = _context("project-second", "demo-second", 5, "דוח המלאי")
    snapshots, checks = [], []

    def verify(label, condition):
        """

        מתעד תוצאת אימות אמיתית ועוצר אם התנאי אינו מתקיים

        """
        checks.append({"אימות": label, "עבר": bool(condition)})
        if not condition:
            raise ValueError(label)

    def capture(stage, thread_id):
        """

        מצלם מצב מתוך נקודת השמירה של השיחה המבוקשת בלבד

        """
        state = agent.get_state(user_id=user_id, thread_id=thread_id)
        checkpoint = agent.get_checkpoints(user_id=user_id, thread_id=thread_id)[0]
        verify("נקודת השמירה שייכת לשיחה המבוקשת",
               checkpoint["config"]["configurable"]["thread_id"] == thread_id
               and state["session_id"] == thread_id and checkpoint["values"] == state)
        snapshots.append({"stage": stage, "thread_id": thread_id,
                          "state": deepcopy(state), "checkpoint": checkpoint})
        return state

    stopped = agent.run_request(
        user_id=user_id, thread_id=first_id, context=first, max_steps=8,
        context_mode="full", initial_notes={"נושא": "לוח הבקרה"},
    )
    waiting = capture("עצירת השיחה הראשונה", first_id)
    verify("השיחה הראשונה נעצרה לקבלת הבהרה",
           waiting["status"] == "needs_clarification"
           and snapshots[-1]["checkpoint"]["next"] == ["ask_user"]
           and bool(snapshots[-1]["checkpoint"]["interrupts"])
           and stopped["__interrupt__"][0].value == {"question": waiting["final_message"]})

    agent.run_request(
        user_id=user_id, thread_id=second_id, context=second, max_steps=6,
        context_mode="full", initial_notes={"נושא": "דוח המלאי"},
    )
    second_done = capture("השלמת השיחה השנייה בזמן ההמתנה", second_id)
    still_waiting = capture("השיחה הראשונה לאחר הרצת השנייה", first_id)
    verify("הרצת השיחה השנייה אינה משנה את מצב הראשונה", still_waiting == waiting)
    verify("השיחה השנייה הושלמה בזמן שהראשונה ממתינה", second_done["status"] == "completed")

    reply = "לוח הבקרה דורש ארבע שעות"
    agent.resume(user_id=user_id, thread_id=first_id, reply=reply, context=first)
    resumed = capture("חידוש והשלמת השיחה הראשונה", first_id)
    second_unchanged = capture("השיחה השנייה לאחר חידוש הראשונה", second_id)
    verify("חידוש השיחה הראשונה אינו משנה את מצב השנייה", second_unchanged == second_done)
    verify("החידוש שומר את ההודעות והפתקים של הראשונה",
           resumed["status"] == "completed" and resumed["notes"] == waiting["notes"]
           and resumed["messages"] == waiting["messages"] + [
               {"role": "user", "content": reply},
               {"role": "assistant", "content": resumed["final_message"]}])
    verify("התקציב ממשיך מהעצירה ללא איפוס",
           waiting["steps_used"] == 3 and resumed["steps_used"] == waiting["steps_used"] + 1
           and resumed["run_policy"] == waiting["run_policy"]
           and first.model.calls[-1]["context"]["remaining_steps"] == 4)
    verify("המודל בחידוש מקבל את ההודעות והפתקים השמורים",
           first.model.calls[-1]["context"]["messages"] == resumed["messages"][:-1]
           and first.model.calls[-1]["context"]["notes"] == waiting["notes"])

    for state, context, subject, foreign_subject, foreign_login in (
        (resumed, first, "לוח הבקרה", "דוח המלאי", "demo-second"),
        (second_done, second, "דוח המלאי", "לוח הבקרה", "demo-first"),
    ):
        expected = {"status": "ok", "data": {
            "members": context.project["members"], "missing_hours": []}, "error": None}
        entry = state["notes"]["current_request"]["latest_tool_results"]["get_team_members"]
        tool_messages = [json.loads(item["content"]) for item in state["messages"]
                         if item["role"] == "tool"]
        verify("הודעות הכלי והפתקים מכילים רק את תוצאת השיחה המתאימה",
               state["last_tool_result"] == expected and entry["result"] == expected
               and entry["inputs"] == {"project_id": context.project["project_id"]}
               and tool_messages == [{"tool_name": "get_team_members", "result": expected}]
               and state["notes"]["נושא"] == subject)
        for field in ("messages", "notes", "last_tool_result"):
            text = json.dumps(state[field], ensure_ascii=False)
            verify("אין מידע מהשיחה האחרת בשדה " + {
                "messages": "ההודעות", "notes": "הפתקים", "last_tool_result": "תוצאת הכלי",
            }[field], foreign_subject not in text and foreign_login not in text)

    return {"snapshots": snapshots, "checks": checks}
