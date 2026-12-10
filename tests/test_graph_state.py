
"""
בדיקות יחידה למבנה המצב של הסוכן ב
LangGraph

הבדיקות מוודאות את תקינות אתחול המצב, ערכי ברירת המחדל
צבירת הודעות ועקבות, הפרדת מידע בין שיחות
ותאימות למנגנוני הכלים שפותחו באבן דרך 1

בשלב זה הבדיקות מתמקדות במבנה המצב וב-
Reducers בלבד,
ולא בהרצת הגרף או בשמירת מצב באמצעות 
Checkpointer

"""

import json
import operator
from copy import deepcopy
from typing import Annotated, get_args, get_origin, get_type_hints

import pytest
from jsonschema import ValidationError, validate

from src.graph_state import (
    DevTeamGraphState, create_graph_state, reduce_trace, reset_trace,
)
from src.mock_github import MockGitHubClient
from src.state import AgentState
from src.tools import TOOL_CONTRACTS, ToolDispatcher


def trace_event(event_id, event="tool_result"):
    """פונקציית עזר ליצירת אירוע דמה עבור בדיקות העקבות"""
    return {"event_id": event_id, "step": 2, "event": event,
            "result": {"status": "ok", "data": {"values": [1]}}}


# בדיקות אתחול המצב והגדרות ההרצה

def test_initial_state_matches_existing_defaults():
    """בודקת שערכי האתחול של הגרף תואמים למימוש הקיים מאבן דרך 1"""
    state = create_graph_state("user-1", "session-1")
    existing = AgentState("user-1", "session-1")

    assert state["user_id"] == existing.user_id
    assert state["session_id"] == existing.session_id
    assert state["run_policy"] == {"max_steps": existing.max_steps,
                                    "context_mode": "reduced"}
    assert state["steps_used"] == existing.steps_used == 0
    assert state["messages"] == existing.messages == []
    assert state["notes"] == existing.notes == {}
    assert state["pending_action"] is existing.pending_action is None
    assert state["approved_action"] is existing.approved_action is None
    assert state["required_tools"] == state["required_writes"] == state["trace"] == []
    assert state["status"] == "idle"

    # בתחילת שיחה טרם התקבלה החלטה או תוצאת כלי
    for field in ("decision", "last_tool_result", "source_issues", "final_message"):
        assert state[field] is None

    # מוודאים שכל השדות המוגדרים בסכמה קיימים במצב שנוצר
    assert set(state) == set(get_type_hints(DevTeamGraphState))


@pytest.mark.parametrize("mode", ["full", "reduced"])
@pytest.mark.parametrize("budget", [0, 8, 25])
def test_custom_policy_does_not_change_defaults(mode, budget):
    """בודקת שהגדרות מותאמות לשיחה אינן משנות את ברירות המחדל של שיחות אחרות"""
    selected = create_graph_state("u", "s", max_steps=budget, context_mode=mode)

    assert selected["run_policy"] == {"max_steps": budget, "context_mode": mode}
    assert create_graph_state("u", "other")["run_policy"] == {
        "max_steps": 25, "context_mode": "reduced"}


@pytest.mark.parametrize("budget", [-1, True, 1.5, "25", None])
def test_invalid_step_budget(budget):
    """בודקת שתקציב צעדים שאינו מספר שלם ואי-שלילי נדחה"""
    with pytest.raises(ValueError, match="max_steps"):
        create_graph_state("u", "s", max_steps=budget)


def test_invalid_context_mode():
    """בודקת שלא ניתן להגדיר מצב הקשר שאינו נתמך על ידי הסוכן"""
    with pytest.raises(ValueError, match="context_mode"):
        create_graph_state("u", "s", context_mode="summary")


# בדיקות צבירת הודעות באמצעות Reducer

def test_message_reducer_preserves_existing_format_and_order():
    """בודקת שהודעות חדשות מתווספות להיסטוריה מבלי לדרוס הודעות קיימות"""

    # שליפת ה-Reducer שהוגדר עבור שדה ההודעות בסכמת המצב
    annotation = get_type_hints(DevTeamGraphState, include_extras=True)["messages"]
    assert get_origin(annotation) is Annotated
    reducer = get_args(annotation)[1]
    assert reducer is operator.add

    existing = [{"role": "user", "content": "Plan project"}]
    delta = [{"role": "assistant", "content": "Reading issues"},
             {"role": "tool", "content": '{"status": "ok"}'}]

    before = deepcopy((existing, delta))
    result = reducer(existing, delta)

    # מוודאים שסדר ההודעות והמבנה הקיים נשמרים
    assert result == before[0] + before[1]
    assert all(set(message) == {"role", "content"} for message in result)

    # מוודאים שהפעולה אינה משנה את רשימות הקלט עצמן
    assert (existing, delta) == before
    assert result is not existing and result is not delta


# בדיקות צבירה, איפוס ותקינות של עקבות ההרצה

def test_trace_accumulation_deduplicates_replayed_events():
    """בודקת שאירוע שכבר תועד אינו מתווסף שוב לעקבות"""
    first, second = trace_event("r:1"), trace_event("r:2")

    result = reduce_trace([], [first, first])
    result = reduce_trace(result, [first, second])

    assert result == [first, second]

    # אירועים בעלי תוכן דומה אך מזהים שונים נשמרים כאירועים נפרדים
    assert reduce_trace(result, [second]) == result


def test_trace_reset_clears_old_request_and_allows_new_events():
    """בודקת שניתן לאפס את העקבות בתחילת בקשה חדשה ולתעד אירועים חדשים"""
    old = [trace_event("old:1")]
    command = reset_trace()
    cleared = reduce_trace(old, command)

    assert cleared == []
    assert reduce_trace(cleared, [trace_event("new:1")]) == [trace_event("new:1")]
    assert reduce_trace(cleared, command) == []

    # האיפוס אינו משנה את רשימת העקבות המקורית או את פקודת האיפוס
    assert old == [trace_event("old:1")]
    assert command == {"reset": True, "events": []}


def test_empty_trace_delta_does_not_reset():
    """בודקת שעדכון ללא אירועים חדשים אינו מוחק את העקבות הקיימים"""
    old = [trace_event("r:1")]
    assert reduce_trace(old, []) == old


def test_trace_rejects_conflicting_duplicate_id():
    """בודקת ששני אירועים בעלי אותו מזהה אך תוכן שונה גורמים לשגיאה"""
    with pytest.raises(ValueError, match="Conflicting"):
        reduce_trace([trace_event("r:1")], [trace_event("r:1", "stop")])


@pytest.mark.parametrize("update", [
    [{}], [{"event_id": ""}], [{"event_id": 1}], ["event"],
    {"reset": False, "events": []}, {"reset": True},
    {"reset": True, "events": "invalid"},
])
def test_trace_rejects_malformed_updates(update):
    """בודקת שעדכוני עקבות ופקודות איפוס במבנה לא תקין נדחים"""
    with pytest.raises(ValueError):
        reduce_trace([], update)


def test_trace_reducer_copies_nested_data():
    """בודקת ששינוי העקבות שהוחזרו אינו משפיע על נתוני המקור"""
    old, delta = [trace_event("r:1")], [trace_event("r:2")]
    snapshot = deepcopy((old, delta))

    result = reduce_trace(old, delta)

    # שינוי נתונים פנימיים ברשימה החדשה לצורך בדיקת העתקה עמוקה
    result[0]["result"]["data"]["values"].append(2)
    result[1]["result"]["data"]["values"].append(3)

    assert (old, delta) == snapshot
    assert reset_trace() is not reset_trace()


def test_only_accumulating_fields_have_reducers():
    """בודקת ש-Reducers מוגדרים רק לשדות שבהם נדרשת צבירת מידע"""
    hints = get_type_hints(DevTeamGraphState, include_extras=True)

    # רק הודעות ועקבות נצברים. יתר השדות מתעדכנים בהחלפת ערך
    assert {key for key, value in hints.items() if get_origin(value) is Annotated} == {
        "messages", "trace"}
    assert get_args(hints["trace"])[1] is reduce_trace


# בדיקות הפרדת מצב ושמירת מידע

@pytest.mark.parametrize("user,session", [("u", "other"), ("other", "s"), ("u", "s")])
def test_mutable_state_is_not_shared(user, session):
    """בודקת ששני מופעי מצב אינם חולקים רשימות או מילונים משותפים"""
    first = create_graph_state("u", "s")
    second = create_graph_state(user, session)
    snapshot = deepcopy(second)

    # משנים מידע במצב הראשון בלבד
    first["messages"].append({"role": "user", "content": "Private"})
    first["notes"]["current_request"] = {
        "user_message": "Private", "latest_tool_results": {}, "completed_writes": []}
    first["required_tools"].append("get_team_members")
    first["required_writes"].append({"tool_name": "create_github_issue", "inputs": {}})
    first["trace"].append(trace_event("r:1"))
    first["run_policy"]["max_steps"] = 1
    first["steps_used"] = 1
    first["pending_action"] = {"tool_name": "create_github_issue", "inputs": {}}

    # מוודאים שהמצב השני לא השתנה בעקבות השינויים במצב הראשון
    assert second == snapshot

    # מוודאים שגם האובייקטים עצמם נפרדים בזיכרון
    for field in ("messages", "notes", "required_tools", "required_writes", "trace", "run_policy"):
        assert first[field] is not second[field]


def test_state_round_trip_preserves_budget_approval_and_flat_notes():
    """בודקת שהמרת המצב ל-JSON ושחזורו אינם גורמים לאובדן מידע"""
    state = create_graph_state("u", "s", max_steps=8, context_mode="full")

    # מדמים בקשה שנעצרה לאחר שלושה צעדים לצורך קבלת אישור כתיבה
    state.update(steps_used=3, status="awaiting_approval", source_issues={"1": "Task"})
    state["pending_action"] = {"tool_name": "update_github_issue", "inputs": {
        "repo_owner": "owner", "repo_name": "demo", "issue_number": 1, "assignee": "dev-a"}}
    state["required_writes"] = [deepcopy(state["pending_action"])]
    state["required_tools"] = ["update_github_issue"]
    state["notes"] = {"availability": {"dev-a": 8}, "current_request": {
        "user_message": "Assign task", "latest_tool_results": {}, "completed_writes": []}}

    # המרת המצב ל-גיסון ושחזורו בחזרה למבנה פיתון
    restored = json.loads(json.dumps(state, allow_nan=False))

    assert restored == state
    assert restored["steps_used"] == 3

    # מוודאים שתקציב הצעדים שנותר נשמר לאחר השחזור
    assert restored["run_policy"]["max_steps"] - restored["steps_used"] == 5

    # מוודאים שמבנה הפתקים הקיים מאבן דרך 1 נשמר
    assert "saved" not in restored["notes"]

    # הבדיקה אינה מחליפה בדיקת עצירה וחידוש באמצעות Checkpointer


# בדיקות תאימות לכלים הקיימים מאבן דרך 1

@pytest.mark.parametrize("name", list(TOOL_CONTRACTS))
def test_existing_tool_contracts_remain_authoritative(name):
    """בודקת התאמה בין מבנה המצב החדש לחוזי הקלט והפלט של ששת הכלים"""

    # שומרים עותק של החוזים הקיימים לצורך השוואה בסוף הבדיקה
    contracts = deepcopy(TOOL_CONTRACTS)

    existing = AgentState("u", "s")
    dispatcher = ToolDispatcher(existing, MockGitHubClient(), ("owner", "demo"), {
        "project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]})

    # נתוני דמה של צוות ומשימות בפרויקט
    plan = {"team": [{"github_username": "dev-a", "available_hours": 8}],
            "tasks": [{"task_id": "t1", "title": "Build dashboard", "estimated_hours": 4}]}

    # הגדרת קלט תקין לכל אחד מששת הכלים
    inputs = {
        "get_github_issues": {"repo_owner": "owner", "repo_name": "demo"},
        "get_team_members": {"project_id": "p1"},
        "estimate_workload": plan,
        "validate_project_inputs": plan,
        "create_github_issue": {"repo_owner": "owner", "repo_name": "demo",
                                "title": "Build dashboard", "idempotency_key": "task-001"},
        "update_github_issue": {"repo_owner": "owner", "repo_name": "demo",
                                "issue_number": 1, "assignee": "dev-a"},
    }[name]

    # אימות הקלט והפלט בהתאם לחוזה הקיים של הכלי
    validate(inputs, TOOL_CONTRACTS[name]["input_schema"])
    result = dispatcher.execute(name, inputs)
    validate(result, TOOL_CONTRACTS[name]["output_schema"])

    # שמירת תוצאת הכלי והפעולה הממתינה לאישור במצב החדש
    state = create_graph_state("u", "s")
    state["last_tool_result"] = deepcopy(result)
    state["pending_action"] = deepcopy(existing.pending_action)

    # מוודאים שתוצאת הכלי נשמרת לאחר המרה ל-גיסון
    assert json.loads(json.dumps(state))["last_tool_result"] == result

    # מוודאים שחוזי הכלים לא השתנו במהלך הבדיקה
    assert TOOL_CONTRACTS == contracts

    # TypedDict אינו מחליף את אימות הקלט לפי החוזה
    # פרמטר שאינו מוגדר בחוזה חייב להידחות
    with pytest.raises(ValidationError):
        validate({**inputs, "unapproved_field": True}, TOOL_CONTRACTS[name]["input_schema"])
