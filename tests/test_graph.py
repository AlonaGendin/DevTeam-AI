"""

בדיקות גרף אמיתי עם מודל ולקוח מדומים, להרצה בקולאב בלבד

אין מפתח 
API 
או גישה לרשת 
אין לדלג על כשל ייבוא מקומי ולהציגו כהצלחה

"""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.agent import ProjectManagerAgent
from src.graph import build_graph
from src.graph_nodes import GraphContext, GraphRequest, initialize_request
from src.graph_state import create_graph_state
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.state import AgentState
from src.tools import TOOL_CONTRACTS, ToolDispatcher
from src.write_tools import validate_project_inputs


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
PLAN = {"team": [{"github_username": "dev-a", "available_hours": 8}],
        "tasks": [{"task_id": "1", "title": "Build dashboard", "estimated_hours": 4}]}
CREATE = {**REPO, "title": "Build dashboard", "idempotency_key": "task-001"}
UPDATE = {**REPO, "issue_number": 1, "assignee": "dev-a"}


def tool(name, inputs):
    """יוצר החלטת כלי מדומה בפורמט המקורי."""
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def final():
    """יוצר החלטת סיום מדומה ללא קריאת שירות חיצוני."""
    return {"action": "final", "message": "Done"}


def make_context(decisions, *, required_tools=(), required_writes=(),
                 request="Plan project", fail_once=False, existing_tasks_only=False):
    """מקצה מודל, לקוח ונתוני פרויקט עצמאיים לכל בדיקה או שיחה."""
    return GraphContext(
        request=GraphRequest(request, required_tools, required_writes),
        model=MockModel(decisions), client=MockGitHubClient(fail_once=fail_once),
        allowed_repo=("test-owner", "demo"), project=deepcopy(PROJECT),
        existing_tasks_only=existing_tasks_only,
    )


def invoke(context, *, max_steps=25, mode="reduced"):
    """מריץ את הגרף האמיתי עם מצב חדש ותקציב מפורש."""
    return build_graph().invoke(
        create_graph_state("user-1", "session-1", max_steps=max_steps, context_mode=mode),
        context=context,
    )


def test_success_path_uses_all_four_nonwriting_tools():
    """בודקת לולאת מודל–כלים, תצפיות, השלמה וספירת תשעה צעדים."""
    names = ("get_github_issues", "get_team_members", "validate_project_inputs", "estimate_workload")
    context = make_context([
        tool(names[0], REPO), tool(names[1], {"project_id": "p1"}),
        tool(names[2], PLAN), tool(names[3], PLAN), final(),
    ], required_tools=names)
    result = invoke(context)
    assert result["status"] == "completed"
    assert result["steps_used"] == 9
    assert set(result["notes"]["current_request"]["latest_tool_results"]) == set(names)
    assert result["final_message"] == "Done"
    assert len(context.model.calls) == 5
    assert context.model.calls[-1]["context"]["missing_required_tools"] == []
    assert set(result["messages"][-1]) == {"role", "content"}
    assert {event["node"] for event in result["trace"]} == {
        "initialize_request", "check_budget", "call_model", "execute_tool", "finalize"}
    assert len({event["event_id"] for event in result["trace"]}) == len(result["trace"])


@pytest.mark.parametrize("budget", [0, 1, 2, 4, 25])
def test_budget_exhaustion_matches_legacy_step_count(budget):
    """בודקת עצירה בתקציב, כולל תקציב ברירת המחדל מעבר ל־25 צמתי גרף."""
    decisions = [tool("get_github_issues", REPO)] * 30
    context = make_context(decisions)
    result = invoke(context, max_steps=budget)
    legacy_state = AgentState("user-1", "session-1", max_steps=budget)
    legacy = ProjectManagerAgent(ToolDispatcher(
        legacy_state, MockGitHubClient(), context.allowed_repo, PROJECT), MockModel(decisions))
    expected = legacy.run(context.request.user_message)
    assert result["status"] == expected["status"] == "step_limit"
    assert result["steps_used"] == expected["steps_used"] == budget
    assert result["messages"] == legacy.state.messages
    assert result["pending_action"] is result["approved_action"] is None
    assert context.client.calls == legacy.dispatcher.client.calls


def test_permanent_tool_failure_stops_without_another_model_call():
    """בודקת ששגיאת פלט מכלי נשמרת כתצפית ומסיימת את הבקשה."""
    context = make_context([tool("get_github_issues", REPO), final()])
    context.client.list_issues = Mock(return_value=[{"id": 0}])
    result = invoke(context)
    assert result["status"] == "tool_error"
    assert result["steps_used"] == 2
    assert result["last_tool_result"]["error"]["type"] == "invalid_output"
    assert result["notes"]["current_request"]["latest_tool_results"] == {}
    assert len(context.model.calls) == 1
    context.client.list_issues.assert_called_once()


def test_transient_read_failure_retries_inside_existing_tool():
    """בודקת שניסיון חוזר זמני נשאר בתוך כלי הקריאה ואינו צורך צעד סוכן נוסף."""
    context = make_context([tool("get_github_issues", REPO), final()], fail_once=True)
    result = invoke(context)
    assert result["status"] == "completed"
    assert result["steps_used"] == 3
    assert context.client.calls == 2


@pytest.mark.parametrize("name,inputs", [
    ("create_github_issue", CREATE), ("update_github_issue", UPDATE),
])
def test_writes_only_request_approval_and_never_execute(name, inputs):
    """בודקת שלשני כלי הכתיבה נשמרת פעולה ממתינה ללא שינוי במאגר."""
    context = make_context([tool(name, inputs), final()], required_tools=(name,))
    context.client.create_issue = Mock(wraps=context.client.create_issue)
    context.client.update_issue = Mock(wraps=context.client.update_issue)
    before = deepcopy(context.client.issues)
    result = invoke(context)
    assert result["status"] == "awaiting_approval"
    assert result["steps_used"] == 2
    assert result["pending_action"] == {"tool_name": name, "inputs": inputs}
    assert result["approved_action"] is None
    assert result["last_tool_result"]["error"]["type"] == "approval_required"
    assert result["notes"]["current_request"]["completed_writes"] == []
    assert context.client.issues == before
    assert len(context.model.calls) == 1
    context.client.create_issue.assert_not_called()
    context.client.update_issue.assert_not_called()


def test_insufficient_write_budget_does_not_request_approval():
    """בודקת ששומרים מראש צעד לבקשת אישור וצעד נוסף לביצוע עתידי."""
    context = make_context([tool("create_github_issue", CREATE)])
    result = invoke(context, max_steps=2)
    assert result["status"] == "step_limit"
    assert result["steps_used"] == 1
    assert result["pending_action"] is None
    assert context.client.issues == {}


@pytest.mark.parametrize("decision,error_type", [
    (tool("get_github_issues", {**REPO, "repo_name": "forbidden"}), "permission_denied"),
    (tool("create_github_issue", {**CREATE, "assignee": "outsider"}), "permission_denied"),
    (tool("get_team_members", {"project_id": "p1", "user_id": "other"}), "invalid_input"),
])
def test_dispatcher_permissions_and_schemas_are_preserved(decision, error_type):
    """בודקת שהגרף אינו עוקף הגבלת מאגר, חברות בצוות או סכמות קלט."""
    context = make_context([decision])
    result = invoke(context)
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == error_type
    assert result["pending_action"] is None
    assert context.client.issues == {}
    assert context.client.calls == 0


def test_required_tools_and_exact_writes_cannot_be_skipped():
    """בודקת שהכרזת final אינה מחליפה כלי נדרש או כתיבה מדויקת שלא הושלמה."""
    context = make_context([final()], required_tools=("get_team_members",),
                           required_writes=({"tool_name": "update_github_issue", "inputs": UPDATE},))
    result = invoke(context)
    assert result["status"] == "incomplete"
    event = next(e for e in result["trace"] if e["event"] == "completion_check_failed")
    assert event["missing_required_tools"] == ["get_team_members"]
    assert event["missing_required_writes"] == list(context.request.required_writes)


def test_invalid_validation_result_does_not_satisfy_completion(monkeypatch):
    """מדמה פלט תקין בחוזה עם valid=False ומוודאת שאינו משלים את דרישת האימות."""
    result = validate_project_inputs(PLAN)
    result["data"]["valid"] = False
    monkeypatch.setattr("src.tools.validate_project_inputs", Mock(return_value=result))
    context = make_context([tool("validate_project_inputs", PLAN), final()],
                           required_tools=("validate_project_inputs",))
    assert invoke(context)["status"] == "incomplete"


@pytest.mark.parametrize("action,status", [
    ("clarify", "needs_clarification"), ("out_of_scope", "out_of_scope"),
])
def test_controlled_stop_retains_model_question_or_message(action, status):
    """בודקת סיום מבוקר עם שאלת הבהרה או הודעה מחוץ לתחום, ללא interrupt."""
    context = make_context([{"action": action, "message": "More details needed"}])
    result = invoke(context)
    assert result["status"] == status
    assert result["decision"]["message"] == result["final_message"] == "More details needed"
    assert result["steps_used"] == 1


def test_invalid_model_decision_is_rejected_before_tools():
    """בודקת אימות החלטת מודל ושמירת הזהות שבחר היישום."""
    context = make_context([{**tool("get_github_issues", REPO), "user_id": "attacker"}])
    result = invoke(context)
    assert result["status"] == "invalid_decision"
    assert result["user_id"] == "user-1"
    assert context.client.calls == 0


def test_model_exception_is_a_controlled_failure():
    """בודקת שכשל בקריאת המודל מסיים עם model_error בלי לחשוף את תוכן החריגה."""
    context = make_context([])
    context.model.decide = Mock(side_effect=RuntimeError("private provider details"))
    result = invoke(context)
    assert result["status"] == "model_error"
    assert result["steps_used"] == 1
    assert "private provider details" not in str(result)
    assert context.client.calls == 0


def test_invalid_request_is_rejected_without_mutating_input_state():
    """בודקת שימוש באימות הבקשה המקורי לפני איפוס מצב או היסטוריה."""
    state = create_graph_state("u", "s")
    state["notes"] = {"private": {"values": [1]}}
    snapshot = deepcopy(state)
    context = make_context([], required_tools=("not_an_approved_tool",))
    with pytest.raises(ValueError, match="Invalid required tools"):
        initialize_request(state, context)
    assert state == snapshot
    assert context.model.calls == []


@pytest.mark.parametrize("mode", ["full", "reduced"])
def test_new_request_preserves_history_notes_and_context_policy(mode):
    """בודקת איפוס נתוני בקשה ועקבות תוך שימור היסטוריה ופתקים כלליים."""
    state = create_graph_state("user-1", "session-1", context_mode=mode)
    state["messages"] = [{"role": "user", "content": f"Old {i}"} for i in range(6)]
    state["notes"] = {"private": {"values": [1]}, "current_request": {
        "user_message": "Old request", "latest_tool_results": {"old": {}}, "completed_writes": []}}
    state["trace"] = [{"event_id": "old", "step": 0, "event": "old"}]
    state["source_issues"] = {"99": "Old task"}
    snapshot = deepcopy(state)
    context = make_context([final()])
    result = build_graph().invoke(state, context=context)
    assert state == snapshot
    assert result["messages"][:6] == snapshot["messages"]
    assert result["notes"]["private"] == {"values": [1]}
    assert result["notes"]["current_request"]["latest_tool_results"] == {}
    assert result["source_issues"] is None
    assert all(e["event_id"] != "old" for e in result["trace"])
    seen = context.model.calls[0]["context"]
    assert len(seen["messages"]) == (7 if mode == "full" else 4)
    assert seen["notes"]["current_request"]["user_message"] == context.request.user_message


def test_source_issues_survive_between_tool_nodes():
    """בודקת שהנתב הזמני מקבל את מקורות המשימות מהגרף בכל צומת מחדש."""
    context = make_context([tool("get_github_issues", REPO),
                            tool("validate_project_inputs", PLAN), final()],
                           existing_tasks_only=True)
    context.client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Build dashboard", "assignee": None}
    result = invoke(context)
    assert result["status"] == "completed"
    assert result["source_issues"] == {"1": "Build dashboard"}


def test_shared_compiled_graph_does_not_mix_conversation_state():
    """בודקת שאפשר להשתמש באותו גרף עם מצבים ותלויות שיחה נפרדים."""
    graph = build_graph()
    first_context = make_context([final()], request="First private request")
    second_context = make_context([final()], request="Second private request")
    first = graph.invoke(create_graph_state("u", "s1"), context=first_context)
    snapshot = deepcopy(first)
    second = graph.invoke(create_graph_state("u", "s2"), context=second_context)
    assert first == snapshot
    assert second["notes"]["current_request"]["user_message"] == "Second private request"
    assert "First private request" not in str(second_context.model.calls)
    second["notes"]["current_request"]["completed_writes"].append({"demo": True})
    assert first["notes"]["current_request"]["completed_writes"] == []


def test_trace_ids_are_stable_for_identical_runs():
    """בודקת שמזהי האירועים יציבים כאשר המצב וההחלטות המדומות זהים."""
    first = invoke(make_context([tool("get_team_members", {"project_id": "p1"}), final()]))
    second = invoke(make_context([tool("get_team_members", {"project_id": "p1"}), final()]))
    assert first["trace"] == second["trace"]


def test_pending_action_cannot_be_overwritten_by_a_new_request():
    """בודקת שהתחלה נוספת אינה מוחקת פעולה ממתינה ואינה מבצעת אותה."""
    context = make_context([tool("create_github_issue", CREATE)])
    state = invoke(context)
    original = deepcopy(state)
    update = initialize_request(state, make_context([], request="Approve automatically"))
    assert state == original
    assert update["status"] == "awaiting_approval"
    assert "pending_action" not in update
    assert "steps_used" not in update


def test_tool_contract_registry_is_unchanged():
    """בודקת שהרצת הגרף אינה משנה את חוזי ששת הכלים המקוריים."""
    snapshot = deepcopy(TOOL_CONTRACTS)
    context = make_context([final()])
    invoke(context)
    assert TOOL_CONTRACTS == snapshot
    assert len(context.model.calls[0]["tools"]) == 6
