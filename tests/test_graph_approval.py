"""

בדיקות אישור אנושי וכתיבה מדומה באמצעות גרף אמיתי
אין גישה לרשת או כתיבה למאגר אמיתי והבדיקות מיועדות לקולאב

"""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.agent import ProjectManagerAgent
from src.graph_approval import current_approval
from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest, execute_write
from src.graph_state import create_graph_state
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.state import AgentState
from src.tools import ToolDispatcher


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}


def make_context(name):
    """

    יוצר פעולה מדויקת ותלויות מדומות עם בדיקת השלמת הכתיבה

    """
    if name == "create_github_issue":
        inputs = {**REPO, "title": "Build dashboard", "assignee": "dev-a", "idempotency_key": "task-001"}
    else:
        inputs = {**REPO, "issue_number": 1, "assignee": "dev-a"}
    action = {"tool_name": name, "inputs": inputs}
    client = MockGitHubClient()
    if name == "update_github_issue":
        client.issues[("test-owner", "demo", 1)] = {
            "issue_id": 1, "title": "Existing task", "assignee": None}
        client.next_issue_number = 2
    client.create_issue = Mock(wraps=client.create_issue)
    client.update_issue = Mock(wraps=client.update_issue)
    context = GraphContext(
        request=GraphRequest("Apply exact write", (name,), (deepcopy(action),)),
        model=MockModel([{"action": "tool", **deepcopy(action)}, {"action": "final", "message": "Done"}]),
        client=client, allowed_repo=("test-owner", "demo"), project=deepcopy(PROJECT),
    )
    return action, context


@pytest.fixture(params=["create_github_issue", "update_github_issue"])
def write_case(request):
    """

    מריץ כל תרחיש בנפרד עבור שני כלי הכתיבה

    """
    return make_context(request.param)


def method_for(action, context):
    """

    מחזיר את פעולת הלקוח המדומה כדי לבדוק את מספר ניסיונות הכתיבה

    """
    return context.client.create_issue if action["tool_name"] == "create_github_issue" else context.client.update_issue


def start(agent, context, *, user_id="u", thread_id="t", max_steps=25):
    """

    מתחיל בקשה ומחזיר את מטען העצירה האמיתי שמוצג למשתמש

    """
    result = agent.run_request(user_id=user_id, thread_id=thread_id, context=context, max_steps=max_steps)
    return result["__interrupt__"][0].value


def answer(agent, context, payload, *, approved=True, user_id="u", thread_id="t"):
    """

    מדמה החלטה מפורשת מהממשק עם המזהה והפעולה שהוצגו בו

    """
    return agent.resume_approval(user_id=user_id, thread_id=thread_id,
                                 approval_id=payload["approval_id"], action=deepcopy(payload["action"]),
                                 approved=approved, context=context)


def test_interrupt_displays_exact_action_and_stable_saved_identifier(write_case):
    """

    בודקת עצירה לפני כתיבה והצגת הפעולה והמזהה שנשמרו במצב

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    saved = agent.get_state(user_id="u", thread_id="t")
    assert payload["action"] == action
    assert isinstance(payload["approval_id"], str) and payload["approval_id"]
    assert current_approval(saved) == payload
    assert saved["pending_action"] == action
    assert saved["approved_action"] is None
    assert saved["status"] == "awaiting_approval"
    assert saved["steps_used"] == 2
    assert len(context.model.calls) == 1
    method_for(action, context).assert_not_called()


def test_approval_executes_once_and_matches_legacy_behavior(write_case):
    """

    בודקת כתיבה אחת והתאמה ללולאה המקורית בצעדים בהודעות ובתוצאות

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    result = answer(agent, context, payload)
    assert result["status"] == "completed"
    assert result["steps_used"] == 4
    assert result["pending_action"] is result["approved_action"] is None
    assert len(result["notes"]["current_request"]["completed_writes"]) == 1
    method_for(action, context).assert_called_once()
    _, legacy_context = make_context(action["tool_name"])
    legacy = ProjectManagerAgent(ToolDispatcher(
        AgentState("u", "t"), legacy_context.client, legacy_context.allowed_repo, legacy_context.project),
        legacy_context.model)
    legacy.run(legacy_context.request.user_message,
               legacy_context.request.required_tools, legacy_context.request.required_writes)
    expected = legacy.resume(True)
    assert result["steps_used"] == expected["steps_used"]
    assert result["messages"] == legacy.state.messages
    assert result["notes"] == legacy.state.notes
    assert result["last_tool_result"] == legacy.last_tool_result
    assert context.client.issues == legacy_context.client.issues
    assert sum(event["event"] == "human_decision" for event in result["trace"]) == 1
    assert len({event["event_id"] for event in result["trace"]}) == len(result["trace"])


def test_rejection_finishes_without_write_or_extra_step(write_case):
    """

    בודקת שדחייה מנקה את הפעולה ומסיימת ללא כתיבה וללא צעד נוסף

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    result = answer(agent, context, payload, approved=False)
    assert result["status"] == "approval_rejected"
    assert result["steps_used"] == 2
    assert result["pending_action"] is result["approved_action"] is None
    assert result["notes"]["current_request"]["completed_writes"] == []
    assert len(context.model.calls) == 1
    method_for(action, context).assert_not_called()


@pytest.mark.parametrize("approved", [None, 0, 1, "true", "false", {}, []])
def test_nonboolean_decision_does_not_consume_waiting_approval(write_case, approved):
    """

    בודקת שרק ערך בוליאני מפורש מתקבל ושקלט שגוי אינו משנה שמירה

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    before = agent.get_state(user_id="u", thread_id="t")
    with pytest.raises(ValueError, match="boolean"):
        answer(agent, context, payload, approved=approved)
    assert agent.get_state(user_id="u", thread_id="t") == before
    method_for(action, context).assert_not_called()
    assert answer(agent, context, payload, approved=False)["status"] == "approval_rejected"


@pytest.mark.parametrize("change", ["identifier", "action"])
def test_mismatched_identifier_or_action_is_rejected(write_case, change):
    """

    בודקת שלא ניתן לשנות את המזהה או את פרטי הפעולה במענה לאישור

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = deepcopy(start(agent, context))
    before = agent.get_state(user_id="u", thread_id="t")
    if change == "identifier":
        payload["approval_id"] = "stale-approval"
    else:
        payload["action"]["inputs"]["assignee"] = "another-dev"
    with pytest.raises(ValueError, match="does not match"):
        answer(agent, context, payload)
    assert agent.get_state(user_id="u", thread_id="t") == before
    method_for(action, context).assert_not_called()


def test_boolean_issue_number_is_not_equal_to_numeric_issue_number():
    """

    בודקת שהשוואת הפעולה אינה מאפשרת להחליף מספר משימה בערך בוליאני

    """
    _, context = make_context("update_github_issue")
    agent = CheckpointedAgent()
    payload = deepcopy(start(agent, context))
    payload["action"]["inputs"]["issue_number"] = True
    with pytest.raises(ValueError, match="does not match"):
        answer(agent, context, payload)
    context.client.update_issue.assert_not_called()


def test_approval_from_another_thread_is_not_accepted(write_case):
    """

    בודקת שגם פעולות זהות בשתי שיחות דורשות מזהי אישור נפרדים

    """
    action, first_context = write_case
    _, second_context = make_context(action["tool_name"])
    agent = CheckpointedAgent()
    first = start(agent, first_context, thread_id="a")
    second = start(agent, second_context, thread_id="b")
    assert first["approval_id"] != second["approval_id"]
    with pytest.raises(ValueError, match="does not match"):
        answer(agent, second_context, first, thread_id="b")
    method_for(action, first_context).assert_not_called()
    method_for(action, second_context).assert_not_called()


def test_other_user_is_rejected_before_loading_checkpoint(write_case):
    """

    בודקת בעלות לפני גישה לשמירה ולפני ניסיון אישור של משתמש אחר

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    agent._graph = Mock(wraps=agent._graph)
    with pytest.raises(PermissionError):
        answer(agent, context, payload, user_id="outsider")
    agent._graph.get_state.assert_not_called()
    agent._graph.invoke.assert_not_called()
    method_for(action, context).assert_not_called()


def test_repeated_approval_after_completion_is_rejected(write_case):
    """

    בודקת שהחלטה שכבר נצרכה אינה מפעילה שוב את הכתיבה

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    completed = answer(agent, context, payload)
    with pytest.raises(ValueError, match="No human approval"):
        answer(agent, context, payload)
    assert agent.get_state(user_id="u", thread_id="t") == completed
    method_for(action, context).assert_called_once()


def test_old_approval_cannot_authorize_new_identical_request(write_case):
    """

    בודקת שבקשה חדשה לפעולה זהה אינה מקבלת אישור ישן

    """
    action, context = write_case
    agent = CheckpointedAgent()
    old = start(agent, context)
    answer(agent, context, old, approved=False)
    _, next_context = make_context(action["tool_name"])
    new = start(agent, next_context)
    assert old["approval_id"] != new["approval_id"]
    with pytest.raises(ValueError, match="does not match"):
        answer(agent, next_context, old)
    method_for(action, next_context).assert_not_called()


@pytest.mark.parametrize("change", ["repository", "team"])
def test_permissions_are_rechecked_after_human_approval(write_case, change):
    """

    בודקת שאישור אינו עוקף הרשאה שהשתנתה בזמן ההמתנה

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    if change == "repository":
        context = replace(context, allowed_repo=("other-owner", "other-repo"))
    else:
        context.project["members"] = [{"login": "other-dev", "hours": 8}]
    result = answer(agent, context, payload)
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == "permission_denied"
    assert result["steps_used"] == 3
    assert result["pending_action"] is result["approved_action"] is None
    method_for(action, context).assert_not_called()


@pytest.mark.parametrize("failure", ["timeout", "permission_denied", "not_found"])
def test_write_failure_stops_without_automatic_retry(write_case, failure):
    """

    בודקת שכשל כתיבה מסיים בניסיון יחיד גם אם התקלה זמנית

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    context.client.set_failure(failure)
    result = answer(agent, context, payload)
    assert result["status"] == "tool_error"
    assert result["steps_used"] == 3
    assert result["last_tool_result"]["error"]["retryable"] is False
    assert result["notes"]["current_request"]["completed_writes"] == []
    assert len(context.model.calls) == 1
    method_for(action, context).assert_called_once()


def test_uncertain_response_after_side_effect_is_not_retried(write_case):
    """

    מדמה כתיבה שהתרחשה לפני כשל תקשורת ובודקת שאין ניסיון חוזר עיוור

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    method = method_for(action, context)
    original = method._mock_wraps

    def uncertain(**kwargs):
        """

        מבצע שינוי מדומה ואז מדמה אובדן של התשובה

        """
        original(**kwargs)
        raise TimeoutError("Simulated lost response")

    method.side_effect = uncertain
    result = answer(agent, context, payload)
    assert result["status"] == "tool_error"
    assert "verify" in result["final_message"]
    method.assert_called_once()
    assert result["notes"]["current_request"]["completed_writes"] == []
    with pytest.raises(ValueError):
        answer(agent, context, payload)
    method.assert_called_once()
    assert context.client.issues[("test-owner", "demo", 1)]["assignee"] == "dev-a"


@pytest.mark.parametrize("failure", ["malformed", "unexpected"])
def test_malformed_or_unexpected_write_response_is_controlled(write_case, failure):
    """

    בודקת טיפול בפלט פגום ובחריגה בלתי צפויה ללא הפעלה חוזרת

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    method = method_for(action, context)
    if failure == "malformed":
        method.side_effect = None
        method.return_value = {"unexpected": True}
    else:
        method.side_effect = RuntimeError("Provider private details")
    result = answer(agent, context, payload)
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == (
        "invalid_output" if failure == "malformed" else "write_outcome_unknown")
    assert "Provider private details" not in str(result)
    method.assert_called_once()


def test_budget_is_not_reset_when_approval_resumes(write_case):
    """

    בודקת שהכתיבה צורכת את הצעד האחרון ואחריה מתקבלת עצירת תקציב

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context, max_steps=3)
    result = answer(agent, context, payload)
    assert result["status"] == "step_limit"
    assert result["steps_used"] == 3
    assert result["last_tool_result"]["status"] == "ok"
    assert len(context.model.calls) == 1
    method_for(action, context).assert_called_once()


def test_insufficient_budget_never_reaches_approval_or_write(write_case):
    """

    בודקת שאין בקשת אישור כאשר אין תקציב גם לביצוע העתידי

    """
    action, context = write_case
    agent = CheckpointedAgent()
    result = agent.run_request(user_id="u", thread_id="t", context=context, max_steps=2)
    assert result["status"] == "step_limit"
    assert "__interrupt__" not in result
    assert result["pending_action"] is None
    method_for(action, context).assert_not_called()


def test_reexecution_of_write_node_uses_external_attempt_guard(write_case):
    """

    בודקת ששחזור תמונה מלפני הכתיבה אינו מאפשר ניסיון נוסף באותו מנהל

    """
    action, context = write_case
    agent = CheckpointedAgent()
    payload = start(agent, context)
    answer(agent, context, payload)
    history = agent.get_state_history(user_id="u", thread_id="t")
    before_write = next(state for state in history if state.get("pending_action") is not None
                        and any(event["event"] == "write_authorized" for event in state["trace"]))
    replay = execute_write(before_write, replace(context, write_guard=agent._write_guard))
    assert replay["status"] == "tool_error"
    method_for(action, context).assert_called_once()


def test_write_node_without_human_approval_is_blocked(write_case):
    """

    בודקת שגם קריאה ישירה לצומת כתיבה ללא החלטה אנושית אינה מפעילה כלי

    """
    action, context = write_case
    state = create_graph_state("u", "t")
    state["pending_action"] = deepcopy(action)
    result = execute_write(state, context)
    assert result["status"] == "tool_error"
    method_for(action, context).assert_not_called()


def test_clarification_interrupt_cannot_be_used_as_write_approval():
    """

    בודקת שממשק אישור הכתיבה אינו מחדש עצירה שממתינה להבהרה

    """
    _, context = make_context("create_github_issue")
    context.model.decisions = [{"action": "clarify", "message": "Which task?"}]
    agent = CheckpointedAgent()
    agent.run_request(user_id="u", thread_id="t", context=context)
    with pytest.raises(ValueError, match="No human approval"):
        agent.resume_approval(user_id="u", thread_id="t", approval_id="fake",
                              action={}, approved=True, context=context)
    context.client.create_issue.assert_not_called()
