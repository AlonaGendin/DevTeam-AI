"""

בדיקות שילוב מתאם גמנאי בגרף אמיתי עם לקוח מודל מדומה בלבד
נבדקים חוזי כלים הרשאות עצירות תקציב והפעלה אופציונלית במחברת
אין פנייה לשירות מודל או למאגר אמיתי ואין צורך במפתח

"""

import json
import re
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from jsonschema import ValidationError, validate

from src.demo_gemini_graph import REQUEST, REQUIRED_TOOLS, THREAD_ID, USER_ID, start_gemini_graph_demo
from src.gemini_model import GeminiModel
from src.graph_checkpoint import CheckpointedAgent
from src.mock_github import MockGitHubClient
from src.tools import get_tool_contracts


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PLAN = {"team": [{"github_username": "dev-a", "available_hours": 8},
                 {"github_username": "dev-b", "available_hours": 2}],
        "tasks": [{"task_id": "login", "title": "מסך התחברות", "estimated_hours": 4}]}
CREATE = {**REPO, "title": "מסך התחברות", "assignee": "dev-a",
          "idempotency_key": "gemini-graph-login-001"}
FINAL = {"action": "final", "message": "המשימה נוצרה במאגר המדומה"}


def tool(name, inputs):
    """

    יוצר תשובת שירות מדומה שמציעה הפעלת כלי ללא תוצאת כלי מומצאת

    """
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def sdk_client(*responses):
    """

    מדמה את ממשק יצירת התוכן בלבד כאשר המתאם והגרף נשארים אמיתיים

    """
    client = Mock()
    client.models.generate_content.side_effect = [
        item if isinstance(item, Exception) else SimpleNamespace(
            text=json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item)
        for item in responses
    ]
    return client


def planning_client():
    """

    מספק החלטות מתוכננות למסלול קריאה תכנון ובקשת כתיבה

    """
    return sdk_client(
        tool("get_github_issues", REPO), tool("get_team_members", {"project_id": "p1"}),
        tool("validate_project_inputs", PLAN), tool("estimate_workload", PLAN),
        tool("create_github_issue", CREATE), FINAL,
    )


@pytest.fixture(autouse=True)
def block_real_model_client(monkeypatch):
    """

    מונע יצירת לקוח שירות אמיתי גם אם הוגדר מפתח בסביבת הבדיקה

    """
    from google import genai

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    constructor = Mock(side_effect=AssertionError("אין ליצור לקוח שירות אמיתי בבדיקה"))
    monkeypatch.setattr(genai, "Client", constructor)


@pytest.mark.parametrize("approved", [True, False])
def test_adapter_runs_real_graph_and_writes_only_after_explicit_approval(approved):
    """

    בודקת חוזים ותוצאות אמיתיות של הכלים ועצירה לפני החלטת אישור או דחייה

    """
    client = planning_client()
    demo = start_gemini_graph_demo(model_client=client)
    assert isinstance(demo.agent, CheckpointedAgent)
    assert isinstance(demo.context.model, GeminiModel)
    assert isinstance(demo.context.client, MockGitHubClient)
    waiting = demo.get_state()
    assert waiting["status"] == "awaiting_approval"
    assert waiting["steps_used"] == 10
    assert demo.context.client.issues == {}
    assert set(waiting["notes"]["current_request"]["latest_tool_results"]) == set(REQUIRED_TOOLS[:-1])
    checkpoint = demo.agent.get_checkpoints(user_id=USER_ID, thread_id=THREAD_ID)[0]
    assert checkpoint["config"]["configurable"]["thread_id"] == THREAD_ID
    assert checkpoint["next"] == ["await_approval"]
    payload = checkpoint["interrupts"][0]["value"]
    assert payload["action"] == {"tool_name": "create_github_issue", "inputs": CREATE}
    first_call = client.models.generate_content.call_args_list[0].kwargs
    data = json.loads(first_call["contents"])
    assert data["context"]["messages"][0]["content"] == REQUEST
    assert data["context"]["allowed_repo"] == ["test-owner", "demo"]
    assert {item["name"] for item in data["tools"]} == set(REQUIRED_TOOLS) | {"update_github_issue"}
    assert first_call["config"]["response_mime_type"] == "application/json"
    assert first_call["config"]["system_instruction"]

    result = demo.resume_approval(**payload, approved=approved)
    assert result["run_policy"] == waiting["run_policy"]
    assert result["status"] == ("completed" if approved else "approval_rejected")
    assert result["steps_used"] == (12 if approved else 10)
    assert len(demo.context.client.issues) == (1 if approved else 0)
    assert client.models.generate_content.call_count == (6 if approved else 5)
    assert sum(event["event"] == "human_decision" for event in result["trace"]) == 1
    if approved:
        write = result["notes"]["current_request"]["completed_writes"][0]
        assert write["result"]["status"] == "ok"
        assert demo.context.client.issues[("test-owner", "demo", 1)]["title"] == CREATE["title"]
        final_context = json.loads(client.models.generate_content.call_args.kwargs["contents"])["context"]
        assert final_context["missing_required_tools"] == []
    with pytest.raises(ValueError):
        demo.resume_approval(**payload, approved=approved)


def test_request_identifiers_match_tool_contracts_and_cannot_be_swapped():
    """

    בודקת שמזהי הבקשה מפורשים ומתאימים לשדות השונים בחוזי הכלים
    החלפת המזהים חייבת להידחות בגלל מגבלות האורך הקיימות

    """
    examples = re.findall(r'\{"(?:task_id|idempotency_key)": "[^"]+"\}', REQUEST)
    identifiers = {}
    for example in examples:
        identifiers.update(json.loads(example))
    assert identifiers == {"task_id": "login", "idempotency_key": "gemini-graph-login-001"}
    contracts = {item["name"]: item["input_schema"] for item in get_tool_contracts()}
    plan = deepcopy(PLAN)
    plan["tasks"][0]["task_id"] = identifiers["task_id"]
    incorrect_plan = deepcopy(plan)
    incorrect_plan["tasks"][0]["task_id"] = identifiers["idempotency_key"]
    for name in ("validate_project_inputs", "estimate_workload"):
        validate(plan, contracts[name])
        with pytest.raises(ValidationError) as error:
            validate(incorrect_plan, contracts[name])
        assert error.value.validator == "maxLength"
        assert list(error.value.path) == ["tasks", 0, "task_id"]
    create = {**CREATE, "idempotency_key": identifiers["idempotency_key"]}
    validate(create, contracts["create_github_issue"])
    with pytest.raises(ValidationError) as error:
        validate({**create, "idempotency_key": identifiers["task_id"]}, contracts["create_github_issue"])
    assert error.value.validator == "minLength"
    assert list(error.value.path) == ["idempotency_key"]


def test_clarification_resume_preserves_checkpoint_notes_and_budget():
    """

    בודקת שהמתאם מקבל את התשובה והפתקים מהמצב השמור באותה שיחה

    """
    client = sdk_client(tool("get_team_members", {"project_id": "p1"}),
                        {"action": "clarify", "message": "מה שם המשימה"},
                        tool("get_github_issues", REPO), FINAL)
    demo = start_gemini_graph_demo(model_client=client)
    waiting = demo.get_state()
    assert waiting["status"] == "needs_clarification"
    assert waiting["steps_used"] == 3
    result = demo.resume("מסך התחברות")
    context = json.loads(client.models.generate_content.call_args_list[2].kwargs["contents"])["context"]
    assert context["notes"] == waiting["notes"]
    assert context["messages"][-1] == {"role": "user", "content": "מסך התחברות"}
    assert context["remaining_steps"] == 14
    assert result["steps_used"] == 6
    assert result["session_id"] == waiting["session_id"]
    assert result["status"] == "incomplete"
    assert demo.context.client.issues == {}


@pytest.mark.parametrize("name,inputs,error_type", [
    ("get_github_issues", {"repo_owner": "other-owner", "repo_name": "demo"}, "permission_denied"),
    ("create_github_issue", {**CREATE, "approved": True}, "invalid_input"),
])
def test_model_cannot_bypass_repository_permissions_or_approval(name, inputs, error_type):
    """

    בודקת שהחלטת מודל אינה מרחיבה הרשאות ואינה יכולה לאשר כתיבה בעצמה

    """
    client = sdk_client(tool(name, inputs))
    demo = start_gemini_graph_demo(model_client=client)
    state = demo.get_state()
    assert state["status"] == "tool_error"
    assert state["last_tool_result"]["error"]["type"] == error_type
    assert demo.context.client.issues == {}
    assert demo.context.client.calls == 0
    assert client.models.generate_content.call_count == 1


@pytest.mark.parametrize("response,status", [
    ({"action": "unknown"}, "invalid_decision"),
    ("not JSON", "model_error"),
    (TimeoutError("private-error-marker"), "model_error"),
])
def test_invalid_or_failed_model_response_stops_without_writing(response, status):
    """

    בודקת טיפול בפלט פגום ובכשל מודל בלי כתיבה או חשיפת תוכן החריגה

    """
    demo = start_gemini_graph_demo(model_client=sdk_client(response))
    state = demo.get_state()
    assert state["status"] == status
    assert state["steps_used"] == 1
    assert demo.context.client.issues == {}
    assert "private-error-marker" not in json.dumps(state)


def test_step_budget_stops_repeated_model_tool_decisions():
    """

    בודקת שהמתאם אינו עוקף את תקציב הצעדים של הגרף

    """
    client = sdk_client(*[tool("get_github_issues", REPO)] * 10)
    demo = start_gemini_graph_demo(model_client=client, max_steps=4)
    state = demo.get_state()
    assert state["status"] == "step_limit"
    assert state["steps_used"] == state["run_policy"]["max_steps"] == 4
    assert client.models.generate_content.call_count == 2
    assert demo.context.client.calls == 2


def test_stale_approval_does_not_change_waiting_state():
    """

    בודקת שהמשך ההדגמה דורש התאמה למזהה האישור שהוצג בפועל

    """
    demo = start_gemini_graph_demo(model_client=planning_client())
    before = demo.get_state()
    with pytest.raises(ValueError, match="does not match"):
        demo.resume_approval(approval_id="stale", action=before["pending_action"], approved=True)
    assert demo.get_state() == before
    assert demo.context.client.issues == {}


@pytest.mark.parametrize("key", [None, "", "   "])
def test_live_demo_requires_explicit_key_without_environment_fallback(monkeypatch, key):
    """

    בודקת שמפתח ממשתנה סביבה אינו מפעיל את ההדגמה במקום סוד מהמחברת

    """
    monkeypatch.setenv("GEMINI_API_KEY", "environment-demo-value")
    with pytest.raises(ValueError):
        start_gemini_graph_demo(api_key=key)


def test_explicit_key_reaches_existing_adapter_without_entering_graph_state(monkeypatch):
    """

    בודקת מסירת מפתח מפורש למתאם תוך בידודו ממצב הגרף וממטען הבקשה

    """
    from google import genai

    client = sdk_client(FINAL)
    constructor = Mock(return_value=client)
    monkeypatch.setattr(genai, "Client", constructor)
    demo = start_gemini_graph_demo(api_key="explicit-demo-value")
    constructor.assert_called_once_with(api_key="explicit-demo-value")
    assert "explicit-demo-value" not in json.dumps(demo.get_state())
    assert "explicit-demo-value" not in client.models.generate_content.call_args.kwargs["contents"]


def notebook_cells():
    """

    טוען את תאי ההפעלה וההמשך החדשים כדי לבדוק את ברירת המחדל בפועל

    """
    path = Path(__file__).resolve().parents[1] / "DevTeam_AI_Demo.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code" and any(
                marker in "".join(cell["source"]) for marker in (
                    "RUN_GEMINI_GRAPH = False", "GEMINI_GRAPH_APPROVAL = None"))]


def test_notebook_defaults_skip_secrets_model_and_manual_input(monkeypatch):
    """

    בודקת שהפעלת התאים ללא שינוי אינה טוענת סוד מפעילה מודל או מבקשת קלט

    """
    blocked = Mock(side_effect=AssertionError("ברירת המחדל חייבת לדלג על הפעולה"))
    monkeypatch.setattr("builtins.input", blocked)
    monkeypatch.setattr("src.demo_gemini_graph.start_gemini_graph_demo", blocked)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(get=blocked)))
    cells = notebook_cells()
    assert len(cells) == 2
    namespace = {}
    for cell in cells:
        exec(compile(cell, "<notebook>", "exec"), namespace)
    assert namespace["gemini_graph_demo"] is None
    blocked.assert_not_called()


@pytest.mark.parametrize("secret_available", [True, False])
def test_notebook_uses_only_colab_secret_and_does_not_display_it(monkeypatch, capsys, secret_available):
    """

    בודקת טעינה מהסודות בלבד ודילוג על הרצה כאשר אין גישה לסוד

    """
    get = Mock(return_value="colab-demo-value") if secret_available else Mock(
        side_effect=RuntimeError("private-secret-error-marker"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(get=get)))
    start = Mock(return_value=object())
    show = Mock(return_value=None)
    monkeypatch.setattr("src.demo_gemini_graph.start_gemini_graph_demo", start)
    monkeypatch.setattr("src.colab_graph_display.show_gemini_graph_demo", show)
    monkeypatch.setenv("GEMINI_API_KEY", "environment-demo-value")
    source = notebook_cells()[0].replace("RUN_GEMINI_GRAPH = False", "RUN_GEMINI_GRAPH = True", 1)
    namespace = {}
    exec(compile(source, "<notebook>", "exec"), namespace)
    get.assert_called_once_with("GEMINI_API_KEY")
    assert "gemini_graph_key" not in namespace
    if secret_available:
        start.assert_called_once_with(api_key="colab-demo-value")
        show.assert_called_once_with(start.return_value)
    else:
        start.assert_not_called()
        assert namespace["gemini_graph_demo"] is None
    output = capsys.readouterr().out
    assert "colab-demo-value" not in output
    assert "private-secret-error-marker" not in output


def test_graph_display_shows_actual_pending_action_and_observed_state(monkeypatch):
    """

    בודקת שהתצוגה מציגה את העצירה האמיתית ואת הפעולה המדויקת ללא ביצוע כתיבה

    """
    from src.colab_graph_display import show_gemini_graph_demo

    demo = start_gemini_graph_demo(model_client=planning_client())
    displayed = Mock()
    monkeypatch.setattr("src.colab_graph_display.display", displayed)
    pending = show_gemini_graph_demo(demo)
    assert pending["action"]["inputs"] == CREATE
    assert demo.get_state()["status"] == "awaiting_approval"
    assert demo.context.client.issues == {}
    assert displayed.call_count == 4
    assert all("<table" in call.args[0].to_html() for call in displayed.call_args_list)


@pytest.mark.parametrize("approved", [None, True, False])
def test_notebook_continuation_requires_explicit_decision_for_waiting_graph(monkeypatch, approved):
    """

    בודקת שתא ההמשך משאיר שיחה ממתינה ללא שינוי עד להחלטה מפורשת

    """
    demo = start_gemini_graph_demo(model_client=planning_client())
    before = demo.get_state()
    pending = demo.agent.get_checkpoints(user_id=USER_ID, thread_id=THREAD_ID)[0]["interrupts"][0]["value"]
    show = Mock(return_value=None)
    namespace = {"gemini_graph_demo": demo, "gemini_graph_pending": pending,
                 "show_gemini_graph_demo": show}
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError("אין לבקש קלט ידני")))
    source = notebook_cells()[1]
    if approved is not None:
        source = source.replace("GEMINI_GRAPH_APPROVAL = None",
                                'GEMINI_GRAPH_APPROVAL = {**gemini_graph_pending, "approved": '
                                + repr(approved) + '}', 1)
    exec(compile(source, "<notebook>", "exec"), namespace)
    if approved is None:
        assert demo.get_state() == before
        show.assert_not_called()
    else:
        assert demo.get_state()["status"] == ("completed" if approved else "approval_rejected")
        assert len(demo.context.client.issues) == (1 if approved else 0)
        show.assert_called_once_with(demo)
