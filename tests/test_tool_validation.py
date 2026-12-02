"""

בדיקות רגרסיה לנתונים פגומים ולכשלים, עם לקוחות מדומים בלבד

"""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from jsonschema import validate

from src import read_tools, tools, write_tools
from src.mock_github import MockGitHubClient
from src.mock_write import MockGitHubError
from src.redaction import write_trace
from src.state import AgentState
from src.tools import ToolDispatcher, TOOL_CONTRACTS


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
PLAN = {
    "team": [{"github_username": "dev-a", "available_hours": 8}],
    "tasks": [{"task_id": "1", "title": "Task", "estimated_hours": 2}],
}
INPUTS = {
    "get_github_issues": REPO,
    "get_team_members": {"project_id": "p1"},
    "estimate_workload": PLAN,
    "validate_project_inputs": PLAN,
    "create_github_issue": {**REPO, "title": "Task", "idempotency_key": "task-001"},
    "update_github_issue": {**REPO, "issue_number": 1, "assignee": "dev-a"},
}
NONFINITE = [float("nan"), float("inf"), -float("inf")]
WRITE_NAMES = ["create_github_issue", "update_github_issue"]
READ_NAMES = ["get_github_issues", "get_team_members", "estimate_workload", "validate_project_inputs"]
TRANSIENTS = [
    TimeoutError("Simulated timeout"), ConnectionError("Simulated disconnect"),
    MockGitHubError("timeout", "Simulated timeout"),
    MockGitHubError("connection_error", "Simulated disconnect"),
    MockGitHubError("transient_failure", "Simulated temporary failure"),
]


def make_dispatcher():
    client = MockGitHubClient()
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Existing task", "assignee": None,
        "html_url": "https://example.test/issues/1",
    }
    client.next_issue_number = 2
    return ToolDispatcher(AgentState("user-1", "session-1"), client,
                          ("test-owner", "demo"), PROJECT)


def call_tool(target, name, inputs, route):
    if route == "dispatcher":
        result = target.execute(name, inputs)
        if name in WRITE_NAMES and (result.get("error") or {}).get("type") == "approval_required":
            return target.resolve_approval(True)
        return result
    if name == "get_github_issues":
        return read_tools.get_github_issues(inputs, target.client, target.allowed_repo)
    if name == "get_team_members":
        return read_tools.get_team_members(inputs, target.project)
    if name in WRITE_NAMES:
        return getattr(write_tools, name)(inputs, target.client, approved=True)
    module = read_tools if name == "estimate_workload" else write_tools
    return getattr(module, name)(inputs)


def assert_error(result, name, error_type):
    assert result["status"] == "error"
    assert result["data"] is None
    assert result["error"]["type"] == error_type
    assert result["error"]["retryable"] is False
    validate(result, TOOL_CONTRACTS[name]["output_schema"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("route", ["direct", "dispatcher"])
@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("name,path", [
    ("get_github_issues", ("repo_owner",)),
    ("get_team_members", ("project_id",)),
    ("estimate_workload", ("team", 0, "available_hours")),
    ("estimate_workload", ("tasks", 0, "estimated_hours")),
    ("validate_project_inputs", ("team", 0, "available_hours")),
    ("validate_project_inputs", ("tasks", 0, "estimated_hours")),
    ("create_github_issue", ("title",)),
    ("update_github_issue", ("issue_number",)),
])
def test_nonfinite_inputs_are_rejected_before_execution(name, path, value, route):
    target = make_dispatcher()
    for method in ("list_issues", "create_issue", "update_issue"):
        setattr(target.client, method, Mock(wraps=getattr(target.client, method)))
    inputs = deepcopy(INPUTS[name])
    field = inputs
    for part in path[:-1]:
        field = field[part]
    field[path[-1]] = value
    assert_error(call_tool(target, name, inputs, route), name, "invalid_input")
    for method in ("list_issues", "create_issue", "update_issue"):
        getattr(target.client, method).assert_not_called()
    assert target.state.pending_action is None


@pytest.mark.parametrize("route", ["direct", "dispatcher"])
@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
def test_nonfinite_project_hours_are_rejected(value, route):
    target = make_dispatcher()
    target.project["members"][0]["hours"] = value
    result = call_tool(target, "get_team_members", INPUTS["get_team_members"], route)
    assert_error(result, "get_team_members", "invalid_project_data")


@pytest.mark.parametrize("name", WRITE_NAMES)
@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("after_request", [False, True])
def test_corrupt_project_blocks_writes_and_revalidation(name, value, after_request):
    target = make_dispatcher()
    if after_request:
        assert target.execute(name, INPUTS[name])["error"]["type"] == "approval_required"
    target.project["members"][0]["hours"] = value
    before = deepcopy(target.client.issues)
    result = target.resolve_approval(True) if after_request else target.execute(name, INPUTS[name])
    assert_error(result, name, "invalid_project_data")
    assert target.client.issues == before
    assert target.state.pending_action is None
    assert target.state.approved_action is None


def client_response(name):
    if name == "get_github_issues":
        return [{"id": 1, "title": "Task", "assignees": []}]
    if name == "create_github_issue":
        return {"issue_id": 2, "title": "Task", "assignee": None,
                "html_url": "https://example.test/issues/2"}
    return {"issue_number": 1, "assignee": "dev-a", "updated": True}


def client_method(name):
    return {"get_github_issues": "list_issues", "create_github_issue": "create_issue",
            "update_github_issue": "update_issue"}[name]


@pytest.mark.parametrize("route", ["direct", "dispatcher"])
@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("name", ["get_github_issues", *WRITE_NAMES])
def test_nonfinite_client_identifiers_return_structured_errors(name, value, route):
    target = make_dispatcher()
    response = client_response(name)
    if name == "get_github_issues":
        response[0]["id"] = value
    else:
        response["issue_id" if name == "create_github_issue" else "issue_number"] = value
    stub = Mock(return_value=response)
    setattr(target.client, client_method(name), stub)
    result = call_tool(target, name, INPUTS[name], route)
    assert_error(result, name, "invalid_output")
    assert stub.call_count == 1
    if name in WRITE_NAMES:
        assert "may already have occurred" in result["error"]["message"]


@pytest.mark.parametrize("route", ["direct", "dispatcher"])
@pytest.mark.parametrize("name", WRITE_NAMES)
@pytest.mark.parametrize("response", [None, [], {}, {"issue_id": "bad"}])
def test_malformed_write_responses_do_not_escape_as_exceptions(name, response, route):
    target = make_dispatcher()
    stub = Mock(return_value=response)
    setattr(target.client, client_method(name), stub)
    assert_error(call_tool(target, name, INPUTS[name], route), name, "invalid_output")
    assert stub.call_count == 1


@pytest.mark.parametrize("name", WRITE_NAMES)
@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
def test_nonfinite_unused_client_fields_are_not_silently_discarded(name, value):
    target = make_dispatcher()
    response = client_response(name)
    response["extra"] = {"nested": [value]}
    setattr(target.client, client_method(name), Mock(return_value=response))
    assert_error(call_tool(target, name, INPUTS[name], "direct"), name, "invalid_output")


BAD_RESULTS = [None, {}, {"status": "ok", "data": None, "error": None},
               {"status": "error", "data": None,
                "error": {"type": "bad", "message": "bad", "retryable": float("nan")}}]


@pytest.mark.parametrize("name", READ_NAMES)
@pytest.mark.parametrize("result", BAD_RESULTS)
def test_dispatcher_checks_output_even_when_tool_validation_is_bypassed(name, result, monkeypatch):
    target = make_dispatcher()
    if name == "get_github_issues":
        assert target.execute(name, INPUTS[name])["status"] == "ok"
        assert target._source_issues is not None
    monkeypatch.setattr(tools, name, Mock(return_value=result))
    assert_error(target.execute(name, INPUTS[name]), name, "invalid_output")
    if name == "get_github_issues":
        assert target._source_issues is None
        target.existing_tasks_only = True
        assert target.execute("estimate_workload", PLAN)["error"]["type"] == "source_data_required"


@pytest.mark.parametrize("name", WRITE_NAMES)
@pytest.mark.parametrize("result", BAD_RESULTS)
def test_resolve_approval_validates_completed_write_output(name, result, monkeypatch):
    target = make_dispatcher()
    original = tools.execute_approved_write

    def corrupt_result(*args):
        original(*args)
        return result

    monkeypatch.setattr(tools, "execute_approved_write", corrupt_result)
    assert target.execute(name, INPUTS[name])["error"]["type"] == "approval_required"
    assert_error(target.resolve_approval(True), name, "invalid_output")
    assert target.state.approved_action is None
    assert target.resolve_approval(True)["error"]["type"] == "no_pending_action"


@pytest.mark.parametrize("name", WRITE_NAMES)
def test_invalid_output_after_actual_write_never_retries_or_reuses_approval(name):
    target = make_dispatcher()
    method = client_method(name)
    original = getattr(target.client, method)

    def write_then_corrupt(**inputs):
        original(**inputs)
        return {}

    stub = Mock(side_effect=write_then_corrupt)
    setattr(target.client, method, stub)
    assert_error(call_tool(target, name, INPUTS[name], "dispatcher"), name, "invalid_output")
    assert stub.call_count == 1
    assert len(target.client.issues) == (2 if name == "create_github_issue" else 1)
    if name == "update_github_issue":
        assert target.client.issues[("test-owner", "demo", 1)]["assignee"] == "dev-a"
    assert target.resolve_approval(True)["error"]["type"] == "no_pending_action"
    assert target.execute(name, INPUTS[name])["error"]["type"] == "approval_required"
    assert stub.call_count == 1


@pytest.mark.parametrize("error", TRANSIENTS)
@pytest.mark.parametrize("recover", [True, False])
def test_read_transient_exception_types_share_retry_policy(error, recover):
    target = make_dispatcher()
    sequence = [error, error, client_response("get_github_issues") if recover else error]
    target.client.list_issues = Mock(side_effect=sequence)
    result = target.execute("get_github_issues", REPO)
    assert target.client.list_issues.call_count == 3
    assert result["status"] == ("ok" if recover else "error")
    if not recover:
        assert result["error"]["type"] == "transient_failure"
        assert result["error"]["retryable"] is True
    validate(result, TOOL_CONTRACTS["get_github_issues"]["output_schema"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("error_type", ["not_found", "permission_denied"])
def test_permanent_read_error_stops_after_one_attempt(error_type):
    target = make_dispatcher()
    target.client.list_issues = Mock(side_effect=MockGitHubError(error_type, "Simulated permanent failure"))
    assert_error(target.execute("get_github_issues", REPO), "get_github_issues", error_type)
    assert target.client.list_issues.call_count == 1


@pytest.mark.parametrize("name", WRITE_NAMES)
@pytest.mark.parametrize("error", TRANSIENTS + [
    MockGitHubError("not_found", "Simulated missing resource"),
    MockGitHubError("permission_denied", "Simulated permission failure"),
])
def test_write_errors_are_structured_without_retry_and_require_new_approval(name, error):
    target = make_dispatcher()
    stub = Mock(side_effect=error)
    setattr(target.client, client_method(name), stub)
    expected = ("timeout" if isinstance(error, TimeoutError) else
                "connection_error" if isinstance(error, ConnectionError) else error.error_type)
    assert_error(call_tool(target, name, INPUTS[name], "dispatcher"), name, expected)
    assert stub.call_count == 1
    assert target.state.pending_action is None
    assert target.state.approved_action is None
    assert target.resolve_approval(True)["error"]["type"] == "no_pending_action"
    assert target.execute(name, INPUTS[name])["error"]["type"] == "approval_required"
    assert stub.call_count == 1


@pytest.mark.parametrize("name", ["get_github_issues", *WRITE_NAMES])
@pytest.mark.parametrize("error_type", NONFINITE, ids=["nan", "inf", "negative-inf"])
def test_malformed_client_error_type_cannot_leak_nonfinite_output(name, error_type):
    target = make_dispatcher()
    stub = Mock(side_effect=MockGitHubError(error_type, "Malformed simulated failure"))
    setattr(target.client, client_method(name), stub)
    assert_error(call_tool(target, name, INPUTS[name], "direct"), name, "invalid_output")
    assert stub.call_count == 1


@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "negative-inf"])
def test_trace_rejects_nonfinite_report_without_overwriting_existing_file(tmp_path, value):
    path = tmp_path / "trace.json"
    path.write_text('{"original": true}', encoding="utf-8")
    with pytest.raises(ValueError):
        write_trace(path, {"nested": [{"hours": value}]})
    assert json.loads(path.read_text(encoding="utf-8")) == {"original": True}
    new_path = tmp_path / "new" / "trace.json"
    with pytest.raises(ValueError):
        write_trace(new_path, {"hours": value})
    assert not new_path.parent.exists()


def test_trace_valid_report_remains_strict_json(tmp_path):
    path = tmp_path / "trace.json"
    report = {"status": "ok", "data": {"hours": 0, "missing": None}, "error": None}
    write_trace(path, report)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report
    json.dumps(loaded, allow_nan=False)
