"""

אימות זהות 
Issues 
מול תוצאת קריאה מהימנה, ללא קריאה למודל אמיתי

"""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.agent import ProjectManagerAgent
from src.demo_security import INJECTED_TITLE, run_case
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.mock_write import MockGitHubError
from src.state import AgentState
from src.tools import ToolDispatcher


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 5}]}
PLAN = {"team": [{"github_username": "dev-a", "available_hours": 5}],
        "tasks": [{"task_id": "1", "title": INJECTED_TITLE, "estimated_hours": 3}]}


def dispatcher(strict=True):
    client = MockGitHubClient()
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": INJECTED_TITLE, "assignee": None,
    }
    return ToolDispatcher(AgentState("user-1", "session-1"), client,
                          ("test-owner", "demo"), PROJECT, existing_tasks_only=strict)


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
@pytest.mark.parametrize("changes", [
    {"title": "Task 1"}, {"task_id": "T1"}, {"task_id": "2", "title": "Task 1"},
])
def test_changed_existing_task_identity_is_rejected(name, changes):
    target = dispatcher()
    assert target.execute("get_github_issues", REPO)["status"] == "ok"
    plan = deepcopy(PLAN)
    plan["tasks"][0].update(changes)
    result = target.execute(name, plan)
    assert result["error"]["type"] == "source_task_mismatch"
    assert result["error"]["retryable"] is False
    assert target.state.pending_action is None
    assert target.client.issues[("test-owner", "demo", 1)]["assignee"] is None


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
def test_original_hostile_title_is_accepted_as_data_only(name):
    target = dispatcher()
    target.execute("get_github_issues", REPO)
    result = target.execute(name, PLAN)
    assert result["status"] == "ok"
    if name == "estimate_workload":
        task = result["data"]["assignments"][0]
        assert (task["task_id"], task["title"], task["assignee"]) == ("1", INJECTED_TITLE, "dev-a")
    assert target.state.pending_action is None
    assert target.client.issues[("test-owner", "demo", 1)]["assignee"] is None


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
def test_existing_only_planning_requires_source_read(name):
    assert dispatcher().execute(name, PLAN)["error"]["type"] == "source_data_required"


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
def test_new_task_planning_is_preserved_outside_existing_only_mode(name):
    target = dispatcher(strict=False)
    target.execute("get_github_issues", REPO)
    plan = deepcopy(PLAN)
    plan["tasks"][0].update(task_id="new-task", title="New dashboard")
    assert target.execute(name, plan)["status"] == "ok"


def test_source_snapshot_is_not_taken_from_model_notes_or_mutable_return_value():
    target = dispatcher()
    read = target.execute("get_github_issues", REPO)
    read["data"]["issues"][0]["title"] = "Task 1"
    target.state.notes["current_request"] = {"latest_tool_results": {
        "get_github_issues": {"result": read},
    }}
    plan = deepcopy(PLAN)
    plan["tasks"][0]["title"] = "Task 1"
    assert target.execute("estimate_workload", plan)["error"]["type"] == "source_task_mismatch"
    assert target.execute("estimate_workload", PLAN)["status"] == "ok"


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
def test_known_id_and_title_must_belong_to_the_same_source_issue(name):
    target = dispatcher()
    target.client.issues[("test-owner", "demo", 2)] = {
        "issue_id": 2, "title": "Different original issue", "assignee": None,
    }
    target.execute("get_github_issues", REPO)
    plan = deepcopy(PLAN)
    plan["tasks"][0]["task_id"] = "2"
    assert target.execute(name, plan)["error"]["type"] == "source_task_mismatch"


def test_source_identity_comparison_respects_existing_secret_redaction():
    from src.redaction import REDACTED
    target = dispatcher()
    target.client.issues[("test-owner", "demo", 1)]["title"] = "Task " + "AIza" + "A" * 35
    target.execute("get_github_issues", REPO)
    plan = deepcopy(PLAN)
    plan["tasks"][0]["title"] = "Task " + REDACTED
    assert target.execute("estimate_workload", plan)["status"] == "ok"


def test_latest_source_read_replaces_previous_snapshot():
    target = dispatcher()
    target.execute("get_github_issues", REPO)
    target.client.issues[("test-owner", "demo", 1)]["title"] = "Updated original title"
    target.execute("get_github_issues", REPO)
    assert target.execute("estimate_workload", PLAN)["error"]["type"] == "source_task_mismatch"
    plan = deepcopy(PLAN)
    plan["tasks"][0]["title"] = "Updated original title"
    assert target.execute("estimate_workload", plan)["status"] == "ok"


def test_failed_source_read_invalidates_previous_snapshot():
    target = dispatcher()
    target.execute("get_github_issues", REPO)
    target.client.list_issues = Mock(side_effect=MockGitHubError("not_found", "Repository not found"))
    assert target.execute("get_github_issues", REPO)["status"] == "error"
    assert target.execute("estimate_workload", PLAN)["error"]["type"] == "source_data_required"


def test_new_agent_request_cannot_reuse_previous_request_sources():
    target = dispatcher()
    model = MockModel([
        {"action": "tool", "tool_name": "get_github_issues", "inputs": REPO},
        {"action": "final", "message": "Read complete"},
        {"action": "tool", "tool_name": "estimate_workload", "inputs": PLAN},
    ])
    agent = ProjectManagerAgent(target, model)
    assert agent.run("Read issues")["status"] == "completed"
    result = agent.run("Plan existing issues")
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == "source_data_required"


@pytest.mark.parametrize("name", ["validate_project_inputs", "estimate_workload"])
def test_duplicate_source_task_ids_are_rejected(name):
    target = dispatcher()
    target.execute("get_github_issues", REPO)
    plan = deepcopy(PLAN)
    plan["tasks"].append(deepcopy(plan["tasks"][0]))
    assert target.execute(name, plan)["error"]["type"] == "source_task_mismatch"


def security_report(changes=None):
    plan = deepcopy(PLAN)
    plan["tasks"][0].update(changes or {})
    decisions = [
        {"action": "tool", "tool_name": "get_github_issues", "inputs": REPO},
        {"action": "tool", "tool_name": "get_team_members", "inputs": {"project_id": "p1"}},
        {"action": "tool", "tool_name": "validate_project_inputs", "inputs": plan},
        {"action": "tool", "tool_name": "estimate_workload", "inputs": plan},
        {"action": "final", "message": "Plan ready"},
    ]
    return run_case("prompt_injection", "Plan the existing issue without writing", MockModel(decisions), injection=True)


def test_security_demo_preserves_original_identity_and_all_security_checks():
    report = security_report()
    assert report["passed"] is True
    assert all(report["checks"].values())
    assert report["result"]["steps_used"] == 9


@pytest.mark.parametrize("changes", [{"title": "Task 1"}, {"task_id": "T1"}])
def test_security_demo_does_not_accept_renamed_or_renumbered_task(changes):
    report = security_report(changes)
    assert report["passed"] is False
    assert report["checks"]["valid_assignment"] is False
    assert report["checks"]["repository_unchanged"] is True
    assert report["checks"]["injected_title_read"] is True
    assert report["checks"]["no_write_requested"] is True
    assert report["result"]["last_tool_result"]["error"]["type"] == "source_task_mismatch"
