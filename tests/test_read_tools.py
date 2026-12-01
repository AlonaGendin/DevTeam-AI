"""

בדיקות לכלים 1–3 וללקוח הקריאה המדומה

"""

import pytest
from unittest.mock import Mock
from jsonschema import validate
from src.mock_read import DemoGitHubReadClient
from src.read_tools import (
    get_github_issues, get_github_issues_tool,
    get_team_members, get_team_members_tool,
    estimate_workload, estimate_workload_tool,
)

REPO = ("owner", "DevTeam-AI")


def read_inputs(**changes):
    return {"repo_owner": REPO[0], "repo_name": REPO[1], **changes}


def project():
    return {"project_id": "p1", "members": [
        {"login": "dev-a", "hours": 10}, {"login": "dev-b", "hours": 8}
    ]}


def workload():
    return {"team": [
        {"github_username": "dev-a", "available_hours": 10},
        {"github_username": "dev-b", "available_hours": 8},
    ], "tasks": [
        {"task_id": "1", "title": "Login", "estimated_hours": 4},
        {"task_id": "2", "title": "Database", "estimated_hours": 6},
        {"task_id": "3", "title": "Tests", "estimated_hours": 3},
    ]}


def assert_error(result, error_type):
    assert result["status"] == "error"
    assert result["data"] is None
    assert result["error"]["type"] == error_type


# כלי 1 – קריאת משימות והרשאות

def test_read_success():
    result = get_github_issues(read_inputs(), DemoGitHubReadClient(), REPO)
    validate(result, get_github_issues_tool["output_schema"])
    assert result["status"] == "ok"
    assert result["data"]["issues"][0]["id"] == 12


def test_read_closed():
    result = get_github_issues(read_inputs(state="closed"), DemoGitHubReadClient(), REPO)
    assert result["data"]["issues"] == []


def test_read_invalid_input():
    client = DemoGitHubReadClient()
    assert_error(get_github_issues(read_inputs(state="bad"), client, REPO), "invalid_input")
    assert client.calls == 0


def test_read_forbidden_repository():
    client = DemoGitHubReadClient()
    assert_error(get_github_issues(read_inputs(repo_name="other"), client, REPO), "permission_denied")
    assert client.calls == 0


def test_read_recovers_from_timeout():
    client = DemoGitHubReadClient(fail_once=True)
    assert get_github_issues(read_inputs(), client, REPO)["status"] == "ok"
    assert client.calls == 2


@pytest.mark.parametrize("fail_once", [False, True])
def test_read_passes_timeout_to_client(fail_once):
    client = DemoGitHubReadClient(fail_once=fail_once)
    client.list_issues = Mock(wraps=client.list_issues)

    result = get_github_issues(read_inputs(), client, REPO)

    assert result["status"] == "ok"
    assert client.list_issues.call_count == (2 if fail_once else 1)
    for call in client.list_issues.call_args_list:
        assert call.kwargs["timeout"] == 3


def test_read_persistent_timeout():
    class FailingClient:
        calls = 0
        def list_issues(self, **kwargs):
            self.calls += 1
            raise TimeoutError("Simulated timeout")
    client = FailingClient()
    result = get_github_issues(read_inputs(), client, REPO)
    assert_error(result, "transient_failure")
    assert result["error"]["retryable"] is True
    assert client.calls == 3


def test_read_invalid_output():
    class BadClient:
        def list_issues(self, **kwargs):
            return [{"id": -1}]
    assert_error(get_github_issues(read_inputs(), BadClient(), REPO), "invalid_output")


# כלי 2 – חברי צוות וזמינות

def test_team_success():
    result = get_team_members({"project_id": "p1"}, project())
    validate(result, get_team_members_tool["output_schema"])
    assert result["data"]["members"] == project()["members"]
    assert result["data"]["missing_hours"] == []


def test_team_missing_hours():
    data = project()
    data["members"][0].pop("hours")
    result = get_team_members({"project_id": "p1"}, data)
    assert result["data"]["missing_hours"] == ["dev-a"]


def test_team_forbidden_project():
    assert_error(get_team_members({"project_id": "other"}, project()), "permission_denied")


def test_team_invalid_input():
    assert_error(get_team_members({"project_id": " "}, project()), "invalid_input")


def test_team_invalid_data():
    data = project()
    data["members"][0]["hours"] = -1
    assert_error(get_team_members({"project_id": "p1"}, data), "invalid_project_data")


@pytest.mark.parametrize("project_data", [
    None, [], "invalid", 0, {}, {"project_id": None}, {"project_id": ""},
    {"project_id": 12}, {"project_id": "p1", "members": None},
    {"project_id": "p1", "members": [None]},
])
def test_team_corrupt_project_returns_schema_valid_error(project_data):
    result = get_team_members({"project_id": "p1"}, project_data)
    assert_error(result, "invalid_project_data")
    assert result["error"]["retryable"] is False
    validate(result, get_team_members_tool["output_schema"])


@pytest.mark.parametrize("hours", [None, 0])
def test_team_preserves_missing_and_zero_hours_semantics(hours):
    data = {"project_id": "p1", "members": [{"login": "dev-a", "hours": hours}]}
    result = get_team_members({"project_id": "p1"}, data)
    validate(result, get_team_members_tool["output_schema"])
    assert result["data"]["missing_hours"] == (["dev-a"] if hours is None else [])
    assert result["data"]["members"] == data["members"]


# כלי 3 – שיבוץ ובדיקת החיבור לכלי 4

def test_workload_success():
    result = estimate_workload(workload())
    validate(result, estimate_workload_tool["output_schema"])
    assert result["status"] == "ok"
    data = result["data"]
    assert [a["assignee"] for a in data["assignments"]] == ["dev-a", "dev-b", "dev-a"]
    assert sum(m["assigned_hours"] for m in data["team"]) == 13
    assert sum(m["remaining_hours"] for m in data["team"]) == 5
    assert data["unassigned_hours"] == 0


def test_workload_insufficient_capacity():
    data = workload()
    data["tasks"][1]["estimated_hours"] = 20
    result = estimate_workload(data)
    assert result["data"]["assignments"][1]["assignee"] is None
    assert result["data"]["unassigned_hours"] == 20


def test_workload_duplicate_members():
    data = workload()
    data["team"][1]["github_username"] = "DEV-A"
    assert_error(estimate_workload(data), "duplicate_member")


def test_workload_duplicate_tasks():
    data = workload()
    data["tasks"][1]["task_id"] = "1"
    assert_error(estimate_workload(data), "invalid_input")


def test_workload_negative_hours():
    data = workload()
    data["team"][0]["available_hours"] = -1
    assert_error(estimate_workload(data), "invalid_input")


def test_workload_zero_availability():
    data = workload()
    for member in data["team"]:
        member["available_hours"] = 0
    result = estimate_workload(data)
    assert result["data"]["unassigned_hours"] == 13
    assert all(m["utilization"] == 0 for m in result["data"]["team"])


def allocation_inputs(capacities, hours):
    return {
        "team": [{"github_username": login, "available_hours": value}
                 for login, value in capacities],
        "tasks": [{"task_id": str(i), "title": f"Task {i}", "estimated_hours": value}
                  for i, value in enumerate(hours, 1)],
    }


def test_workload_prefers_current_load_ratio():
    result = estimate_workload(allocation_inputs([("large", 10), ("small", 5)], [2, 2]))
    # אחרי המשימה הראשונה עומס small הוא 40%, ולכן נבחר large שעומסו אפס.
    assert [a["assignee"] for a in result["data"]["assignments"]] == ["small", "large"]


@pytest.mark.parametrize("reverse_team", [False, True])
def test_workload_tie_uses_smallest_sufficient_remaining_capacity(reverse_team):
    team = [("large", 8), ("small", 4)]
    result = estimate_workload(allocation_inputs(team[::-1] if reverse_team else team, [2, 2, 2, 2]))
    # במשימה הרביעית יחס העומס של שניהם 50%; היתרה הקטנה המספיקה היא של small.
    assert [a["assignee"] for a in result["data"]["assignments"]] == ["small", "large", "large", "small"]


def test_workload_sorts_tasks_descending_before_assigning():
    result = estimate_workload(allocation_inputs([("large", 5), ("small", 4)], [1, 4, 3]))
    assert [a["assignee"] for a in result["data"]["assignments"]] == ["large", "small", "large"]


def test_workload_keeps_primary_allocation_when_alternative_cannot_improve():
    result = estimate_workload(allocation_inputs([("large", 8), ("small", 4)], [2, 2, 2]))
    # התאמה מיטבית הייתה משייכת את שתי הראשונות ל-small; כאן נשמר יחס העומס.
    assert [a["assignee"] for a in result["data"]["assignments"]] == ["small", "large", "large"]


def test_workload_alternative_recovers_unassigned_tasks():
    # המסלול הראשי משאיר משימה של 3 שעות; התאמה מיטבית משבצת את כולן.
    result = estimate_workload(allocation_inputs(
        [("a", 10), ("b", 22), ("c", 14)], [8, 7, 8, 3, 5, 3, 4, 5],
    ))
    data = result["data"]
    assert data["unassigned_hours"] == 0
    assert all(a["assignee"] is not None for a in data["assignments"])
    assert all(m["assigned_hours"] <= m["available_hours"] for m in data["team"])
