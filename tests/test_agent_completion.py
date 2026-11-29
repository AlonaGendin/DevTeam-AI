"""

בדיקות בקרת השלמה של תרחישים מוגדרים מראש

"""
from src.agent import ProjectManagerAgent
from src.mock_model import MockModel
from src.mock_github import MockGitHubClient
from src.state import AgentState
from src.tools import ToolDispatcher
import pytest
import json
from pathlib import Path
from unittest.mock import Mock

REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
CREATE = {**REPO, "title": "Build dashboard", "idempotency_key": "task-001"}
TEAM = {"project_id": "p1"}


def tool(name, inputs):
    return {"action": "tool", "tool_name": name, "inputs": inputs}


def final():
    return {"action": "final", "message": "Done"}


def make_agent(decisions):
    state = AgentState(user_id="user-1", session_id="session-1", max_steps=25)
    dispatcher = ToolDispatcher(state, MockGitHubClient(), ("test-owner", "demo"),
                                {**TEAM, "members": [{"login": "dev-a", "hours": 8}]})
    return ProjectManagerAgent(dispatcher, MockModel(decisions))


def test_premature_final_is_incomplete():
    agent = make_agent([final()])
    result = agent.run("Create issue", required_tools=["create_github_issue"])
    assert result["status"] == "incomplete"
    assert "create_github_issue" in result["message"]
    assert agent.dispatcher.client.issues == {}
    assert any(e["event"] == "completion_check_failed" for e in agent.trace)


def test_read_only_completion():
    agent = make_agent([tool("get_team_members", TEAM), final()])
    assert agent.run("Show team", required_tools=["get_team_members"])["status"] == "completed"
    assert agent.dispatcher.client.issues == {}


def test_approved_write_completes_requirement():
    agent = make_agent([tool("create_github_issue", CREATE), final()])
    assert agent.run("Create issue", required_tools=["create_github_issue"])["status"] == "awaiting_approval"
    assert agent.dispatcher.client.issues == {}
    assert agent.resume(True)["status"] == "completed"
    assert len(agent.dispatcher.client.issues) == 1


def test_rejected_write_does_not_complete():
    agent = make_agent([tool("create_github_issue", CREATE)])
    agent.run("Create issue", required_tools=["create_github_issue"])
    assert agent.resume(False)["status"] == "approval_rejected"
    assert agent.dispatcher.client.issues == {}


def test_previous_request_cannot_satisfy_requirement():
    agent = make_agent([tool("get_team_members", TEAM), final(), final()])
    assert agent.run("Show team", required_tools=["get_team_members"])["status"] == "completed"
    assert agent.run("Read again", required_tools=["get_team_members"])["status"] == "incomplete"


def test_requirements_reset_for_new_request():
    agent = make_agent([final(), final()])
    assert agent.run("Read team", required_tools=["get_team_members"])["status"] == "incomplete"
    assert agent.run("Give advice")["status"] == "completed"


def test_clarification_still_allowed():
    agent = make_agent([{"action": "clarify", "message": "Which task?"}])
    assert agent.run("Create issue", required_tools=["create_github_issue"])["status"] == "needs_clarification"


def test_unknown_requirement_rejected():
    agent = make_agent([final()])
    assert agent.run("Merge PR", required_tools=["merge_pr"])["status"] == "invalid_input"
    assert agent.model.calls == []


def update_action(number, assignee="dev-a"):
    return {"tool_name": "update_github_issue",
            "inputs": {**REPO, "issue_number": number, "assignee": assignee}}


def make_update_agent(actions):
    agent = make_agent([tool(a["tool_name"], a["inputs"]) for a in actions] + [final()])
    agent.dispatcher.project["members"].append({"login": "dev-b", "hours": 8})
    for number in (1, 2):
        agent.dispatcher.client.issues[("test-owner", "demo", number)] = {
            "issue_id": number, "title": f"Task {number}", "assignee": None,
        }
    return agent


@pytest.mark.parametrize("actions", [
    [update_action(1)],
    [update_action(1), update_action(1)],
    [update_action(1), update_action(2, "dev-b")],
    [update_action(1), update_action(2), update_action(2, "dev-b")],
])
def test_partial_duplicate_wrong_or_superseded_updates_are_incomplete(actions):
    agent = make_update_agent(actions)
    result = agent.run("Update both tasks", required_tools=["update_github_issue"],
                       required_writes=[update_action(1), update_action(2)])
    while result["status"] == "awaiting_approval":
        result = agent.resume(True)
    assert result["status"] == "incomplete"
    assert agent.trace[-2]["event"] == "completion_check_failed"
    assert agent.trace[-2]["missing_required_writes"] == [update_action(2)]


def test_exact_required_updates_complete():
    actions = [update_action(1), update_action(2)]
    agent = make_update_agent(actions)
    result = agent.run("Update both tasks", required_writes=actions)
    # הגדרות הבקרה מועתקות כדי ששינוי חיצוני לא יבטל דרישות במהלך אישורים.
    actions.clear()
    assert len(agent.required_writes) == 2
    result = agent.resume(True)
    assert result["status"] == "awaiting_approval"
    assert agent.model.calls[-1]["context"]["missing_required_writes"] == [update_action(2)]
    assert agent.resume(True)["status"] == "completed"


def test_required_writes_reset_and_previous_request_cannot_satisfy_them():
    action = update_action(1)
    agent = make_update_agent([action])
    agent.run("Update task", required_writes=[action])
    assert agent.resume(True)["status"] == "completed"
    agent.model.decisions = [final(), final()]
    assert agent.run("Update again", required_writes=[action])["status"] == "incomplete"
    assert agent.run("No updates requested")["status"] == "completed"
    assert agent.required_writes == ()


@pytest.mark.parametrize("required", [
    "update_github_issue", [None], [update_action(1), update_action(1)],
    [{"tool_name": "get_team_members", "inputs": TEAM}],
    [{"tool_name": "update_github_issue", "inputs": {}}],
])
def test_invalid_required_writes_rejected_before_model_call(required):
    agent = make_agent([final()])
    assert agent.run("Update", required_writes=required)["status"] == "invalid_input"
    assert agent.model.calls == []


def test_scenario_1_four_updates_with_separate_approvals_within_budget():
    case = json.loads((Path(__file__).parent / "fixtures" / "scenarios.json")
                      .read_text(encoding="utf-8"))["scenarios"][0]
    inputs = case["inputs"]
    repo = {key: inputs["repository"][key] for key in ("repo_owner", "repo_name")}
    expected = {1: "roi-example", 2: "gal-example", 3: "dana-example", 4: "dana-example"}
    actions = [{"tool_name": "update_github_issue", "inputs": {
        **repo, "issue_number": number, "assignee": assignee,
    }} for number, assignee in expected.items()]
    decisions = [
        tool("get_github_issues", repo),
        tool("get_team_members", {"project_id": inputs["project"]["project_id"]}),
        tool("validate_project_inputs", inputs["workload"]),
        tool("estimate_workload", inputs["workload"]),
        *[tool(a["tool_name"], a["inputs"]) for a in actions], final(),
    ]
    client = MockGitHubClient()
    for issue in inputs["issues"]:
        client.issues[(repo["repo_owner"], repo["repo_name"], issue["id"])] = {
            "issue_id": issue["id"], "title": issue["title"], "assignee": None,
        }
    client.update_issue = Mock(wraps=client.update_issue)
    state = AgentState("scenario-user", "scenario-1-approved", max_steps=25)
    agent = ProjectManagerAgent(ToolDispatcher(
        state, client, (repo["repo_owner"], repo["repo_name"]), inputs["project"],
    ), MockModel(decisions))
    result = agent.run(case["user_request"], required_tools=[
        "get_github_issues", "get_team_members", "validate_project_inputs", "estimate_workload",
    ], required_writes=actions)

    for index, action in enumerate(actions):
        assert result["status"] == "awaiting_approval"
        assert result["pending_action"] == action
        # כל כתיבה קודמת אושרה; הכתיבה הנוכחית טרם התבצעה.
        assert client.update_issue.call_count == index
        assert len([e for e in agent.trace if e["event"] == "approved_write"]) == index
        for number, assignee in expected.items():
            actual = client.issues[(repo["repo_owner"], repo["repo_name"], number)]["assignee"]
            assert actual == (assignee if number <= index else None)

        plan = result["work_plan"]
        assert {int(a["task_id"]): a["assignee"] for a in plan["assignments"]} == expected
        assert all(m["assigned_hours"] <= m["available_hours"] for m in plan["team"])
        assert plan["unassigned_hours"] == 0
        # הודעת המשתמש כוללת את כל התוכנית לפני בקשת האישור.
        message = result["message"]
        approval_position = message.index("User approval required.")
        for assignment in plan["assignments"]:
            assert message.index(f"{assignment['task_id']}: {assignment['title']}") < approval_position
            assert assignment["assignee"] in message[:approval_position]
        assert result["steps_used"] <= 25
        result = agent.resume(True)

    assert result["status"] == "completed"
    assert result["steps_used"] == 21
    assert client.update_issue.call_count == 4
    assert len([e for e in agent.trace if e["event"] == "human_decision" and e["approved"]]) == 4
    assert {key[2]: issue["assignee"] for key, issue in client.issues.items()} == expected
    # אימות עומס לפי השיוכים שנכתבו בפועל, ולא רק לפי התוכנית.
    for member in inputs["project"]["members"]:
        actual_hours = sum(task["estimated_hours"] for task in inputs["workload"]["tasks"]
                           if expected[int(task["task_id"])] == member["login"])
        assert actual_hours <= member["hours"]
    assert agent.resume(True)["status"] == "no_pending_action"
    assert client.update_issue.call_count == 4
