"""

בדיקות לשילוב הזיכרון וצמצום ההקשר בלולאת הסוכן

"""

import pytest
from src.agent import ProjectManagerAgent
from src.mock_model import MockModel
from src.mock_github import MockGitHubClient
from src.state import AgentState
from src.tools import ToolDispatcher

REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PLAN = {"team": [{"github_username": "dev-a", "available_hours": 8}],
        "tasks": [{"task_id": "t1", "title": "Build dashboard", "estimated_hours": 4}]}
CREATE = {**REPO, "title": "Build dashboard", "assignee": "dev-a", "idempotency_key": "task-001"}


def tool(name, inputs):
    return {"action": "tool", "tool_name": name, "inputs": inputs}


def final():
    return {"action": "final", "message": "Done"}


def make_agent(decisions, mode="reduced", user_id="user-1", session_id="session-1"):
    state = AgentState(user_id=user_id, session_id=session_id, max_steps=20)
    dispatcher = ToolDispatcher(state, MockGitHubClient(), ("test-owner", "demo"),
                                {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]})
    return ProjectManagerAgent(dispatcher, MockModel(decisions), context_mode=mode)


def test_reduced_context_preserves_request_and_tool_data():
    agent = make_agent([tool("get_github_issues", REPO),
                        tool("get_team_members", {"project_id": "p1"}),
                        tool("validate_project_inputs", PLAN),
                        tool("estimate_workload", PLAN), final()])
    assert agent.run("Plan project")["status"] == "completed"
    context = agent.model.calls[-1]["context"]
    assert len(context["messages"]) == 4
    assert len(agent.state.messages) > 4
    note = context["notes"]["current_request"]
    assert note["user_message"] == "Plan project"
    assert note["latest_tool_results"]["get_team_members"]["result"]["data"]["members"][0]["hours"] == 8
    assert note["latest_tool_results"]["estimate_workload"]["result"]["data"]["assignments"][0]["assignee"] == "dev-a"
    assert note["latest_tool_results"]["validate_project_inputs"]["inputs"] == PLAN


def test_full_context_mode():
    agent = make_agent([tool("get_github_issues", REPO),
                        tool("get_team_members", {"project_id": "p1"}), final()], mode="full")
    assert agent.run("Plan project")["status"] == "completed"
    assert len(agent.model.calls[-1]["context"]["messages"]) == 5


def test_approval_and_write_result_preserved():
    agent = make_agent([tool("create_github_issue", CREATE), tool("get_github_issues", REPO), final()])
    assert agent.run("Create issue")["status"] == "awaiting_approval"
    assert agent.state.notes["current_request"]["completed_writes"] == []
    assert agent.dispatcher.client.issues == {}
    result = agent.resume(True)
    assert result["status"] == "completed"
    assert result["steps_used"] == 6
    writes = agent.model.calls[-1]["context"]["notes"]["current_request"]["completed_writes"]
    assert len(writes) == 1
    assert writes[0]["inputs"] == CREATE
    assert writes[0]["result"]["data"]["assignee"] == "dev-a"


def test_rejected_write_not_saved_as_success():
    agent = make_agent([tool("create_github_issue", CREATE)])
    agent.run("Create issue")
    assert agent.resume(False)["status"] == "approval_rejected"
    assert agent.state.notes["current_request"]["completed_writes"] == []
    assert agent.dispatcher.client.issues == {}


def test_new_request_clears_current_request_results():
    agent = make_agent([tool("get_team_members", {"project_id": "p1"}), final(), final()])
    agent.state.notes["existing_note"] = "keep"
    agent.run("First request")
    agent.run("Second request")
    notes = agent.model.calls[-1]["context"]["notes"]
    assert notes["current_request"]["user_message"] == "Second request"
    assert notes["current_request"]["latest_tool_results"] == {}
    assert notes["existing_note"] == "keep"


@pytest.mark.parametrize("user_id,session_id", [("user-2", "session-1"), ("user-1", "session-2")])
def test_notes_isolated_between_agents(user_id, session_id):
    first = make_agent([final()])
    second = make_agent([final()], user_id=user_id, session_id=session_id)
    first.run("Private first request")
    second.run("Second request")
    assert first.state.notes["current_request"]["user_message"] == "Private first request"
    assert second.state.notes["current_request"]["user_message"] == "Second request"


def test_invalid_context_mode():
    with pytest.raises(ValueError):
        make_agent([final()], mode="unknown")
