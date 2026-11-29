"""

בדיקות בקרת השלמה של תרחישים מוגדרים מראש

"""
from src.agent import ProjectManagerAgent
from src.mock_model import MockModel
from src.mock_github import MockGitHubClient
from src.state import AgentState
from src.tools import ToolDispatcher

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
