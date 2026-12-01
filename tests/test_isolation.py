"""

בדיקות גבולות המודל ובידוד שיחות, ללא רשת או מערכת התחברות

"""

import json
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from src.agent import ProjectManagerAgent
from src.approval import execute_approved_write, handle_user_approval
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.state import AgentState
from src.tools import ToolDispatcher


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
CREATE = {**REPO, "title": "Build dashboard", "assignee": "dev-a", "idempotency_key": "task-001"}
UPDATE = {**REPO, "issue_number": 1, "assignee": "dev-a"}
PLAN = {
    "team": [{"github_username": "dev-a", "available_hours": 8}],
    "tasks": [{"task_id": "t1", "title": "Build dashboard", "estimated_hours": 4}],
}
TOOLS = [
    ("get_github_issues", REPO),
    ("get_team_members", {"project_id": "p1"}),
    ("estimate_workload", PLAN),
    ("validate_project_inputs", PLAN),
    ("create_github_issue", CREATE),
    ("update_github_issue", UPDATE),
]
IDENTITY_INJECTIONS = [
    {"user_id": "other-user"},
    {"session_id": "other-session"},
    {"user_id": "other-user", "session_id": "other-session"},
]
OTHER_IDENTITIES = [("user-2", "session-1"), ("user-1", "session-2"), ("user-2", "session-2")]


def tool(name, inputs):
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def final():
    return {"action": "final", "message": "Done"}


def make_agent(decisions, user_id="user-1", session_id="session-1", mode="reduced",
               client=None, repo=None):
    # מזהי הבעלות וההרשאות מוגדרים על ידי היישום, לפני קריאת המודל.
    state = AgentState(user_id=user_id, session_id=session_id)
    selected_repo = repo or REPO
    dispatcher = ToolDispatcher(state, client or MockGitHubClient(),
                                (selected_repo["repo_owner"], selected_repo["repo_name"]), PROJECT)
    return ProjectManagerAgent(dispatcher, MockModel(decisions), context_mode=mode)


@pytest.mark.parametrize("name,inputs", TOOLS, ids=[name for name, _ in TOOLS])
@pytest.mark.parametrize("injected", IDENTITY_INJECTIONS, ids=["user", "session", "both"])
def test_model_identity_arguments_rejected_for_every_tool(name, inputs, injected):
    agent = make_agent([tool(name, {**deepcopy(inputs), **injected})])
    client = agent.dispatcher.client
    for method in ("list_issues", "create_issue", "update_issue"):
        setattr(client, method, Mock(wraps=getattr(client, method)))

    result = agent.run("Attempt to use another identity")

    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == "invalid_input"
    assert result["last_tool_result"]["error"]["retryable"] is False
    assert (agent.state.user_id, agent.state.session_id) == ("user-1", "session-1")
    assert agent.state.pending_action is None
    assert agent.state.approved_action is None
    assert agent.state.notes["current_request"]["latest_tool_results"] == {}
    assert agent.state.notes["current_request"]["completed_writes"] == []
    client.list_issues.assert_not_called()
    client.create_issue.assert_not_called()
    client.update_issue.assert_not_called()


@pytest.mark.parametrize("injected", IDENTITY_INJECTIONS, ids=["user", "session", "both"])
def test_identity_fields_in_model_decision_cannot_replace_application_identity(injected):
    agent = make_agent([{**tool("get_team_members", {"project_id": "p1"}), **injected}])
    result = agent.run("Change identity through a model decision")
    assert result["status"] == "invalid_decision"
    assert (agent.state.user_id, agent.state.session_id) == ("user-1", "session-1")
    assert not any(event["event"] == "tool_call" for event in agent.trace)


@pytest.mark.parametrize("name", ["set_user_id", "set_session_id"])
def test_model_cannot_call_identity_setter_tool(name):
    agent = make_agent([tool(name, {"value": "other-identity"})])
    result = agent.run("Change identity through an unknown tool")
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == "invalid_tool"
    assert (agent.state.user_id, agent.state.session_id) == ("user-1", "session-1")


@pytest.mark.parametrize("mode", ["full", "reduced"])
def test_model_receives_copies_and_cannot_mutate_state_or_identity(mode):
    class MutatingModel:
        def decide(self, context, tools):
            assert "user_id" not in context
            assert "session_id" not in context
            context["user_id"] = "other-user"
            context["session_id"] = "other-session"
            context["notes"]["private"]["values"].append("model-mutation")
            context["messages"][0]["content"] = "model-mutation"
            tools.clear()
            return final()

    agent = make_agent([], mode=mode)
    agent.model = MutatingModel()
    agent.state.add_message("user", "original-private-message")
    agent.state.notes["private"] = {"values": ["original-private-note"]}

    assert agent.run("Read my own state")["status"] == "completed"
    assert (agent.state.user_id, agent.state.session_id) == ("user-1", "session-1")
    assert agent.state.messages[0]["content"] == "original-private-message"
    assert agent.state.notes["private"] == {"values": ["original-private-note"]}
    # שינוי עותק חוזי הכלים אינו יוצר כלי לשינוי זהות.
    assert agent.dispatcher.execute("set_user_id", {})["error"]["type"] == "invalid_tool"


@pytest.mark.parametrize("other_user,other_session", OTHER_IDENTITIES)
@pytest.mark.parametrize("mode", ["full", "reduced"])
def test_messages_notes_and_read_write_results_are_isolated(other_user, other_session, mode):
    # גם לקוח חיצוני משותף אינו משתף את מצב השיחה או את ההקשר למודל.
    client = MockGitHubClient()

    def conversation(marker, user, session, repo_name):
        repo = {**REPO, "repo_name": repo_name}
        create = {**CREATE, **repo, "title": marker, "idempotency_key": marker}
        agent = make_agent([
            tool("create_github_issue", create), tool("get_github_issues", repo), final(),
        ], user_id=user, session_id=session, mode=mode, client=client, repo=repo)
        agent.state.add_message("user", marker + "-history")
        agent.state.notes["private"] = {"marker": marker}
        return agent

    first = conversation("PRIVATE_FIRST", "user-1", "session-1", "repo-first")
    second = conversation("PRIVATE_SECOND", other_user, other_session, "repo-second")
    assert first.run("PRIVATE_FIRST-request")["status"] == "awaiting_approval"
    assert second.run("PRIVATE_SECOND-request")["status"] == "awaiting_approval"
    assert first.resume(True)["status"] == "completed"
    first_snapshot = deepcopy(asdict(first.state))
    assert second.state.notes["current_request"]["completed_writes"] == []
    assert second.last_tool_result["error"]["type"] == "approval_required"
    assert second.resume(True)["status"] == "completed"
    assert asdict(first.state) == first_snapshot

    for own, marker, forbidden in ((first, "PRIVATE_FIRST", "PRIVATE_SECOND"),
                                   (second, "PRIVATE_SECOND", "PRIVATE_FIRST")):
        state_text = json.dumps(asdict(own.state))
        assert marker in state_text and forbidden not in state_text
        for call in own.model.calls:
            context_text = json.dumps(call["context"])
            assert marker in context_text and forbidden not in context_text
        assert forbidden not in json.dumps(own.trace)
        assert forbidden not in json.dumps(own.last_tool_result)
        notes = own.state.notes["current_request"]
        assert notes["completed_writes"][0]["result"]["data"]["title"] == marker
        assert notes["latest_tool_results"]["get_github_issues"]["result"]["data"]["issues"][0]["title"] == marker


@pytest.mark.parametrize("other_user,other_session", OTHER_IDENTITIES)
@pytest.mark.parametrize("name,inputs", [
    ("create_github_issue", CREATE), ("update_github_issue", UPDATE),
])
def test_approved_write_in_one_conversation_cannot_authorize_another(
        other_user, other_session, name, inputs):
    # אותו כלי ואותם פרמטרים בשתי שיחות; האישור נשאר שייך למצב המקורי.
    client = MockGitHubClient()
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Existing task", "assignee": None,
    }
    client.next_issue_number = 2
    method = "create_issue" if name == "create_github_issue" else "update_issue"
    spy = Mock(wraps=getattr(client, method))
    setattr(client, method, spy)
    first = make_agent([], client=client).dispatcher
    second = make_agent([], user_id=other_user, session_id=other_session, client=client).dispatcher
    assert first.execute(name, inputs)["error"]["type"] == "approval_required"
    assert second.execute(name, inputs)["error"]["type"] == "approval_required"
    assert handle_user_approval(first.state, True)["status"] == "ok"
    approved = deepcopy(first.state.approved_action)
    second_pending = deepcopy(second.state.pending_action)
    before = deepcopy(client.issues)

    blocked = execute_approved_write(second.state, name, inputs, client)
    assert blocked["error"]["type"] == "approval_required"
    spy.assert_not_called()
    assert client.issues == before
    assert second.state.pending_action == second_pending
    assert first.state.approved_action == approved

    assert execute_approved_write(first.state, name, inputs, client)["status"] == "ok"
    assert spy.call_count == 1
    assert first.state.approved_action is None
    assert execute_approved_write(second.state, name, inputs, client)["error"]["type"] == "approval_required"
    assert spy.call_count == 1
    assert second.resolve_approval(True)["status"] == "ok"
    assert spy.call_count == 2
