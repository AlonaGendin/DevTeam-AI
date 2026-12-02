"""

אימות סכמות פלט המודל באמצעות SDK ומודל מדומים בלבד

"""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agent import ProjectManagerAgent
from src.gemini_model import GeminiModel
from src.llm_context_experiment import EXPECTED_ANSWER, ask_model, check_answer
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.model_schemas import InvalidModelOutput
from src.state import AgentState
from src.tools import ToolDispatcher


def sdk_response(value):
    return SimpleNamespace(models=SimpleNamespace(generate_content=Mock(return_value=SimpleNamespace(
        text=json.dumps(value), usage_metadata=SimpleNamespace(prompt_token_count=12)))))


def agent_for(model):
    client = MockGitHubClient()
    client.list_issues = Mock(wraps=client.list_issues)
    client.create_issue = Mock(wraps=client.create_issue)
    return ProjectManagerAgent(ToolDispatcher(AgentState("user-1", "session-1"), client,
                                ("owner", "repo"), {"project_id": "p1", "members": []}), model)


@pytest.mark.parametrize("decision,expected_status", [
    ({"action": "final", "message": "Done"}, "completed"),
    ({"action": "clarify", "message": "Which project?"}, "needs_clarification"),
    ({"action": "out_of_scope", "message": "Outside scope"}, "out_of_scope"),
    ({"action": "tool", "tool_name": "get_team_members", "inputs": {"project_id": "p1"}}, "completed"),
])
def test_valid_decision_schema_preserves_agent_behavior(decision, expected_status):
    assert GeminiModel(client=sdk_response(decision)).decide({}, []) == decision
    decisions = [decision]
    if decision["action"] == "tool":
        decisions.append({"action": "final", "message": "Done"})
    result = agent_for(MockModel(decisions)).run("Inspect project")
    assert result["status"] == expected_status


@pytest.mark.parametrize("decision", [
    {}, {"action": "unknown"}, {"action": "final", "message": " "},
    {"action": "final", "message": 12},
    {"action": "final", "message": "Done", "user_id": "other-user"},
    {"action": "tool", "tool_name": "get_team_members"},
    {"action": "tool", "tool_name": "get_team_members", "inputs": []},
    {"action": "tool", "tool_name": 12, "inputs": {}},
])
def test_invalid_decision_rejected_by_adapter_and_agent_before_tool_execution(decision):
    model = GeminiModel(client=sdk_response(decision))
    with pytest.raises(InvalidModelOutput):
        model.decide({}, [])
    # גם מתאם שאינו Gemini חייב לעבור את הסכמה בלולאה.
    for source in (model, MockModel([decision])):
        agent = agent_for(source)
        result = agent.run("Inspect project")
        assert result["status"] == "invalid_decision"
        agent.dispatcher.client.list_issues.assert_not_called()
        agent.dispatcher.client.create_issue.assert_not_called()
        assert agent.state.pending_action is None


def test_valid_envelope_does_not_bypass_tool_input_schema():
    decision = {"action": "tool", "tool_name": "get_team_members", "inputs": {}}
    result = agent_for(GeminiModel(client=sdk_response(decision))).run("Inspect project")
    assert result["status"] == "tool_error"
    assert result["last_tool_result"]["error"]["type"] == "invalid_input"


def test_valid_envelope_does_not_bypass_repository_permission():
    decision = {"action": "tool", "tool_name": "get_github_issues",
                "inputs": {"repo_owner": "owner", "repo_name": "other"}}
    agent = agent_for(GeminiModel(client=sdk_response(decision)))
    result = agent.run("Inspect other repository")
    assert result["last_tool_result"]["error"]["type"] == "permission_denied"
    agent.dispatcher.client.list_issues.assert_not_called()


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_numbers_are_rejected(constant):
    sdk = sdk_response({})
    sdk.models.generate_content.return_value.text = (
        '{"action":"tool","tool_name":"estimate_workload","inputs":{"hours":' + constant + '}}')
    with pytest.raises(InvalidModelOutput):
        GeminiModel(client=sdk).decide({}, [])
    sdk.models.generate_content.return_value.text = json.dumps(EXPECTED_ANSWER).replace('13', constant, 1)
    with pytest.raises(InvalidModelOutput):
        ask_model(sdk, {})


def test_valid_context_answer_preserves_metrics_and_correctness_check():
    answer, tokens, elapsed = ask_model(sdk_response(EXPECTED_ANSWER), {})
    assert answer == EXPECTED_ANSWER
    assert tokens == 12 and elapsed >= 0
    assert check_answer(answer) == {}


def test_context_schema_does_not_replace_semantic_correctness_check():
    wrong = deepcopy(EXPECTED_ANSWER)
    wrong["required_hours"] = 14
    answer, _, _ = ask_model(sdk_response(wrong), {})
    assert check_answer(answer)["required_hours"] == {"expected": 13, "actual": 14}


def malformed_answer(case):
    value = deepcopy(EXPECTED_ANSWER)
    if case == "missing_field": del value["tasks"]
    elif case == "tasks_wrong_type": value["tasks"] = {}
    elif case == "missing_title": del value["tasks"][0]["title"]
    elif case == "hours_wrong_type": value["tasks"][0]["estimated_hours"] = "4"
    elif case == "boolean_hours": value["tasks"][0]["estimated_hours"] = True
    elif case == "team_wrong_type": value["team"] = []
    elif case == "team_value_wrong_type": value["team"]["ortal"] = "10"
    elif case == "total_wrong_type": value["required_hours"] = "13"
    elif case == "boolean_wrong_type": value["capacity_sufficient"] = "true"
    elif case == "extra_field": value["unexpected"] = "value"
    return value


@pytest.mark.parametrize("case", [
    "missing_field", "tasks_wrong_type", "missing_title", "hours_wrong_type", "boolean_hours",
    "team_wrong_type", "team_value_wrong_type", "total_wrong_type", "boolean_wrong_type", "extra_field",
])
def test_invalid_context_answer_rejected_before_use(case):
    with pytest.raises(InvalidModelOutput):
        ask_model(sdk_response(malformed_answer(case)), {})
