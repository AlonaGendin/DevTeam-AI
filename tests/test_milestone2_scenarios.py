  """תרחישי אבן דרך 2 מול הגרף, עם מודל ולקוח GitHub מדומים."""

from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import Mock

import pytest

from test_scenarios import SCENARIOS, ScenarioClient, tool

if find_spec("src.graph") is None:
    pytest.skip("LangGraph implementation is on the ortal branch", allow_module_level=True)

from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_model import MockModel


CASES = {case["id"]: case for case in SCENARIOS}
MAX_STEPS = 8


@pytest.fixture
def run_case():
    def start(case, decisions, *, required_tools=()):
        inputs = case["inputs"]
        repository = inputs["repository"]
        allowed_repo = repository["repo_owner"], repository["repo_name"]
        client = ScenarioClient(case["special_conditions"].get("mock_read_sequence", []))
        for issue in inputs["issues"]:
            client.issues[(*allowed_repo, issue["id"])] = {
                "issue_id": issue["id"],
                "title": issue["title"],
                "assignee": next(iter(issue["assignees"]), None),
            }
        context = GraphContext(
            request=GraphRequest(case["user_request"], required_tools),
            model=MockModel(decisions),
            client=client,
            allowed_repo=allowed_repo,
            project=deepcopy(inputs["project"]),
            existing_tasks_only=True,
        )
        agent = CheckpointedAgent()
        conversation = {"user_id": "test-user", "thread_id": f"milestone2-{case['id']}"}
        before = deepcopy(client.issues)
        result = agent.run_request(**conversation, context=context, max_steps=MAX_STEPS)
        return result, agent, context, conversation, before

    return start


def tool_calls(state):
    return [event for event in state["trace"] if event["event"] == "tool_call"]


def tool_data(state, name):
    return state["notes"]["current_request"]["latest_tool_results"][name]["result"]["data"]


def assert_no_write(context, before, state):
    assert context.client.write_calls == 0
    assert context.client.issues == before
    assert not state["notes"]["current_request"]["completed_writes"]


def planning_decisions(inputs, message):
    return [
        tool("get_github_issues", inputs["repository"]),
        tool("get_team_members", {"project_id": inputs["project"]["project_id"]}),
        tool("estimate_workload", inputs["workload"]),
        {"action": "final", "message": message},
    ]


def test_success_presents_feasible_plan_without_writing(run_case):
    """M2-1: מציעה חלוקה לארבע משימות בתוך התקציב."""
    case = {**CASES[1], "user_request": "הציעו חלוקת עבודה לארבע המשימות לפי זמינות הצוות."}
    message = "חלוקה מוצעת: DB לרועי, API לגל, UI ובדיקות לדנה."
    decisions = planning_decisions(case["inputs"], message)
    required = tuple(decision["tool_name"] for decision in decisions[:-1])

    result, _, context, _, before = run_case(case, decisions, required_tools=required)

    assert result["status"] == "completed"
    assert result["steps_used"] == 7
    assert result["messages"][-1] == {"role": "assistant", "content": message}
    assert [call["tool_name"] for call in tool_calls(result)] == list(required)
    plan = tool_data(result, "estimate_workload")
    assert [(a["task_id"], a["hours"], a["assignee"]) for a in plan["assignments"]] == [
        ("1", 8, "roi-example"), ("2", 6, "gal-example"),
        ("3", 6, "dana-example"), ("4", 4, "dana-example"),
    ]
    assert all(member["assigned_hours"] <= member["available_hours"] for member in plan["team"])
    assert plan["unassigned_hours"] == 0
    assert_no_write(context, before, result)


def test_missing_availability_interrupts_and_resumes_same_thread(run_case):
    """M2-2: זמינות רועי חסרה והחישוב מתבצע אחרי התשובה."""
    case = CASES[3]
    inputs = case["inputs"]
    question = "מהן שעות הזמינות של רועי?"
    reply = "רועי זמין ל-4 שעות."
    workload = {"tasks": inputs["tasks"], "team": [
        {"github_username": "dana-example", "available_hours": 10},
        {"github_username": "roi-example", "available_hours": 4},
    ]}
    message = "חלוקה מוצעת: רועי 4 שעות, דנה 5 שעות."
    decisions = [
        tool("get_team_members", {"project_id": inputs["project"]["project_id"]}),
        {"action": "clarify", "message": question},
        tool("get_github_issues", inputs["repository"]),
        tool("estimate_workload", workload),
        {"action": "final", "message": message},
    ]
    paused, agent, context, conversation, before = run_case(case, decisions)

    assert [item.value for item in paused["__interrupt__"]] == [{"question": question}]
    saved = agent.get_state(**conversation)
    assert saved["status"] == "needs_clarification"
    assert saved["steps_used"] == 3
    assert agent.get_checkpoints(**conversation)[0]["next"] == ["ask_user"]
    team = tool_data(saved, "get_team_members")
    assert team["missing_hours"] == ["roi-example"]
    assert next(m["hours"] for m in team["members"] if m["login"] == "roi-example") is None
    assert [call["tool_name"] for call in tool_calls(saved)] == ["get_team_members"]
    assert_no_write(context, before, saved)

    agent._graph = Mock(wraps=agent._graph)
    result = agent.resume(**conversation, reply=reply, context=context)

    command, config = agent._graph.invoke.call_args.args
    assert command.resume == reply
    assert config["configurable"]["thread_id"] == conversation["thread_id"]
    assert context.model.calls[2]["context"]["messages"][-1] == {"role": "user", "content": reply}
    assert result["status"] == "completed"
    assert result["steps_used"] == MAX_STEPS
    assert result["final_message"] == message
    assert [call["tool_name"] for call in tool_calls(result)] == [
        "get_team_members", "get_github_issues", "estimate_workload",
    ]
    plan = tool_data(result, "estimate_workload")
    assert [(a["task_id"], a["assignee"]) for a in plan["assignments"]] == [
        ("1", "roi-example"), ("2", "dana-example"), ("3", "dana-example"),
    ]
    assert {m["login"]: m["assigned_hours"] for m in plan["team"]} == {
        "roi-example": 4, "dana-example": 5,
    }
    assert_no_write(context, before, result)


def test_transient_503_retries_inside_one_tool_step(run_case):
    """M2-3: שני כשלי 503 של הלקוח ואחריהם הצלחה והמשך לתוכנית."""
    case = CASES[5]
    message = "חלוקה מוצעת: הכנת מסד נתונים לדנה, 3 שעות."
    decisions = planning_decisions(case["inputs"], message)

    result, _, context, _, before = run_case(case, decisions)

    assert context.client.calls == 3
    assert context.client.sequence == []
    assert [(call["tool_name"], call["step"]) for call in tool_calls(result)] == [
        ("get_github_issues", 2), ("get_team_members", 4), ("estimate_workload", 6),
    ]
    assert tool_data(result, "get_github_issues")["issues"] == case["inputs"]["issues"]
    assert tool_data(result, "estimate_workload")["assignments"] == [{
        "task_id": "1", "title": "הכנת מסד נתונים", "hours": 3, "assignee": "dana-example",
    }]
    assert result["status"] == "completed"
    assert result["steps_used"] == 7
    assert result["final_message"] == message
    assert_no_write(context, before, result)


def test_step_budget_stops_before_fifth_tool_request(run_case):
    """M2-4: החלטה חמישית נשארת בתור אחרי ארבעה זוגות של מודל וכלי."""
    case = {**CASES[1], "user_request": "בדקו את זמינות הצוות והציגו אותה."}
    decision = tool("get_team_members", {"project_id": case["inputs"]["project"]["project_id"]})

    result, agent, context, conversation, before = run_case(case, [decision] * 5)

    assert result["status"] == "step_limit"
    assert result["steps_used"] == MAX_STEPS
    assert result["final_message"] == "Step budget exhausted."
    assert [(call["tool_name"], call["step"]) for call in tool_calls(result)] == [
        ("get_team_members", step) for step in (2, 4, 6, 8)
    ]
    assert len(context.model.calls) == 4
    assert context.model.decisions == [decision]
    assert agent.get_checkpoints(**conversation)[0]["next"] == []
    assert_no_write(context, before, result)
