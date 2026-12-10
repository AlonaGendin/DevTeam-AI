"""

בדיקות עצירה וחידוש להבהרה עם גרף ושמירת מצב אמיתיים
כל הנתונים והמודל מדומים ואין שימוש ברשת או במפתח
הבדיקות מיועדות להרצה בקולאב בגלל חסימת האבטחה המקומית

"""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel


QUESTION = "Which task should be planned?"
REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
CREATE = {**REPO, "title": "Build dashboard", "idempotency_key": "task-001"}


def clarify(question=QUESTION):
    """

    יוצר החלטה מדומה שמבקשת מידע חסר

    """
    return {"action": "clarify", "message": question}


def final():
    """

    יוצר החלטת סיום מדומה

    """
    return {"action": "final", "message": "Done"}


def tool(name, inputs):
    """

    יוצר החלטת כלי בלי לשנות את נתוני הקלט

    """
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def make_context(decisions, message="Plan a task", required_tools=()):
    """

    יוצר תלויות נפרדות לכל שיחה עם מודל ולקוח מדומים

    """
    return GraphContext(
        request=GraphRequest(message, required_tools),
        model=MockModel(decisions), client=MockGitHubClient(),
        allowed_repo=("test-owner", "demo"),
        project={"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]},
    )


def test_real_interrupt_exposes_question_and_saves_waiting_state():
    """

    בודקת עצירה אמיתית עם שאלה מוצגת ומצב שמור שממתין להבהרה

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    result = agent.run_request(user_id="u", thread_id="t", context=context)
    assert result["__interrupt__"][0].value == {"question": QUESTION}
    saved = agent.get_state(user_id="u", thread_id="t")
    assert saved["status"] == "needs_clarification"
    assert saved["steps_used"] == 1
    assert saved["final_message"] == QUESTION
    assert saved["messages"][-1] == {"role": "assistant", "content": QUESTION}
    assert len(context.model.calls) == 1
    snapshot = agent._graph.get_state({"configurable": {"thread_id": "t"}})
    assert snapshot.next == ("ask_user",)
    assert any(task.interrupts for task in snapshot.tasks)


def test_resume_uses_same_thread_and_appends_each_message_once():
    """

    בודקת חידוש באמצעות תשובה באותה שיחה בלי הפעלה חוזרת של אתחול הבקשה

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    agent._graph = Mock(wraps=agent._graph)
    result = agent.resume(user_id="u", thread_id="t", reply="Build dashboard", context=context)
    command, config = agent._graph.invoke.call_args.args
    assert command.resume == "Build dashboard"
    assert config == {"configurable": {"thread_id": "t"}}
    assert result["status"] == "completed"
    assert result["steps_used"] == 2
    assert result["messages"] == [
        {"role": "user", "content": "Plan a task"},
        {"role": "assistant", "content": QUESTION},
        {"role": "user", "content": "Build dashboard"},
        {"role": "assistant", "content": "Done"},
    ]
    assert context.model.calls[-1]["context"]["messages"] == result["messages"][:-1]
    events = result["trace"]
    assert len({event["event_id"] for event in events}) == len(events)
    assert sum(event["event"] == "request_initialized" for event in events) == 1
    assert sum(event["event"] == "clarification_requested" for event in events) == 1
    assert sum(event["event"] == "clarification_received" for event in events) == 1


def test_notes_tool_results_and_original_requirements_survive_resume():
    """

    בודקת שתוצאות כלים ופתקים נשמרים ושהחידוש אינו מאתחל דרישות חדשות

    """
    agent = CheckpointedAgent()
    context = make_context([
        tool("get_team_members", {"project_id": "p1"}), clarify(), final(),
    ], required_tools=("get_team_members",))
    agent.run_request(user_id="u", thread_id="t", context=context,
                      max_steps=8, initial_notes={"preferences": {"values": [1]}})
    before = agent.get_state(user_id="u", thread_id="t")
    assert before["steps_used"] == 3
    result = agent.resume(user_id="u", thread_id="t", reply="Dashboard", context=context)
    assert result["status"] == "completed"
    assert result["steps_used"] == 4
    assert result["notes"] == before["notes"]
    assert result["last_tool_result"] == before["last_tool_result"]
    assert result["required_tools"] == ["get_team_members"]
    assert result["run_policy"] == before["run_policy"]
    assert context.model.calls[-1]["context"]["missing_required_tools"] == []
    assert context.model.calls[-1]["context"]["remaining_steps"] == 4


@pytest.mark.parametrize("reply", [None, "", "   ", True, 1, {}, [], {"approved": True}])
def test_invalid_reply_is_rejected_before_graph_changes(reply):
    """

    בודקת שקלט שאינו תשובה טקסטואלית תקינה נדחה לפני שינוי המצב השמור

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    before = agent.get_state(user_id="u", thread_id="t")
    agent._graph = Mock(wraps=agent._graph)
    with pytest.raises(ValueError, match="nonempty clarification reply"):
        agent.resume(user_id="u", thread_id="t", reply=reply, context=context)
    agent._graph.invoke.assert_not_called()
    assert agent.get_state(user_id="u", thread_id="t") == before
    assert len(context.model.calls) == 1


def test_valid_reply_is_accepted_after_rejected_reply():
    """

    בודקת שדחיית קלט אינה צורכת את העצירה ואינה מונעת תשובה תקינה בהמשך

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    with pytest.raises(ValueError):
        agent.resume(user_id="u", thread_id="t", reply="", context=context)
    assert agent.resume(user_id="u", thread_id="t", reply="Dashboard", context=context)["status"] == "completed"


def test_other_user_cannot_load_or_resume_waiting_conversation():
    """

    בודקת בעלות לפני גישה לשמירה ולפני חידוש שיחה של משתמש אחר

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="owner", thread_id="private", context=context)
    agent._graph = Mock(wraps=agent._graph)
    with pytest.raises(PermissionError):
        agent.resume(user_id="outsider", thread_id="private", reply="Take over", context=context)
    agent._graph.get_state.assert_not_called()
    agent._graph.invoke.assert_not_called()
    assert len(context.model.calls) == 1


def test_two_waiting_threads_resume_independently():
    """

    בודקת שתשובה לשיחה אחת אינה משנה שיחה אחרת שעדיין ממתינה

    """
    agent = CheckpointedAgent()
    first_context = make_context([clarify("Question A"), final()], message="Private A")
    second_context = make_context([clarify("Question B"), final()], message="Private B")
    agent.run_request(user_id="u", thread_id="a", context=first_context)
    agent.run_request(user_id="u", thread_id="b", context=second_context)
    second_before = agent.get_state(user_id="u", thread_id="b")
    first = agent.resume(user_id="u", thread_id="a", reply="Answer A", context=first_context)
    assert first["status"] == "completed"
    assert agent.get_state(user_id="u", thread_id="b") == second_before
    second = agent.resume(user_id="u", thread_id="b", reply="Answer B", context=second_context)
    assert second["status"] == "completed"
    assert "Answer A" not in str(second)
    assert "Answer B" not in str(first)


def test_budget_exhaustion_after_resume_does_not_call_model_again():
    """

    בודקת ששמירת תשובה אינה מאפסת תקציב שכבר מוצה לפני העצירה

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context, max_steps=1)
    result = agent.resume(user_id="u", thread_id="t", reply="Dashboard", context=context)
    assert result["status"] == "step_limit"
    assert result["steps_used"] == 1
    assert len(context.model.calls) == 1
    assert sum(message["content"] == "Dashboard" for message in result["messages"]) == 1


def test_multiple_clarifications_keep_unique_messages_events_and_step_count():
    """

    בודקת שתי עצירות רצופות בלי כפל שאלות או תשובות ובלי איפוס צעדים

    """
    agent = CheckpointedAgent()
    context = make_context([clarify("First question"), clarify("Second question"), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    middle = agent.resume(user_id="u", thread_id="t", reply="First answer", context=context)
    assert middle["__interrupt__"][0].value == {"question": "Second question"}
    assert middle["steps_used"] == 2
    result = agent.resume(user_id="u", thread_id="t", reply="Second answer", context=context)
    assert result["steps_used"] == 3
    assert [message["content"] for message in result["messages"]] == [
        "Plan a task", "First question", "First answer", "Second question", "Second answer", "Done"]
    assert len({event["event_id"] for event in result["trace"]}) == len(result["trace"])
    assert sum(event["event"] == "clarification_received" for event in result["trace"]) == 2


def test_new_request_cannot_replace_pending_clarification():
    """

    בודקת שבקשה חדשה אינה מוחקת שאלה שממתינה לתשובה

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    before = agent.get_state(user_id="u", thread_id="t")
    with pytest.raises(ValueError, match="Resolve the active request first"):
        agent.run_request(user_id="u", thread_id="t", context=make_context([final()]))
    assert agent.get_state(user_id="u", thread_id="t") == before


def test_resume_completed_conversation_and_repeated_resume_are_rejected():
    """

    בודקת שחידוש אינו מופעל שוב אחרי שהשיחה כבר המשיכה והסתיימה

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    completed = agent.resume(user_id="u", thread_id="t", reply="Dashboard", context=context)
    with pytest.raises(ValueError, match="No clarification"):
        agent.resume(user_id="u", thread_id="t", reply="Dashboard", context=context)
    assert agent.get_state(user_id="u", thread_id="t") == completed


def test_write_approval_cannot_be_resumed_as_clarification():
    """

    בודקת שממשק ההבהרה אינו מאפשר לאשר או לבצע פעולת כתיבה ממתינה

    """
    agent = CheckpointedAgent()
    context = make_context([tool("create_github_issue", CREATE)])
    context.client.create_issue = Mock(wraps=context.client.create_issue)
    agent.run_request(user_id="u", thread_id="t", context=context)
    before = agent.get_state(user_id="u", thread_id="t")
    with pytest.raises(ValueError, match="No clarification"):
        agent.resume(user_id="u", thread_id="t", reply="I approve", context=context)
    assert agent.get_state(user_id="u", thread_id="t") == before
    context.client.create_issue.assert_not_called()


def test_clarification_can_continue_to_write_request_but_not_execute_it():
    """

    בודקת שגם אחרי הבהרה כתיבה רק מבקשת אישור ואינה מתבצעת

    """
    agent = CheckpointedAgent()
    context = make_context([clarify(), tool("create_github_issue", CREATE)])
    context.client.create_issue = Mock(wraps=context.client.create_issue)
    agent.run_request(user_id="u", thread_id="t", context=context)
    result = agent.resume(user_id="u", thread_id="t", reply="Create dashboard", context=context)
    assert result["status"] == "awaiting_approval"
    assert result["steps_used"] == 3
    assert result["pending_action"]["inputs"] == CREATE
    context.client.create_issue.assert_not_called()


def test_unknown_thread_cannot_be_resumed():
    """

    בודקת שחידוש אינו יוצר שיחה שלא הייתה קיימת

    """
    agent = CheckpointedAgent()
    context = make_context([final()])
    with pytest.raises(KeyError):
        agent.resume(user_id="u", thread_id="missing", reply="Reply", context=context)
    assert context.model.calls == []


def test_resume_requires_real_interrupt_not_only_waiting_status():
    """

    בודקת שסטטוס המתנה לבדו אינו מאפשר חידוש ללא עצירה אמיתית בצומת

    """
    agent = CheckpointedAgent()
    context = make_context([final()])
    agent.run_request(user_id="u", thread_id="t", context=context)
    snapshot = agent._graph.get_state({"configurable": {"thread_id": "t"}})
    values = deepcopy(snapshot.values)
    values.update(status="needs_clarification", decision=clarify())
    agent._graph = Mock(wraps=agent._graph)
    agent._graph.get_state.return_value = snapshot._replace(values=values, next=("ask_user",))
    with pytest.raises(ValueError, match="No clarification"):
        agent.resume(user_id="u", thread_id="t", reply="Reply", context=context)
    agent._graph.invoke.assert_not_called()
