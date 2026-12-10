"""

בדיקות 
Checkpointer
 אמיתי, עם מודל ונתונים מדומים, להרצה בקולאב

הבדיקות אינן משתמשות ברשת, במפתחות, ב
interrupt
 או בחידוש הרצה
כשל ייבוא בסביבת 
Windows
 החסומה אינו מדולג ואינו נחשב הצלחה

"""

from copy import deepcopy
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import build_graph
from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.graph_state import create_graph_state
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel


REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
CREATE = {**REPO, "title": "Build dashboard", "idempotency_key": "task-001"}


def tool(name, inputs):
    """יוצר החלטת כלי מדומה לפי הסכמה הקיימת."""
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def make_context(message, decisions=None, *, required_tools=(), required_writes=()):
    """יוצר בקשה, מודל ולקוח נפרדים ללא שירותים חיצוניים."""
    if decisions is None:
        decisions = [{"action": "final", "message": "Done"}]
    return GraphContext(
        request=GraphRequest(message, required_tools, required_writes),
        model=MockModel(decisions), client=MockGitHubClient(),
        allowed_repo=("test-owner", "demo"), project=deepcopy(PROJECT),
    )


def test_builder_accepts_real_in_memory_saver():
    """בודקת חיבור Saver לגרף הקיים ושמירת מצב לפי thread_id."""
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "thread-1"}}
    result = graph.invoke(create_graph_state("user-1", "thread-1"), config,
                          context=make_context("First request"))
    assert graph.get_state(config).values == result
    assert graph.get_state(config).next == ()
    assert result["status"] == "completed"


def test_first_request_saves_state_and_intermediate_checkpoints():
    """בודקת שקיימות תמונות ביניים וששליפת המצב אינה מפעילה שוב את המודל."""
    agent = CheckpointedAgent()
    context = make_context("First request")
    result = agent.run_request(user_id="u", thread_id="t", context=context)
    assert agent.get_state(user_id="u", thread_id="t") == result
    history = agent.get_state_history(user_id="u", thread_id="t")
    assert len(history) > 1
    assert any(state.get("status") == "running" for state in history)
    assert any(state.get("steps_used") == 0 for state in history)
    assert history[0] == result
    assert len(context.model.calls) == 1


def test_second_request_loads_history_without_duplicate_messages():
    """בודקת שהבקשה השנייה מוסיפה זוג הודעות בלבד ואינה שולחת מחדש היסטוריה."""
    agent = CheckpointedAgent()
    agent.run_request(user_id="u", thread_id="t", context=make_context("First"), context_mode="full")
    second = make_context("Second")
    result = agent.run_request(user_id="u", thread_id="t", context=second)
    assert result["messages"] == [
        {"role": "user", "content": "First"}, {"role": "assistant", "content": "Done"},
        {"role": "user", "content": "Second"}, {"role": "assistant", "content": "Done"},
    ]
    assert second.model.calls[0]["context"]["messages"] == result["messages"][:-1]


def test_existing_thread_receives_empty_input_instead_of_snapshot():
    """בודקת שהממשק מוסר {} בהפעלה נוספת כדי למנוע צבירה כפולה ב־Reducers."""
    agent = CheckpointedAgent()
    agent.run_request(user_id="u", thread_id="t", context=make_context("First"))
    agent._graph = Mock(wraps=agent._graph)
    agent.run_request(user_id="u", thread_id="t", context=make_context("Second"))
    assert agent._graph.invoke.call_args.args[0] == {}
    assert agent._graph.invoke.call_args.args[1] == {"configurable": {"thread_id": "t"}}


def test_general_notes_and_policy_survive_multiple_requests():
    """בודקת שפתקים כלליים ומדיניות נשמרים, ועותקים חיצוניים אינם משנים אותם."""
    agent = CheckpointedAgent()
    notes = {"team_preferences": {"priority": ["dashboard"]}}
    first = agent.run_request(user_id="u", thread_id="t", context=make_context("First"),
                              initial_notes=notes, max_steps=8, context_mode="full")
    notes["team_preferences"]["priority"].append("external mutation")
    first["notes"]["team_preferences"]["priority"].append("result mutation")
    second_context = make_context("Second")
    second = agent.run_request(user_id="u", thread_id="t", context=second_context)
    assert second["notes"]["team_preferences"] == {"priority": ["dashboard"]}
    assert second["run_policy"] == {"max_steps": 8, "context_mode": "full"}
    assert second_context.model.calls[0]["context"]["notes"]["team_preferences"] == {
        "priority": ["dashboard"]}


def test_request_data_trace_and_budget_reset_only_for_new_request():
    """בודקת שקריאה אינה מאפסת מצב, ובקשה חדשה מאפסת רק את הנתונים המתאימים."""
    agent = CheckpointedAgent()
    first_context = make_context("Read issues", [tool("get_github_issues", REPO),
                                               {"action": "final", "message": "Read done"}],
                                 required_tools=("get_github_issues",))
    first_context.client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Demo task", "assignee": None}
    first = agent.run_request(user_id="u", thread_id="t", context=first_context,
                              initial_notes={"keep": {"value": 1}})
    assert first["steps_used"] == 3
    assert first["source_issues"] == {"1": "Demo task"}
    assert agent.get_state(user_id="u", thread_id="t") == first
    agent.get_state_history(user_id="u", thread_id="t")
    assert agent.get_state(user_id="u", thread_id="t") == first

    second_context = make_context("Read again", required_tools=("get_github_issues",))
    second = agent.run_request(user_id="u", thread_id="t", context=second_context)
    assert second["status"] == "incomplete"
    assert second["steps_used"] == 1
    assert second["last_tool_result"] is None
    assert second["source_issues"] is None
    assert second["notes"]["keep"] == {"value": 1}
    assert second["notes"]["current_request"] == {
        "user_message": "Read again", "latest_tool_results": {}, "completed_writes": []}
    assert {e["event_id"] for e in first["trace"]}.isdisjoint(
        e["event_id"] for e in second["trace"])
    # הקשר המודל נבנה לאחר צריכת הצעד הראשון מהתקציב החדש.
    assert second_context.model.calls[0]["context"]["remaining_steps"] == 24


def test_required_writes_do_not_leak_into_next_request():
    """בודקת שדרישת כתיבה שלא הושלמה אינה עוברת אוטומטית לבקשה חדשה."""
    agent = CheckpointedAgent()
    context = make_context("First", required_writes=({"tool_name": "create_github_issue", "inputs": CREATE},))
    assert agent.run_request(user_id="u", thread_id="t", context=context)["status"] == "incomplete"
    result = agent.run_request(user_id="u", thread_id="t", context=make_context("Second"))
    assert result["required_writes"] == result["required_tools"] == []
    assert result["status"] == "completed"


def test_explicit_policy_change_updates_only_policy_input():
    """בודקת שינוי תצורה בתחילת בקשה חדשה בלי לשלוח מחדש הודעות או פתקים."""
    agent = CheckpointedAgent()
    agent.run_request(user_id="u", thread_id="t", context=make_context("First"))
    agent._graph = Mock(wraps=agent._graph)
    result = agent.run_request(user_id="u", thread_id="t", context=make_context("Second"),
                               max_steps=8, context_mode="full")
    assert agent._graph.invoke.call_args.args[0] == {
        "run_policy": {"max_steps": 8, "context_mode": "full"}}
    assert result["steps_used"] == 1
    assert len(result["messages"]) == 4


def test_same_user_has_separate_threads():
    """בודקת שהיסטוריה ופתקים אינם מתערבבים בין שתי שיחות של אותו משתמש."""
    agent = CheckpointedAgent()
    first = agent.run_request(user_id="u", thread_id="a", context=make_context("Private A"),
                              initial_notes={"private": "A"})
    second = agent.run_request(user_id="u", thread_id="b", context=make_context("Private B"),
                               initial_notes={"private": "B"})
    assert "Private A" not in str(second)
    assert "Private B" not in str(first)
    assert agent.get_state(user_id="u", thread_id="a") == first
    assert agent.get_state(user_id="u", thread_id="b") == second


def test_different_users_have_separate_threads():
    """בודקת הפרדה בין משתמשים כאשר כל אחד פועל בשיחה שבבעלותו."""
    agent = CheckpointedAgent()
    first = agent.run_request(user_id="alice", thread_id="a", context=make_context("Alice private"))
    second = agent.run_request(user_id="bob", thread_id="b", context=make_context("Bob private"))
    assert first["user_id"] == "alice"
    assert second["user_id"] == "bob"
    assert "Alice private" not in str(second)


@pytest.mark.parametrize("operation", ["read", "history", "run"])
def test_other_user_is_rejected_before_checkpoint_access(operation):
    """בודקת דחיית משתמש אחר לפני קריאת ה־Saver או הפעלת המודל והכלים."""
    agent = CheckpointedAgent()
    original = agent.run_request(user_id="owner", thread_id="private-thread",
                                 context=make_context("Owner private message"))
    agent._graph = Mock(wraps=agent._graph)
    outsider = make_context("Take over conversation")
    with pytest.raises(PermissionError, match="access denied"):
        if operation == "read":
            agent.get_state(user_id="other", thread_id="private-thread")
        elif operation == "history":
            agent.get_state_history(user_id="other", thread_id="private-thread")
        else:
            agent.run_request(user_id="other", thread_id="private-thread", context=outsider)
    agent._graph.get_state.assert_not_called()
    agent._graph.get_state_history.assert_not_called()
    agent._graph.invoke.assert_not_called()
    assert outsider.model.calls == []
    assert outsider.client.calls == 0
    assert agent.get_state(user_id="owner", thread_id="private-thread") == original


def test_loaded_state_identity_is_checked_again():
    """בודקת הגנת עומק מול אי־התאמה בין רישום הבעלות לבין המצב שנשלף."""
    agent = CheckpointedAgent()
    agent.run_request(user_id="owner", thread_id="t", context=make_context("First"))
    snapshot = agent._graph.get_state({"configurable": {"thread_id": "t"}})
    corrupted = deepcopy(snapshot.values)
    corrupted["user_id"] = "another-user"
    agent._graph = Mock(wraps=agent._graph)
    agent._graph.get_state.return_value = snapshot._replace(values=corrupted)
    with pytest.raises(PermissionError, match="ownership mismatch"):
        agent.get_state(user_id="owner", thread_id="t")


def test_read_results_and_history_are_detached_copies():
    """בודקת ששינוי מילון שהוחזר לממשק אינו משנה את המצב השמור."""
    agent = CheckpointedAgent()
    original = agent.run_request(user_id="u", thread_id="t", context=make_context("Private"),
                                 initial_notes={"nested": {"values": [1]}})
    state = agent.get_state(user_id="u", thread_id="t")
    state["notes"]["nested"]["values"].append(2)
    state["messages"].clear()
    history = agent.get_state_history(user_id="u", thread_id="t")
    history[0]["notes"]["nested"]["values"].append(3)
    assert agent.get_state(user_id="u", thread_id="t") == original


def test_pending_write_is_preserved_without_new_request_or_approval():
    """בודקת ששמירה וטעינה אינן מאשרות כתיבה ושבקשה נוספת אינה מאפסת המתנה."""
    agent = CheckpointedAgent()
    context = make_context("Create task", [tool("create_github_issue", CREATE)])
    context.client.create_issue = Mock(wraps=context.client.create_issue)
    agent.run_request(user_id="u", thread_id="t", context=context)
    original = agent.get_state(user_id="u", thread_id="t")
    assert original["status"] == "awaiting_approval"
    assert original["steps_used"] == 2
    assert original["pending_action"]["inputs"] == CREATE
    next_context = make_context("Approve automatically")
    with pytest.raises(ValueError, match="Resolve the active request first"):
        agent.run_request(user_id="u", thread_id="t", context=next_context)
    assert agent.get_state(user_id="u", thread_id="t") == original
    assert next_context.model.calls == []
    context.client.create_issue.assert_not_called()


def test_failed_unfinished_execution_is_not_resumed(monkeypatch):
    """מדמה נפילת צומת ומוודאת שבקשה חדשה אינה מחדשת בשקט הרצה לא גמורה."""
    def crash(state, context):
        """מדמה כשל תשתית אחרי שמירת אתחול הבקשה."""
        raise RuntimeError("Simulated node crash")

    # בונה הגרף משתמש בשם הפונקציה כשם הצומת; שומרים על שם הצומת המקורי.
    crash.__name__ = "call_model"
    monkeypatch.setattr("src.graph.call_model", crash)
    agent = CheckpointedAgent()
    with pytest.raises(RuntimeError, match="Simulated node crash"):
        agent.run_request(user_id="u", thread_id="t", context=make_context("First"))
    saved = agent.get_state(user_id="u", thread_id="t")
    with pytest.raises(ValueError, match="Resolve the active request first"):
        agent.run_request(user_id="u", thread_id="t", context=make_context("Second"))
    assert agent.get_state(user_id="u", thread_id="t") == saved


def test_bad_new_request_does_not_change_existing_checkpoint():
    """בודקת שאימות בקשה נכשל לפני כתיבת קלט חדש לשיחה קיימת."""
    agent = CheckpointedAgent()
    original = agent.run_request(user_id="u", thread_id="t", context=make_context("First"))
    bad = make_context("Second", required_tools=("unknown-tool",))
    with pytest.raises(ValueError, match="Invalid required tools"):
        agent.run_request(user_id="u", thread_id="t", context=bad)
    assert agent.get_state(user_id="u", thread_id="t") == original


def test_initial_notes_cannot_overwrite_existing_conversation():
    """בודקת שפתקי אתחול אינם נתיב להחלפת זיכרון שכבר נשמר."""
    agent = CheckpointedAgent()
    original = agent.run_request(user_id="u", thread_id="t", context=make_context("First"))
    with pytest.raises(ValueError, match="only for a new conversation"):
        agent.run_request(user_id="u", thread_id="t", context=make_context("Second"), initial_notes={})
    assert agent.get_state(user_id="u", thread_id="t") == original


@pytest.mark.parametrize("notes", [{"current_request": {}}, {"value": object()}, []])
def test_initial_notes_must_be_general_json_data(notes):
    """בודקת שפתקי אתחול אינם מזריקים מצב בקשה ואינם מכילים אובייקטים חיצוניים."""
    agent = CheckpointedAgent()
    with pytest.raises(ValueError, match="general JSON notes"):
        agent.run_request(user_id="u", thread_id="t", context=make_context("First"), initial_notes=notes)


@pytest.mark.parametrize("user_id,thread_id", [("", "t"), (None, "t"), ("u", ""), ("u", None)])
def test_empty_or_missing_identity_is_rejected(user_id, thread_id):
    """בודקת שאין יצירה או גישה לשיחה ללא מזהי משתמש ושיחה תקינים."""
    agent = CheckpointedAgent()
    context = make_context("First")
    with pytest.raises(ValueError):
        agent.run_request(user_id=user_id, thread_id=thread_id, context=context)
    assert context.model.calls == []


def test_unknown_thread_cannot_be_read_or_silently_created_by_read():
    """בודקת שקריאה בלבד אינה יוצרת שיחה ואינה מצביעה על שיחה אחרת."""
    agent = CheckpointedAgent()
    with pytest.raises(KeyError, match="Unknown conversation"):
        agent.get_state(user_id="u", thread_id="missing")
    with pytest.raises(KeyError, match="Unknown conversation"):
        agent.get_state_history(user_id="u", thread_id="missing")
