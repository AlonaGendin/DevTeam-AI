"""

בדיקות סכמת המצב באמצעות 
StateGraph 
אמיתי ונתוני דמה בלבד

הצמתים מחזירים עדכונים קבועים ללא מודל חיצוני, מפתח 
API                                     
 או גישה לרשת
כל בדיקה בונה גרף עצמאי, ללא גרף הסוכן המלא וללא 
Checkpointer
יש להריץ בקולאב: בסביבת 
Windows
המקומית קיימת חסימת אבטחה לתלות
ormsgpack
אין לדלג על כשל ייבוא או להציג אותו כהצלחת בדיקה

"""

from langgraph.graph import END, START, StateGraph

from src.graph_state import DevTeamGraphState, create_graph_state, reset_trace


def compile_sequence(*nodes):
    """בונה ומהדר גרף סדרתי קטן כדי לבדוק את עדכוני המצב של המסגרת."""
    builder = StateGraph(DevTeamGraphState)
    previous = START
    for index, node in enumerate(nodes):
        name = f"node_{index}"
        builder.add_node(name, node)
        builder.add_edge(previous, name)
        previous = name
    builder.add_edge(previous, END)
    return builder.compile()


def make_event(event_id, step):
    """יוצר אירוע דמה עם מזהה יציב; המזהה אינו נוצר בתוך ה־Reducer."""
    return {"event_id": event_id, "step": step, "event": "mock_node_finished"}


def test_minimal_graph_compiles_and_preserves_initial_state():
    """בודקת בנייה, קומפילציה והרצה של צומת שאינו משנה את המצב."""
    def no_change(state):
        return {}

    graph = compile_sequence(no_change)
    initial = create_graph_state("demo-user", "compile-session")

    assert graph.invoke(initial) == initial


def test_messages_accumulate_from_two_nodes():
    """בודקת שה־Reducer מצרף הודעות משני צמתים בפורמט role/content הקיים."""
    user_message = {"role": "user", "content": "Plan a demo task"}
    assistant_message = {"role": "assistant", "content": "Reading demo data"}
    tool_message = {"role": "tool", "content": '{"status": "ok"}'}

    def first(state):
        # מחזירים רק את התוספת; המסגרת מצרפת אותה להיסטוריה הקיימת.
        return {"messages": [assistant_message]}

    def second(state):
        assert state["messages"] == [user_message, assistant_message]
        return {"messages": [tool_message]}

    initial = create_graph_state("demo-user", "messages-session")
    initial["messages"] = [user_message]
    result = compile_sequence(first, second).invoke(initial)

    assert result["messages"] == [user_message, assistant_message, tool_message]
    assert all(set(message) == {"role", "content"} for message in result["messages"])
    assert initial["messages"] == [user_message]


def test_trace_accumulates_through_registered_reducer():
    """בודקת ש־StateGraph מפעיל את reduce_trace ושומר אירועים משני צמתים."""
    first_event = make_event("trace:1", 1)
    second_event = make_event("trace:2", 2)

    def first(state):
        return {"trace": [first_event]}

    def second(state):
        assert state["trace"] == [first_event]
        return {"trace": [second_event]}

    result = compile_sequence(first, second).invoke(
        create_graph_state("demo-user", "trace-session"))

    assert result["trace"] == [first_event, second_event]


def test_replayed_event_id_is_not_duplicated():
    """בודקת ששידור חוזר של אותו מזהה ואותו תוכן אינו מוסיף אירוע נוסף."""
    repeated = make_event("replay:1", 1)
    distinct = make_event("replay:2", 1)

    def first(state):
        return {"trace": [repeated]}

    def replay(state):
        # אירוע דומה עם מזהה שונה הוא אירוע אמיתי נוסף ויש לשמור אותו.
        return {"trace": [dict(repeated), distinct, dict(repeated)]}

    result = compile_sequence(first, replay).invoke(
        create_graph_state("demo-user", "replay-session"))

    assert result["trace"] == [repeated, distinct]


def test_reset_trace_clears_old_events_and_allows_accumulation():
    """בודקת שאיפוס מצומת מוחק עקבות קודמות, ואחריו ניתן לצבור עקבות חדשות."""
    old_event = make_event("old-request:1", 1)
    new_event = make_event("new-request:1", 1)
    message = {"role": "user", "content": "Keep this history"}

    def reset(state):
        assert state["trace"] == [old_event]
        # האיפוס מפורש; החזרת [] רגילה אינה פקודת איפוס.
        return {"trace": reset_trace()}

    def append_after_reset(state):
        assert state["trace"] == []
        return {"trace": [new_event]}

    initial = create_graph_state("demo-user", "reset-session")
    initial["trace"] = [old_event]
    initial["messages"] = [message]
    result = compile_sequence(reset, append_after_reset).invoke(initial)

    assert result["trace"] == [new_event]
    assert result["messages"] == [message]
    assert initial["trace"] == [old_event]


def test_regular_fields_replace_previous_values():
    """בודקת שמונה, סטטוס ופעולה ממתינה מוחלפים במקום להצטבר או להתמזג."""
    action = {"tool_name": "update_github_issue", "inputs": {
        "repo_owner": "demo-owner", "repo_name": "demo-repo",
        "issue_number": 1, "assignee": "demo-dev"}}

    def waiting(state):
        return {"steps_used": 3, "status": "awaiting_approval",
                "pending_action": action}

    def finished(state):
        assert state["steps_used"] == 3
        assert state["status"] == "awaiting_approval"
        assert state["pending_action"] == action
        return {"steps_used": 4, "status": "completed", "pending_action": None}

    result = compile_sequence(waiting, finished).invoke(
        create_graph_state("demo-user", "replacement-session", max_steps=8))

    # המונה הוא ערך מוחלט: 4, ולא סכום העדכונים 3 + 4.
    assert result["steps_used"] == 4
    assert result["status"] == "completed"
    assert result["pending_action"] is None
    assert result["run_policy"]["max_steps"] == 8


def test_message_and_event_order_matches_node_execution():
    """בודקת סדר בין צמתים וגם בתוך עדכון המכיל כמה הודעות ואירועים."""
    messages = [{"role": "assistant", "content": f"Demo message {index}"}
                for index in range(4)]
    events = [make_event(f"ordered:{index}", index) for index in range(4)]

    def first(state):
        return {"messages": messages[:2], "trace": events[:2]}

    def second(state):
        assert state["messages"] == messages[:2]
        assert state["trace"] == events[:2]
        return {"messages": messages[2:3], "trace": events[2:3]}

    def third(state):
        assert state["messages"] == messages[:3]
        assert state["trace"] == events[:3]
        return {"messages": messages[3:], "trace": events[3:]}

    result = compile_sequence(first, second, third).invoke(
        create_graph_state("demo-user", "order-session"))

    assert result["messages"] == messages
    assert result["trace"] == events
