"""

הדגמת חמישה מסלולים והפקת עקבות מהרצה אמיתית עם תלויות מדומות
הקבצים נוצרים רק בעת הפעלה ואינם כוללים תוצאות שהוכנו מראש
במהלך הפיתוח בוצעו ההרצות בקולאב בעקבות חסימת רכיב בסביבת הפיתוח המקומית באותה עת

"""

import json
import sys
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.demo_retry import TracedReadClient
from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_model import MockModel
from src.redaction import redact_secrets, write_trace


SCENARIOS = ("success", "missing_information", "transient_failure", "step_limit", "human_approval")
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "traces" / "milestone2"
REPO = {"repo_owner": "test-owner", "repo_name": "demo"}
PROJECT = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
PLAN = {"team": [{"github_username": "dev-a", "available_hours": 8}],
        "tasks": [{"task_id": "1", "title": "Build dashboard", "estimated_hours": 4}]}
CREATE = {**REPO, "title": "Add demo tests", "assignee": "dev-a", "idempotency_key": "milestone2-create-001"}


class DemoGraphClient(TracedReadClient):
    """

    משתמש בתיעוד ניסיונות הקריאה הקיים ומוסיף תיעוד לכתיבה המדומה
    הכשלים נוצרים בפועל בלקוח ומנגנון הניסיון החוזר נשאר בכלי הקיים

    """

    def __init__(self, *, failures=0):
        """

        מקצה לקוח ורישום כתיבות חדשים לכל תרחיש

        """
        super().__init__(failures=failures)
        self.write_attempts = []

    def create_issue(self, **inputs):
        """

        מתעד ניסיון יצירה מדומה ואת התשובה שהתקבלה ממנו בפועל

        """
        attempt = {"method": "create_issue", "inputs": deepcopy(inputs)}
        self.write_attempts.append(attempt)
        try:
            result = super().create_issue(**inputs)
        except Exception as error:
            attempt.update(status="error", error_type=type(error).__name__)
            raise
        attempt.update(status="response_received", response=deepcopy(result))
        return result


def _json_value(value):
    """

    ממיר מטעני עצירה ומבנים רגילים למידע שניתן לשמור בלי להמציא ייצוגים
    אובייקט לא מוכר גורם לשגיאה במקום להמירו לטקסט שרירותי

    """
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Trace object keys must be strings.")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError("Unsupported trace value.")


def _tool(name, inputs):
    """

    יוצר החלטה מתוכננת למודל המדומה ואינו מייצר תוצאת הרצה

    """
    return {"action": "tool", "tool_name": name, "inputs": deepcopy(inputs)}


def _scenario(name):
    """

    מגדיר קלט והחלטות מדומות בלבד כאשר התוצאות יגיעו מהגרף

    """
    final = {"action": "final", "message": "Demo request completed"}
    if name == "success":
        decisions = [_tool("get_github_issues", REPO), _tool("get_team_members", {"project_id": "p1"}),
                     _tool("validate_project_inputs", PLAN), _tool("estimate_workload", PLAN), final]
    elif name == "missing_information":
        decisions = [_tool("get_team_members", {"project_id": "p1"}),
                     {"action": "clarify", "message": "כמה שעות דורשת משימת לוח הבקרה"},
                     _tool("validate_project_inputs", PLAN), _tool("estimate_workload", PLAN), final]
    elif name == "transient_failure":
        decisions = [_tool("get_github_issues", REPO), final]
    elif name == "step_limit":
        decisions = [_tool("get_github_issues", REPO) for _ in range(10)]
    elif name == "human_approval":
        decisions = [_tool("create_github_issue", CREATE), final]
    else:
        raise ValueError("Unknown demo scenario.")
    required = tuple(dict.fromkeys(item["tool_name"] for item in decisions if item["action"] == "tool"))
    writes = ({"tool_name": "create_github_issue", "inputs": deepcopy(CREATE)},) if name == "human_approval" else ()
    return decisions, required, writes, 4 if name == "step_limit" else 25


def _repository(client):
    """

    מתעד את נתוני המאגר המדומה בלי מפתחות מילון שאינם מחרוזות

    """
    return [{"repo_owner": owner, "repo_name": repo, "issue_number": number, "data": deepcopy(issue)}
            for (owner, repo, number), issue in sorted(client.issues.items())]


def _phase(agent, context, frames, operation, inputs, thread_id):
    """

    מפעיל בקשה או חידוש דרך המעטפת המוגנת ומתעד רק תצפיות שהתקבלו
    צומת שנעצר מזוהה מתוך עדכון העצירה והצומת הבא בנקודת השמירה

    """
    try:
        before = agent.get_state(user_id="demo-user", thread_id=thread_id)
    except KeyError:
        before = None
    start = len(frames)
    result = getattr(agent, operation)(user_id="demo-user", thread_id=thread_id, context=context, **inputs)
    after = agent.get_state(user_id="demo-user", thread_id=thread_id)
    checkpoint = agent.get_checkpoints(user_id="demo-user", thread_id=thread_id)[0]
    stream = deepcopy(frames[start:])
    nodes, changes = [], []
    previous = before or {}
    for index, frame in enumerate(stream):
        payload = frame["payload"]
        if frame["mode"] == "updates":
            nodes.extend({"node": name, "outcome": "completed"}
                         for name in payload if name != "__interrupt__")
            if "__interrupt__" in payload:
                nodes.extend({"node": name, "outcome": "interrupted"} for name in checkpoint["next"])
        elif frame["mode"] == "values":
            current = {key: value for key, value in payload.items() if key != "__interrupt__"}
            delta = {key: {"present_before": key in previous,
                           "before": deepcopy(previous.get(key)), "after": deepcopy(value)}
                     for key, value in current.items() if key not in previous or previous[key] != value}
            if delta:
                changes.append({"stream_index": index, "changes": delta})
            previous = current
    return result, {
        "operation": operation, "thread_id": thread_id, "inputs": deepcopy(inputs),
        "before": before, "after": after, "stream": stream, "nodes": nodes,
        "state_changes": changes, "checkpoint": checkpoint,
    }


def run_scenario(name):
    """

    מריץ תרחיש אמיתי אחד עם מודל ולקוח מדומים ומחזיר דוח מסונן
    אישור חיובי בהדגמה הוא קלט ממשק מדומה מפורש ואינו החלטת המודל

    """
    decisions, required, writes, budget = _scenario(name)
    client = DemoGraphClient(failures=2 if name == "transient_failure" else 0)
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Build dashboard", "assignee": None}
    client.next_issue_number = 2
    before = _repository(client)
    context = GraphContext(
        request=GraphRequest("הדגמת תכנון פרויקט עם נתוני דמה", required, writes),
        model=MockModel(decisions), client=client,
        allowed_repo=("test-owner", "demo"), project=deepcopy(PROJECT),
    )
    frames = []
    agent = CheckpointedAgent(observer=frames.append)
    thread_id = f"milestone2-{name}"
    result, first = _phase(agent, context, frames, "run_request", {"max_steps": budget}, thread_id)
    phases = [first]
    if name == "missing_information":
        result, resumed = _phase(agent, context, frames, "resume",
                                 {"reply": "משימת לוח הבקרה דורשת ארבע שעות"}, thread_id)
        phases.append(resumed)
    elif name == "human_approval":
        payload = result["__interrupt__"][0].value
        result, resumed = _phase(agent, context, frames, "resume_approval",
                                 {**deepcopy(payload), "approved": True}, thread_id)
        phases.append(resumed)
    final_state = agent.get_state(user_id="demo-user", thread_id=thread_id)
    trace = final_state["trace"]
    report = {
        "schema_version": 1, "scenario": name, "mock_dependencies": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": sys.version.split()[0], "langgraph": version("langgraph"),
                     "langchain-core": version("langchain-core"), "pydantic": version("pydantic")},
        "thread_id": thread_id, "request": context.request.user_message,
        "phases": phases,
        "node_executions": [{"phase": index, **node} for index, phase in enumerate(phases)
                            for node in phase["nodes"]],
        "checkpoints": list(reversed(agent.get_checkpoints(user_id="demo-user", thread_id=thread_id))),
        "model_calls": [{"context": call["context"], "tool_names": [tool["name"] for tool in call["tools"]]}
                        for call in context.model.calls],
        "model_decisions": [event for event in trace if event["event"] == "model_decision"],
        "tool_calls": [event for event in trace if event["event"] == "tool_call"],
        "tool_results": [event for event in trace if event["event"] == "tool_result"],
        "read_attempts": deepcopy(client.read_attempts), "write_attempts": deepcopy(client.write_attempts),
        "repository_before": before, "repository_after": _repository(client),
        "budget": {"max_steps": budget, "steps_used": final_state["steps_used"],
                   "remaining_steps": budget - final_state["steps_used"]},
        "trace": trace, "final_state": final_state, "final_status": final_state["status"],
    }
    report = redact_secrets(_json_value(report))
    validate_report(report)
    return report


def validate_report(report):
    """

    בודק עקביות תיעוד וראיות למסלול לפני שמירת הקובץ
    הצלחת הבדיקה אינה מחליפה את הרצת הגרף שממנה הגיע הדוח

    """
    if not isinstance(report, dict) or not report.get("checkpoints") or not report.get("phases"):
        raise ValueError("Missing graph execution evidence.")
    name = report["scenario"]
    if name not in SCENARIOS:
        raise ValueError("Unknown report scenario.")
    state = report["final_state"]
    expected_steps = {"success": 9, "missing_information": 8, "transient_failure": 3,
                      "step_limit": 4, "human_approval": 4}
    expected_status = "step_limit" if name == "step_limit" else "completed"
    valid = (
        report["schema_version"] == 1 and report["mock_dependencies"] is True
        and report["final_status"] == state["status"] == expected_status
        and report["budget"]["steps_used"] == state["steps_used"] == expected_steps[name]
        and report["budget"]["max_steps"] == state["run_policy"]["max_steps"]
        and 0 <= state["steps_used"] <= report["budget"]["max_steps"]
        and report["budget"]["remaining_steps"] == report["budget"]["max_steps"] - state["steps_used"]
        and report["checkpoints"][-1]["values"] == state
        and report["phases"][-1]["after"] == state and report["trace"] == state["trace"]
        and all(phase["thread_id"] == report["thread_id"] for phase in report["phases"])
        and all(phase["checkpoint"]["values"] == phase["after"] for phase in report["phases"])
        and all(phase["state_changes"] for phase in report["phases"])
        and report["node_executions"] == [{"phase": index, **node}
             for index, phase in enumerate(report["phases"]) for node in phase["nodes"]]
        and report["model_decisions"] == [event for event in report["trace"] if event["event"] == "model_decision"]
        and report["tool_calls"] == [event for event in report["trace"] if event["event"] == "tool_call"]
        and report["tool_results"] == [event for event in report["trace"] if event["event"] == "tool_result"]
        and len(report["model_calls"]) == len(report["model_decisions"])
        and len({event["event_id"] for event in report["trace"]}) == len(report["trace"])
    )
    if not valid:
        raise ValueError("Inconsistent graph trace.")
    if name in ("missing_information", "human_approval"):
        phases = report["phases"]
        node = "ask_user" if name == "missing_information" else "await_approval"
        if not (len(phases) == 2 and phases[0]["checkpoint"]["interrupts"]
                and phases[0]["checkpoint"]["next"] == [node]
                and phases[1]["before"] == phases[0]["after"]
                and any(item == {"node": node, "outcome": "interrupted"} for item in phases[0]["nodes"])
                and any(item == {"node": node, "outcome": "completed"} for item in phases[1]["nodes"])):
            raise ValueError("Missing interruption or same-thread resume evidence.")
    if name == "transient_failure":
        attempts = report["read_attempts"]
        if not (len(attempts) == 3 and [item["status"] for item in attempts] == [
                "error", "error", "response_received"]
                and all(item["retryable"] is True for item in attempts[:2])
                and len(report["tool_calls"]) == 1 and report["tool_results"][-1]["result"]["status"] == "ok"):
            raise ValueError("Missing actual failure and successful retry evidence.")
    if name == "human_approval":
        if not (len(report["write_attempts"]) == 1
                and report["write_attempts"][0]["status"] == "response_received"
                and report["repository_before"] != report["repository_after"]
                and len(state["notes"]["current_request"]["completed_writes"]) == 1):
            raise ValueError("Missing approved mock write evidence.")
    elif report["write_attempts"] or report["repository_before"] != report["repository_after"]:
        raise ValueError("Unexpected repository write.")
    json.dumps(report, ensure_ascii=False, allow_nan=False)


def run_all_demos(output_dir=None):
    """

    מריץ את חמשת המסלולים ובודק את כולם לפני שמירת עקבות חדשות
    קובצי אבן הדרך הקודמת אינם נפתחים או משתנים

    """
    reports = {name: run_scenario(name) for name in SCENARIOS}
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    for name, report in reports.items():
        write_trace(directory / f"{name}.json", report)
    return reports


def main():
    """

    מפעיל את ההדגמות ומציג רק תוצאות שהתקבלו בפועל ואת יעד השמירה

    """
    reports = run_all_demos()
    for name, report in reports.items():
        print(name, report["final_status"], report["budget"])
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
