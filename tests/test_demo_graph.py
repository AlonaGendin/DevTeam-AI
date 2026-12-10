"""

בדיקות הפקת עקבות מחמש הרצות אמיתיות עם תלויות מדומות בלבד
הקבצים נוצרים בתיקייה זמנית והבדיקות מיועדות לקולאב

"""

import hashlib
import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.demo_graph import SCENARIOS, OUTPUT_DIR, _json_value, run_all_demos, validate_report
from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.redaction import write_trace


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """

    מפיק את חמשת הדוחות מהרצת הגרף ושומר צילום של עקבות אבן הדרך הקודמת

    """
    old_paths = [path for path in OUTPUT_DIR.parent.glob("*.json")]
    old_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in old_paths}
    directory = tmp_path_factory.mktemp("milestone2-traces")
    return directory, run_all_demos(directory), old_hashes


@pytest.mark.parametrize("name", SCENARIOS)
def test_generated_json_matches_observed_report_and_checkpoints(generated, name):
    """

    בודקת קובץ תקין שנוצר מהרצה והתאמה בין המצב הסופי לנקודת השמירה

    """
    directory, reports, _ = generated
    report = reports[name]
    loaded = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    assert loaded == report
    validate_report(loaded)
    assert report["checkpoints"][-1]["values"] == report["final_state"]
    assert len(report["checkpoints"]) > 1
    assert report["versions"]["langgraph"]
    assert report["generated_at"]
    assert all(phase["checkpoint"]["config"]["configurable"]["thread_id"] == report["thread_id"]
               for phase in report["phases"])
    assert all(frame["mode"] in ("updates", "values") for phase in report["phases"]
               for frame in phase["stream"])


def test_success_records_four_tool_calls_and_actual_node_order(generated):
    """

    בודקת סדר צמתים אמיתי וכלים ותוצאות של מסלול ההצלחה

    """
    report = generated[1]["success"]
    expected = ["initialize_request"] + ["check_budget", "call_model", "execute_tool"] * 4
    expected += ["check_budget", "call_model", "finalize"]
    assert [item["node"] for item in report["node_executions"]] == expected
    assert [item["tool_name"] for item in report["tool_calls"]] == [
        "get_github_issues", "get_team_members", "validate_project_inputs", "estimate_workload"]
    assert all(item["result"]["status"] == "ok" for item in report["tool_results"])
    assert len(report["model_decisions"]) == len(report["model_calls"]) == 5
    assert report["budget"]["steps_used"] == 9


def test_missing_information_contains_real_stop_and_same_thread_resume(generated):
    """

    בודקת שאלה עצירה וחידוש באותה שיחה תוך שימור מידע ותקציב

    """
    report = generated[1]["missing_information"]
    first, resumed = report["phases"]
    assert first["operation"] == "run_request"
    assert resumed["operation"] == "resume"
    assert first["checkpoint"]["interrupts"][0]["value"]["question"] == first["after"]["final_message"]
    assert first["after"]["steps_used"] == 3
    assert resumed["before"] == first["after"]
    assert report["budget"]["steps_used"] == 8
    assert first["after"]["notes"]["current_request"]["latest_tool_results"]["get_team_members"] == (
        resumed["after"]["notes"]["current_request"]["latest_tool_results"]["get_team_members"])
    assert sum(event["event"] == "clarification_received" for event in report["trace"]) == 1


def test_transient_failure_has_actual_failed_attempts_before_success(generated):
    """

    בודקת שהכשל נרשם בפועל בלקוח לפני ניסיון חוזר ותשובה מוצלחת

    """
    report = generated[1]["transient_failure"]
    attempts = report["read_attempts"]
    assert [item["attempt"] for item in attempts] == [1, 2, 3]
    assert [item["status"] for item in attempts] == ["error", "error", "response_received"]
    assert [item["error_type"] for item in attempts[:2]] == ["TimeoutError", "TimeoutError"]
    assert all(item["retryable"] is True for item in attempts[:2])
    assert attempts[-1]["response"] == report["tool_results"][-1]["result"]["data"]["issues"]
    assert len(report["tool_calls"]) == 1
    assert report["budget"]["steps_used"] == 3
    assert report["final_status"] == "completed"


def test_step_limit_is_supported_by_state_and_control_node(generated):
    """

    בודקת שמיצוי התקציב מתועד גם במצב וגם בעקבות הבקרה

    """
    report = generated[1]["step_limit"]
    assert report["budget"] == {"max_steps": 4, "steps_used": 4, "remaining_steps": 0}
    assert report["final_status"] == "step_limit"
    assert [item["node"] for item in report["node_executions"]][-2:] == ["check_budget", "finalize"]
    assert any(event["event"] == "budget_exhausted" for event in report["trace"])


def test_human_approval_has_exact_action_and_one_mock_write(generated):
    """

    בודקת שהכתיבה המדומה בוצעה פעם אחת ורק לאחר חידוש אישור מתאים

    """
    report = generated[1]["human_approval"]
    first, resumed = report["phases"]
    payload = first["checkpoint"]["interrupts"][0]["value"]
    assert resumed["operation"] == "resume_approval"
    assert resumed["inputs"] == {**payload, "approved": True}
    assert first["after"]["pending_action"] == payload["action"]
    assert first["after"]["notes"]["current_request"]["completed_writes"] == []
    assert len(report["write_attempts"]) == 1
    assert len(report["final_state"]["notes"]["current_request"]["completed_writes"]) == 1
    nodes = [item["node"] for item in report["node_executions"]]
    assert nodes.index("prepare_write") < nodes.index("execute_write")
    assert report["budget"]["steps_used"] == 4


@pytest.mark.parametrize("name", SCENARIOS)
def test_stream_deltas_are_linked_to_actual_value_frames(generated, name):
    """

    בודקת שכל שינוי מצב מתייחס למסגרת שנצפתה בפועל בזרם הערכים

    """
    report = generated[1][name]
    for phase in report["phases"]:
        for entry in phase["state_changes"]:
            frame = phase["stream"][entry["stream_index"]]
            assert frame["mode"] == "values"
            for key, change in entry["changes"].items():
                assert change["after"] == frame["payload"][key]
        completed = [node for frame in phase["stream"] if frame["mode"] == "updates"
                     for node in frame["payload"] if node != "__interrupt__"]
        assert completed == [item["node"] for item in phase["nodes"] if item["outcome"] == "completed"]


def test_missing_retry_evidence_is_rejected(generated):
    """

    בודקת שהדוח אינו מאושר כאשר חסרות ראיות לכשל לפני ההצלחה

    """
    report = deepcopy(generated[1]["transient_failure"])
    report["read_attempts"] = report["read_attempts"][-1:]
    with pytest.raises(ValueError, match="failure and successful retry"):
        validate_report(report)


def test_resume_with_wrong_thread_evidence_is_rejected(generated):
    """

    בודקת שהדוח אינו מאושר אם החידוש מתועד בשיחה אחרת

    """
    report = deepcopy(generated[1]["missing_information"])
    report["phases"][1]["thread_id"] = "another-thread"
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_report(report)


def test_wrong_final_status_is_rejected(generated):
    """

    בודקת שאין הצגת הצלחה כאשר המצב הסופי מתעד מיצוי תקציב

    """
    report = deepcopy(generated[1]["step_limit"])
    report["final_status"] = "completed"
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_report(report)


def test_existing_secret_filter_is_used_at_file_boundary(generated, tmp_path):
    """

    בודקת הסתרת ערך דמה רגיש בגבול כתיבת הדוח בלי לשנות את תוצאות ההרצה

    """
    report = deepcopy(generated[1]["success"])
    report["extra_demo_data"] = {"api_key": "fake-secret-for-redaction-test"}
    path = tmp_path / "redacted.json"
    write_trace(path, report)
    text = path.read_text(encoding="utf-8")
    assert "fake-secret-for-redaction-test" not in text
    assert "[REDACTED]" in text
    validate_report(json.loads(text))


def test_previous_milestone_files_remain_unchanged(generated):
    """

    בודקת שתיקיית היעד נפרדת ושעקבות אבן הדרך הקודמת לא שונו

    """
    directory, reports, old_hashes = generated
    assert OUTPUT_DIR.parts[-3:] == ("docs", "traces", "milestone2")
    assert {path.name for path in directory.glob("*.json")} == {f"{name}.json" for name in SCENARIOS}
    assert set(reports) == set(SCENARIOS)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in old_hashes.items())


def test_unknown_objects_are_not_silently_converted_to_trace_text():
    """

    בודקת שאובייקט לא מוכר אינו הופך לטקסט שמתחזה לתצפית

    """
    with pytest.raises(TypeError, match="Unsupported"):
        _json_value(object())


def test_observer_receives_detached_frames_without_altering_results():
    """

    בודקת ששינוי עותק אצל המאזין אינו משנה הודעות או מצב שמור

    """
    frames = []

    def observe(frame):
        """

        שומר תצפית ומשנה רק את העותק שנמסר למאזין

        """
        frames.append(deepcopy(frame))
        if frame["mode"] == "values":
            frame["payload"]["messages"].clear()

    def context():
        """

        יוצר תלויות עצמאיות לשתי ההרצות המושוות

        """
        return GraphContext(GraphRequest("Demo request"),
                            MockModel([{"action": "final", "message": "Done"}]),
                            MockGitHubClient(), ("test-owner", "demo"),
                            {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]})

    observed = CheckpointedAgent(observer=observe).run_request(user_id="u", thread_id="t", context=context())
    regular = CheckpointedAgent().run_request(user_id="u", thread_id="t", context=context())
    assert observed == regular
    assert frames


def test_detailed_checkpoints_preserve_ownership_checks():
    """

    בודקת שפרטי שמירה אינם נחשפים למשתמש אחר לפני בדיקת הבעלות

    """
    agent = CheckpointedAgent()
    context = GraphContext(GraphRequest("Demo"), MockModel([{"action": "final", "message": "Done"}]),
                           MockGitHubClient(), ("test-owner", "demo"),
                           {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]})
    agent.run_request(user_id="owner", thread_id="t", context=context)
    agent._graph = Mock(wraps=agent._graph)
    with pytest.raises(PermissionError):
        agent.get_checkpoints(user_id="other", thread_id="t")
    agent._graph.get_state.assert_not_called()
    agent._graph.get_state_history.assert_not_called()
