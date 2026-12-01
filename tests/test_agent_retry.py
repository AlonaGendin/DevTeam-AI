"""

בדיקות אינטגרציה לניסיונות חוזרים ולתיעוד כשלים בכלי הקריאה

"""

from src.demo_retry import run_demo


def test_recovers_after_two_timeouts():
    report = run_demo(failures=2)
    assert report["result"]["status"] == "completed"
    assert report["read_attempt_count"] == 3
    assert report["retry_count"] == 2
    assert [item["status"] for item in report["read_attempts"]] == [
        "error", "error", "response_received"
    ]
    assert report["read_attempts"][-1]["response"][0]["id"] == 1


def test_agent_continues_after_recovery():
    report = run_demo()
    calls = [event["tool_name"] for event in report["trace"]
             if event["event"] == "tool_call"]
    assert calls == ["get_github_issues", "get_team_members"]
    # ניסיונות פנימיים נספרים בנפרד מתקציב צעדי הסוכן.
    assert report["result"]["steps_used"] == 5
    assert report["repository_unchanged"]


def test_persistent_timeout_stops_after_three_attempts():
    report = run_demo(failures=10)
    assert report["result"]["status"] == "tool_error"
    assert report["read_attempt_count"] == 3
    assert report["retry_count"] == 2
    error = report["result"]["last_tool_result"]["error"]
    assert error["type"] == "transient_failure"
    assert error["retryable"] is True
    assert report["result"]["steps_used"] == 2
    assert report["repository_unchanged"]


def test_nonretryable_invalid_output_stops_immediately():
    report = run_demo(failures=0, invalid_output=True)
    assert report["result"]["status"] == "tool_error"
    assert report["read_attempt_count"] == 1
    assert report["retry_count"] == 0
    error = report["result"]["last_tool_result"]["error"]
    assert error["type"] == "invalid_output"
    assert error["retryable"] is False
    assert report["repository_unchanged"]


def test_normal_read_does_not_retry():
    report = run_demo(failures=0)
    assert report["result"]["status"] == "completed"
    assert report["read_attempt_count"] == 1
    assert report["retry_count"] == 0
    assert report["repository_unchanged"]
