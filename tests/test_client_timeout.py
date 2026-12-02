"""

אכיפת ההמתנה נבדקת בצד הלקוח המדומה בלבד, ללא תקשורת חיצונית

"""

import threading
import time
from unittest.mock import Mock

import pytest

from src import read_tools, write_tools
from src.mock_github import MockGitHubClient
from src.mock_write import MockGitHubError
from src.state import AgentState
from src.tools import ToolDispatcher


TIMEOUT = 0.1
REPO = {"repo_owner": "test-owner", "repo_name": "demo"}


class DelayedMockClient(MockGitHubClient):
    def __init__(self, delay):
        super().__init__()
        self.delay = delay
        self.waits = []

    def wait_for_response(self, timeout, write=False):
        ready = threading.Event()
        timer = threading.Timer(self.delay, ready.set)
        timer.daemon = True
        timer.start()
        try:
            started = time.monotonic()
            received = ready.wait(timeout)
            self.waits.append((timeout, time.monotonic() - started, received))
            if not received:
                if write:
                    raise MockGitHubError("timeout", "Simulated response exceeded deadline")
                raise TimeoutError("Simulated response exceeded deadline")
        finally:
            timer.cancel()
            timer.join()

    def list_issues(self, **inputs):
        self.wait_for_response(inputs["timeout"])
        return super().list_issues(**inputs)

    def create_issue(self, **inputs):
        self.wait_for_response(inputs["timeout"], write=True)
        return super().create_issue(**inputs)

    def update_issue(self, **inputs):
        self.wait_for_response(inputs["timeout"], write=True)
        return super().update_issue(**inputs)


@pytest.mark.parametrize("slow", [False, True], ids=["fast-response", "deadline-exceeded"])
@pytest.mark.parametrize("name", ["get_github_issues", "create_github_issue", "update_github_issue"])
def test_mock_client_stops_waiting_at_deadline_and_obeys_attempt_policy(name, slow, monkeypatch):
    monkeypatch.setattr(read_tools, "READ_TIMEOUT_SECONDS", TIMEOUT)
    monkeypatch.setattr(write_tools, "WRITE_TIMEOUT_SECONDS", TIMEOUT)
    client = DelayedMockClient(delay=2 if slow else 0.01)
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Existing", "assignee": None,
    }
    client.next_issue_number = 2
    method = {"get_github_issues": "list_issues", "create_github_issue": "create_issue",
              "update_github_issue": "update_issue"}[name]
    stub = Mock(wraps=getattr(client, method))
    setattr(client, method, stub)
    target = ToolDispatcher(AgentState("user-1", "session-1"), client,
                            ("test-owner", "demo"),
                            {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]})
    inputs = dict(REPO)
    if name == "create_github_issue":
        inputs.update(title="New task", idempotency_key="timeout-test")
    elif name == "update_github_issue":
        inputs.update(issue_number=1, assignee="dev-a")
    result = target.execute(name, inputs)
    if name != "get_github_issues":
        stub.assert_not_called()
        assert result["error"]["type"] == "approval_required"
        result = target.resolve_approval(True)
    expected_attempts = 3 if slow and name == "get_github_issues" else 1
    assert stub.call_count == expected_attempts
    assert len(client.waits) == expected_attempts
    for timeout, elapsed, received in client.waits:
        assert timeout == TIMEOUT
        assert received is not slow
        if slow:
            assert TIMEOUT * 0.7 <= elapsed <= TIMEOUT + 0.6
            assert elapsed < client.delay
    if slow:
        assert result["error"]["type"] == ("transient_failure" if name == "get_github_issues" else "timeout")
        assert len(client.issues) == 1
        assert client.issues[("test-owner", "demo", 1)]["assignee"] is None
        if name != "get_github_issues":
            assert result["error"]["retryable"] is False
            assert target.resolve_approval(True)["error"]["type"] == "no_pending_action"
            assert target.execute(name, inputs)["error"]["type"] == "approval_required"
            assert stub.call_count == 1
    else:
        assert result["status"] == "ok"
