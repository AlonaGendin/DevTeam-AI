"""

הדגמת התאוששות מכשל זמני ותיעוד ניסיונות קריאה ללא מפתח 
API

"""

import json
from pathlib import Path
from copy import deepcopy

from src.agent import ProjectManagerAgent
from src.mock_github import MockGitHubClient
from src.mock_model import MockModel
from src.state import AgentState
from src.tools import ToolDispatcher


class TracedReadClient(MockGitHubClient):
    """לקוח מדומה עם תיעוד ניסיונות קריאה והזרקת כשלים לצורך בדיקות."""

    def __init__(self, failures=2, invalid_output=False):
        super().__init__()
        self.failures = failures
        self.invalid_output = invalid_output
        self.read_attempts = []

    def list_issues(self, *, repo_owner, repo_name, state, timeout):
        attempt = {"attempt": self.calls + 1, "timeout_seconds": timeout}
        # הכשל נוצר ברמת הלקוח; מנגנון הניסיון החוזר נשאר בכלי הקריאה.
        if self.calls < self.failures:
            self.calls += 1
            attempt.update(status="error", error_type="TimeoutError",
                           message="Simulated timeout", retryable=True)
            self.read_attempts.append(attempt)
            raise TimeoutError("Simulated timeout")

        result = super().list_issues(repo_owner=repo_owner, repo_name=repo_name,
                                     state=state, timeout=timeout)
        if self.invalid_output:
            # תשובה פגומה מדמה כשל אימות שאינו מצדיק ניסיון חוזר.
            result = [{"id": 0}]
        attempt.update(status="response_received", response=deepcopy(result))
        self.read_attempts.append(attempt)
        return result


def run_demo(failures=2, invalid_output=False):
    """הרצה מבוקרת של הסוכן עם שתי החלטות מדומות לאחר הקריאה."""
    state = AgentState(user_id="demo-user", session_id="retry-session")
    client = TracedReadClient(failures=failures, invalid_output=invalid_output)
    repo = {"repo_owner": "test-owner", "repo_name": "demo"}
    project = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 5}]}
    # טעינת נתון דמה ישירות למאגר, לפני תחילת ההרצה.
    client.issues[("test-owner", "demo", 1)] = {
        "issue_id": 1, "title": "Build dashboard", "assignee": None,
    }
    client.next_issue_number = 2
    before = deepcopy(client.issues)
    dispatcher = ToolDispatcher(state, client, ("test-owner", "demo"), project)
    model = MockModel([
        {"action": "tool", "tool_name": "get_github_issues", "inputs": repo},
        {"action": "tool", "tool_name": "get_team_members", "inputs": {"project_id": "p1"}},
        {"action": "final", "message": "קריאת המשימות וזמינות הצוות הושלמה."},
    ])
    agent = ProjectManagerAgent(dispatcher, model)
    request = "קרא את המשימות הקיימות ואת זמינות הצוות בפרויקט."
    result = agent.run(request, required_tools=["get_github_issues", "get_team_members"])
    return {
        "model": "MockModel",
        "request": request,
        "result": result,
        "read_attempt_count": client.calls,
        "retry_count": max(0, client.calls - 1),
        "read_attempts": client.read_attempts,
        "repository_unchanged": client.issues == before,
        "trace": agent.trace,
    }


def main():
    report = run_demo()
    path = Path("docs") / "traces" / "retry_demo.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nTrace saved:", path)


if __name__ == "__main__":
    main()
