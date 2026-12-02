"""

בדיקות סינון עם ערכים סינתטיים בלבד וללא שירות חיצוני

"""

import json
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import pytest

from src.agent import ProjectManagerAgent
from src.gemini_model import GeminiModel
from src.memory import build_full_context, build_reduced_context, save_note
from src.mock_github import MockGitHubClient
from src.redaction import REDACTED, redact_secrets, write_trace
from src.state import AgentState
from src.tools import ToolDispatcher


GOOGLE_KEY = "AIza" + "A" * 35
GITHUB_TOKEN = "ghp_" + "B" * 36
OPAQUE_KEY = "synthetic-audit-key-not-a-real-credential"
PATTERNS = [
    GOOGLE_KEY, GITHUB_TOKEN, "github_pat_" + "C" * 40,
    "sk-proj-" + "D" * 35, "AKIA" + "E" * 16,
    "xoxb-" + "F" * 30,
    "eyJ" + "G" * 16 + "." + "H" * 20 + "." + "I" * 20,
    "-----BEGIN PRIVATE KEY-----\n" + "J" * 40 + "\n-----END PRIVATE KEY-----",
]


@pytest.mark.parametrize("secret", PATTERNS)
def test_known_secret_formats_are_redacted(secret):
    text = "prefix " + secret + " suffix"
    assert redact_secrets(text) == "prefix " + REDACTED + " suffix"
    assert redact_secrets(redact_secrets(text)) == redact_secrets(text)


@pytest.mark.parametrize("text", [
    'api_key="' + OPAQUE_KEY + '"',
    'GEMINI_API_KEY=' + OPAQUE_KEY,
    'password=' + OPAQUE_KEY,
    'Authorization: Bearer ' + OPAQUE_KEY,
    'https://demo-user:' + OPAQUE_KEY + '@example.test/path',
])
def test_labeled_credentials_are_redacted(text):
    result = redact_secrets(text)
    assert OPAQUE_KEY not in result
    assert REDACTED in result


@pytest.mark.parametrize("field", ["api_key", "access_token", "password", "Authorization", "GEMINI_API_KEY"])
def test_sensitive_structured_fields_are_redacted(field):
    value = {field: "short", "status": "ok", "count": 4}
    assert redact_secrets(value) == {field: REDACTED, "status": "ok", "count": 4}
    assert value[field] == "short"


def test_nested_redaction_preserves_types_and_source():
    value = {GOOGLE_KEY: [{"message": GITHUB_TOKEN, "steps": 3, "approved": True},
                          (GOOGLE_KEY, None)], "safe": "Build dashboard"}
    before = deepcopy(value)
    result = redact_secrets(value)
    assert value == before
    assert result[REDACTED][0] == {"message": REDACTED, "steps": 3, "approved": True}
    assert result[REDACTED][1] == (REDACTED, None)
    assert result["safe"] == "Build dashboard"


def test_configured_environment_secret_without_known_prefix_is_redacted(monkeypatch):
    monkeypatch.setenv("AUDIT_API_KEY", OPAQUE_KEY)
    assert redact_secrets("key repeated: " + OPAQUE_KEY) == "key repeated: " + REDACTED


def test_messages_notes_and_pending_approval_are_filtered_before_storage():
    state = AgentState("user-1", "session-1")
    state.add_message("user", "Please inspect " + GOOGLE_KEY)
    save_note(state, "details", {"items": [GITHUB_TOKEN]})
    state.request_approval("create_github_issue", {"title": "Task " + GOOGLE_KEY})
    stored = json.dumps(asdict(state))
    assert GOOGLE_KEY not in stored and GITHUB_TOKEN not in stored
    assert REDACTED in stored
    assert (state.user_id, state.session_id) == ("user-1", "session-1")


@pytest.mark.parametrize("builder", [build_full_context, build_reduced_context])
def test_context_filters_data_even_if_trusted_code_wrote_state_directly(builder):
    state = AgentState("user-1", "session-1")
    state.notes["legacy"] = GOOGLE_KEY
    state.messages.append({"role": "user", "content": GITHUB_TOKEN})
    context = json.dumps(builder(state, "instructions"))
    assert GOOGLE_KEY not in context and GITHUB_TOKEN not in context


def test_agent_filters_inputs_results_decisions_and_model_payload_without_breaking_approval(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", OPAQUE_KEY)
    repo = {"repo_owner": "owner", "repo_name": "demo"}
    create = {**repo, "title": "New task " + GOOGLE_KEY, "body": OPAQUE_KEY,
              "assignee": "dev-a", "idempotency_key": "audit-task-001"}
    sdk = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=[
        SimpleNamespace(text=json.dumps({"action": "tool", "tool_name": "get_github_issues", "inputs": repo})),
        SimpleNamespace(text=json.dumps({"action": "tool", "tool_name": "create_github_issue", "inputs": create})),
        SimpleNamespace(text=json.dumps({"action": "final", "message": "Done " + GITHUB_TOKEN})),
    ])))
    with patch("google.genai.Client", return_value=sdk) as constructor:
        model = GeminiModel()
    constructor.assert_called_once_with(api_key=OPAQUE_KEY)
    client = MockGitHubClient()
    client.issues[("owner", "demo", 1)] = {"issue_id": 1, "title": GOOGLE_KEY, "assignee": None}
    client.next_issue_number = 2
    state = AgentState("user-1", "session-1")
    agent = ProjectManagerAgent(ToolDispatcher(state, client, ("owner", "demo"),
                                {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}), model)
    pending = agent.run("Create task; pasted credential " + GOOGLE_KEY)
    assert pending["status"] == "awaiting_approval"
    assert len(client.issues) == 1
    result = agent.resume(True)
    assert result["status"] == "completed" and result["steps_used"] == 6
    assert len(client.issues) == 2
    assert client.issues[("owner", "demo", 2)]["title"] == "New task " + REDACTED
    assert state.approved_action is None
    material = json.dumps([asdict(state), agent.trace, result, pending,
                           sdk.models.generate_content.call_args_list], default=str)
    for secret in (GOOGLE_KEY, GITHUB_TOKEN, OPAQUE_KEY):
        assert secret not in material


def test_trace_writer_filters_raw_report_and_preserves_json(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_API_KEY", OPAQUE_KEY)
    path = tmp_path / "docs" / "traces" / "audit.json"
    report = {"request": GOOGLE_KEY, "trace": [{"message": OPAQUE_KEY}], "steps": 4}
    write_trace(path, report)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"request": REDACTED, "trace": [{"message": REDACTED}], "steps": 4}
    assert report["request"] == GOOGLE_KEY


def test_gemini_adapter_filters_direct_context_contracts_and_response():
    sdk = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(return_value=SimpleNamespace(
        text=json.dumps({"action": "final", "message": GOOGLE_KEY})))))
    context = {"notes": {"pasted": GOOGLE_KEY}}
    result = GeminiModel(client=sdk).decide(context, [{"description": GITHUB_TOKEN}])
    sent = sdk.models.generate_content.call_args.kwargs["contents"]
    assert GOOGLE_KEY not in sent and GITHUB_TOKEN not in sent
    assert result["message"] == REDACTED
    assert context["notes"]["pasted"] == GOOGLE_KEY


def test_context_experiment_filters_prompt_and_answer():
    from src.llm_context_experiment import ask_model, EXPECTED_ANSWER
    expected = deepcopy(EXPECTED_ANSWER)
    expected["tasks"][0]["title"] = GITHUB_TOKEN
    sdk = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(return_value=SimpleNamespace(
        text=json.dumps(expected),
        usage_metadata=SimpleNamespace(prompt_token_count=12)))))
    answer, tokens, elapsed = ask_model(sdk, {"notes": {"pasted": GOOGLE_KEY}})
    assert GOOGLE_KEY not in sdk.models.generate_content.call_args.kwargs["contents"]
    expected["tasks"][0]["title"] = REDACTED
    assert answer == expected
    assert tokens == 12 and elapsed >= 0


@pytest.mark.parametrize("name", [
    "show_tests", "show_context_comparison", "show_retry_demo", "show_scenarios",
    "show_llm_comparison", "show_security_demo",
])
def test_notebook_subprocess_errors_redact_stdout_and_stderr(name, monkeypatch, capsys):
    import sys
    from src import colab_display
    monkeypatch.setenv("GEMINI_API_KEY", OPAQUE_KEY)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(
        userdata=SimpleNamespace(get=lambda key: OPAQUE_KEY)))
    monkeypatch.setattr(colab_display.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="stdout " + GOOGLE_KEY, stderr="stderr " + OPAQUE_KEY))
    # מסלול התרחישים קורא גם סיכום JUnit לפני הצגת השגיאה.
    root = ET.Element("testsuite")
    for _ in range(9):
        ET.SubElement(root, "testcase")
    monkeypatch.setattr(colab_display.ET, "parse", lambda *a, **k: ET.ElementTree(root))
    monkeypatch.setattr(colab_display, "display", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        getattr(colab_display, name)()
    output = capsys.readouterr().out
    assert GOOGLE_KEY not in output and OPAQUE_KEY not in output
    assert REDACTED in output


def test_normal_text_and_tool_data_remain_unchanged():
    value = {"user_id": "demo-user", "session_id": "session-1", "input_tokens": 418,
             "tool": "get_github_issues", "status": "ok", "hours": 8,
             "message": "Build dashboard; GEMINI_API_KEY is required; timeout=3"}
    assert redact_secrets(value) == value
