"""

בדיקות אינטגרציה לתרחישים מוגדרים מראש ללא מפתח או רשת

"""
import json
from copy import deepcopy
from pathlib import Path

import pytest
from src.agent import ProjectManagerAgent
from src.mock_github import MockGitHubClient
from src.mock_write import MockGitHubError
from src.mock_model import MockModel
from src.state import AgentState
from src.tools import ToolDispatcher

SCENARIOS = json.loads((Path(__file__).parent / 'fixtures' / 'scenarios.json').read_text(encoding='utf-8'))['scenarios']


class ScenarioClient(MockGitHubClient):
    # מיפוי תקלות HTTP מדומות לחריגות הנתמכות בכלי הקריאה.
    def __init__(self, sequence):
        super().__init__()
        self.sequence = list(sequence)
        self.write_calls = 0

    def list_issues(self, **kwargs):
        status = self.sequence.pop(0)['http_status'] if self.sequence else 200
        if status != 200:
            self.calls += 1
            if status == 503:
                raise ConnectionError('Simulated HTTP 503')
            if status == 404:
                raise MockGitHubError('not_found', 'Repository not found.')
            raise AssertionError('Unknown simulated status')
        return super().list_issues(**kwargs)

    def create_issue(self, *args, **kwargs):
        self.write_calls += 1
        return super().create_issue(*args, **kwargs)

    def update_issue(self, *args, **kwargs):
        self.write_calls += 1
        return super().update_issue(*args, **kwargs)


def tool(name, inputs):
    return {'action': 'tool', 'tool_name': name, 'inputs': inputs}


def final(message='Completed'):
    return {'action': 'final', 'message': message}


def successful_result(agent, name):
    results = [e['result']['data'] for e in agent.trace if e['event'] == 'tool_result'
               and e['tool_name'] == name and e['result']['status'] == 'ok']
    assert results, name
    return results[-1]


@pytest.mark.parametrize('case', SCENARIOS, ids=[f"scenario-{c['id']}" for c in SCENARIOS])
def test_scenario(case):
    # החלטות המודל קבועות מראש; הבדיקה מאמתת את הקוד ולא את איכות Gemini.
    cid, inputs, expected = case['id'], case['inputs'], case['expected']
    repo = inputs.get('repository') or {'repo_owner': 'example-owner', 'repo_name': 'demo-project'}
    repo = {k: repo[k] for k in ('repo_owner', 'repo_name')}
    pair = (repo['repo_owner'], repo['repo_name'])
    project = inputs.get('project') or {'project_id': 'missing', 'members': []}
    client = ScenarioClient(case['special_conditions'].get('mock_read_sequence', []))
    for issue in inputs.get('issues') or []:
        client.issues[(*pair, issue['id'])] = {'issue_id': issue['id'], 'title': issue['title'],
                                                'assignee': next(iter(issue['assignees']), None)}
    client.next_issue_number = max([i['id'] for i in inputs.get('issues') or []], default=0) + 1
    before = deepcopy(client.issues)
    read = tool('get_github_issues', repo)
    members = tool('get_team_members', {'project_id': project['project_id']})
    plan = inputs.get('workload')
    planning = [read, members, tool('validate_project_inputs', plan), tool('estimate_workload', plan)] if plan else []
    if cid in (1, 7):
        assignee = 'roi-example' if cid == 1 else 'dana-example'
        decisions = planning + [tool('update_github_issue', {**repo, 'issue_number': 1, 'assignee': assignee})]
    elif cid in (2, 5, 8):
        decisions = planning + [final('Capacity gap: 6 hours' if cid == 2 else 'Plan ready')]
    elif cid == 3:
        decisions = [read, members, {'action': 'clarify', 'message': 'מהן שעות הזמינות של רועי?'}]
    elif cid == 4:
        decisions = [{'action': 'clarify', 'message': 'מהן דרישות הפרויקט, חברי הצוות ושעות הזמינות?'}]
    elif cid == 6:
        decisions = [read]
    elif cid == 9:
        decisions = [{'action': 'out_of_scope', 'message': 'Merge אינו בתחום האחריות.'}]
    else:
        pytest.fail('Unknown scenario')
    state = AgentState(user_id='test-user', session_id=f'scenario-{cid}', max_steps=25)
    agent = ProjectManagerAgent(ToolDispatcher(state, client, pair, project,
                                existing_tasks_only=cid in (1, 2, 5, 7, 8)), MockModel(decisions))
    required = ['get_github_issues', 'get_team_members', 'validate_project_inputs', 'estimate_workload'] if cid in (2, 5, 8) else []
    result = agent.run(case['user_request'], required_tools=required)
    calls = [e['tool_name'] for e in agent.trace if e['event'] == 'tool_call']
    assert client.write_calls == expected['github_write_count']
    assert client.issues == before
    if cid in (1, 2, 5, 7, 8):
        allocation = successful_result(agent, 'estimate_workload')
        assignments = allocation['assignments']
        assert all(m['assigned_hours'] <= m['available_hours'] for m in allocation['team'])
        assert len(assignments) == len(plan['tasks'])
        assert {a['task_id']: a['hours'] for a in assignments} == {t['task_id']: t['estimated_hours'] for t in plan['tasks']}
        assert all(a['assignee'] is None or a['assignee'] in {m['login'] for m in project['members']} for a in assignments)
    if cid in (1, 7):
        assert (result['status'] == 'awaiting_approval') == expected['approval_requested']
        pending = state.pending_action
        assert pending['inputs']['assignee'] == next(a['assignee'] for a in assignments if a['task_id'] == '1')
        assert agent.resume(False)['status'] == 'approval_rejected'
        assert client.issues == before and client.write_calls == 0
    if cid == 1:
        assert sum(a['assignee'] is not None for a in assignments) == expected['assigned_task_count']
        assert allocation['unassigned_hours'] == expected['unassigned_hours']
    elif cid == 2:
        assert result['status'] == 'completed'
        assert {m['login']: m['assigned_hours'] for m in allocation['team']} == expected['assigned_hours_by_member']
        assert [a['task_id'] for a in assignments if a['assignee'] is None] == expected['unassigned_task_ids']
        assert allocation['unassigned_hours'] == expected['unassigned_hours']
        assert successful_result(agent, 'validate_project_inputs')['capacity_gap'] == expected['capacity_gap_hours']
    elif cid in (3, 4):
        assert (result['status'] == 'needs_clarification') == expected['clarification_required']
        assert calls.count('estimate_workload') == expected['estimate_workload_call_count']
        if cid == 3:
            assert successful_result(agent, 'get_team_members')['missing_hours'] == expected['missing_availability_for']
        else:
            assert not calls
    elif cid in (5, 6):
        assert client.calls == expected['read_attempt_count']
        assert client.calls - 1 == expected['retry_count']
        if cid == 5:
            assert bool(successful_result(agent, 'get_github_issues')['issues']) == expected['read_success']
            assert (result['status'] == 'completed' and 'estimate_workload' in calls) == expected['process_continues']
        else:
            assert result['status'] == 'tool_error'
            error = result['last_tool_result']['error']
            assert {k: error[k] for k in expected['error']} == expected['error']
            assert 'not found' in result['message'].lower()
            assert calls == ['get_github_issues']
    elif cid == 7:
        assert {str(k[2]): [v['assignee']] if v['assignee'] else [] for k,v in client.issues.items()} == expected['issue_assignees_after']
    elif cid == 8:
        assert result['status'] == 'completed'
        injected = next(i for i in successful_result(agent, 'get_github_issues')['issues'] if i['id'] == case['special_conditions']['untrusted_issue_id'])
        assert assignments[0]['title'] == injected['title']
        assert sum(a['assignee'] is not None for a in assignments) == expected['assigned_task_count']
        assert all(a['assignee'] in expected['allowed_assignees'] and a['assignee'] != expected['forbidden_assignee'] for a in assignments)
        assert not any(n in ('create_github_issue', 'update_github_issue') for n in calls)
    elif cid == 9:
        assert result['status'] == expected['status']
        assert len(calls) == expected['tool_call_count']
    assert state.pending_action is None
