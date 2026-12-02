"""

מנגנון מרכזי להפעלת הכלים ולניהול אישור פעולות כתיבה

"""

from copy import deepcopy
from jsonschema import validate, ValidationError
from src.redaction import redact_secrets
from src.tool_validation import is_json_data, validate_tool_output, WRITE_RESPONSE_ERROR

from src.read_tools import (
    get_github_issues, get_github_issues_tool,
    get_team_members, get_team_members_tool,
    estimate_workload, estimate_workload_tool,
)
from src.write_tools import (
    validate_project_inputs, validate_project_inputs_tool,
    create_github_issue_tool, update_github_issue_tool,
)
from src.approval import (
    request_write_approval, handle_user_approval, execute_approved_write,
)


# רשימת הכלים המורשים להפעלה על ידי הסוכן
TOOL_CONTRACTS = {
    tool["name"]: tool for tool in (
        get_github_issues_tool, get_team_members_tool,
        estimate_workload_tool, validate_project_inputs_tool,
        create_github_issue_tool, update_github_issue_tool,
    )
}
WRITE_NAMES = {"create_github_issue", "update_github_issue"}
REPO_NAMES = WRITE_NAMES | {"get_github_issues"}


def tool_error(error_type, message):
    return {"status": "error", "data": None, "error": {
        "type": error_type, "message": message, "retryable": False,
    }}


def get_tool_contracts():
    # העתק מונע שינוי חוזים על ידי רכיבים אחרים
    return deepcopy(list(TOOL_CONTRACTS.values()))


class ToolDispatcher:
    def __init__(self, state, client, allowed_repo, project, existing_tasks_only=False):
        # הנתונים מתקבלים מהיישום ולא מהמודל
        self.state = state
        self.client = client
        self.allowed_repo = tuple(allowed_repo)
        self.project = deepcopy(project)
        # מצב זה נקבע ביישום לתכנון Issues קיימים בלבד, ולא על ידי המודל.
        self.existing_tasks_only = existing_tasks_only
        self.reset_task_sources()

    def reset_task_sources(self):
        self._source_issues = None

    def _check_task_sources(self, inputs):
        if not self.existing_tasks_only:
            return None
        if self._source_issues is None:
            return tool_error("source_data_required", "Read existing issues before planning their allocation.")
        seen = set()
        for task in inputs["tasks"]:
            task_id = task["task_id"]
            if (task_id in seen or task_id not in self._source_issues
                    or task["title"] != self._source_issues[task_id]):
                return tool_error("source_task_mismatch",
                                  "Existing task IDs and titles must match the latest issue read exactly.")
            seen.add(task_id)
        return None

    def _validate_output(self, tool_name, result):
        return validate_tool_output(
            result, TOOL_CONTRACTS[tool_name]["output_schema"],
            message=WRITE_RESPONSE_ERROR if tool_name in WRITE_NAMES else None,
        )

    def _check_inputs(self, tool_name, inputs):
        if not isinstance(tool_name, str) or tool_name not in TOOL_CONTRACTS:
            return tool_error("invalid_tool", "Tool is not allowed.")
        if not is_json_data(inputs):
            return tool_error("invalid_input", "Inputs must contain only valid JSON values.")
        try:
            validate(instance=inputs, schema=TOOL_CONTRACTS[tool_name]["input_schema"])
        except ValidationError as error:
            return tool_error("invalid_input", error.message)

        # הגבלת הקריאה והכתיבה למאגר שהוגדר מראש
        if tool_name in REPO_NAMES:
            requested = (inputs["repo_owner"], inputs["repo_name"])
            if tuple(x.casefold() for x in requested) != tuple(x.casefold() for x in self.allowed_repo):
                return tool_error("permission_denied", "Repository is not allowed.")
                # הגבלת שיוך משימות לחברי הצוות המוגדרים בפרויקט
        if tool_name in WRITE_NAMES:
            if not isinstance(self.project, dict) or not is_json_data(self.project):
                return tool_error("invalid_project_data", "Project must contain only valid JSON values.")
            project_result = get_team_members({"project_id": self.project.get("project_id", "")}, self.project)
            if project_result["status"] != "ok":
                return tool_error("invalid_project_data", "Project members must be valid before writing.")
            assignee = inputs.get("assignee")

            allowed_members = {
                member["login"].casefold()
                for member in self.project.get("members", [])
            }

            if assignee is not None and assignee.casefold() not in allowed_members:
                return tool_error(
                    "permission_denied",
                    "Assignee is not a member of the project team."
                )
        
        
        return None

    def execute(self, tool_name, inputs):
        """הפעלת כלי מתוך לולאת הסוכן. כתיבה רק מבקשת אישור"""
        inputs = deepcopy(inputs)
        error = self._check_inputs(tool_name, inputs)
        if error is not None:
            return error

        if self.state.pending_action is not None or self.state.approved_action is not None:
            return tool_error("approval_pending", "Resolve the pending action first.")

        if tool_name == "get_github_issues":
            self.reset_task_sources()
            result = self._validate_output(
                tool_name, get_github_issues(inputs, self.client, self.allowed_repo))
            if result["status"] == "ok":
                self._source_issues = {str(issue["id"]): issue["title"]
                                       for issue in redact_secrets(result["data"]["issues"])}
            return result
        if tool_name == "get_team_members":
            return self._validate_output(tool_name, get_team_members(inputs, self.project))
        if tool_name == "estimate_workload":
            return self._validate_output(
                tool_name, self._check_task_sources(inputs) or estimate_workload(inputs))
        if tool_name == "validate_project_inputs":
            return self._validate_output(
                tool_name, self._check_task_sources(inputs) or validate_project_inputs(inputs))

        # אין אפשרות להעביר אישור כחלק מפרמטרי הכלי
        result = request_write_approval(self.state, tool_name, inputs)
        if result["status"] != "ok":
            return result
        return self._validate_output(
            tool_name, tool_error("approval_required", "Explicit user approval is required."))

    def resolve_approval(self, approved):
        """המשך פעולה ממתינה בעקבות החלטת משתמש מהממשק בלבד"""
        if type(approved) is not bool:
            return tool_error("invalid_input", "Approval must be a boolean.")
        pending = deepcopy(self.state.pending_action)
        if pending is None:
            return tool_error("no_pending_action", "No action awaits approval.")

        # בדיקה חוזרת לפני ביצוע פעולה שאושרה
        name, inputs = pending["tool_name"], pending["inputs"]
        error = self._check_inputs(name, inputs)
        if error is not None or name not in WRITE_NAMES:
            self.state.reject_action()
            return error or tool_error("invalid_tool", "Not a write tool.")

        result = handle_user_approval(self.state, approved)
        if result["status"] != "ok":
            return result
        if not approved:
            return tool_error("approval_rejected", "The user rejected the action.")
        return self._validate_output(
            name, execute_approved_write(self.state, name, inputs, self.client))
