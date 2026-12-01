"""

לולאת סוכן מנהל פרויקט עם תקציב צעדים ואישור משתמש

"""

import json
from copy import deepcopy
from jsonschema import validate, ValidationError

from src.tools import WRITE_NAMES, TOOL_CONTRACTS, get_tool_contracts
from src.memory import save_note, get_note, build_full_context, build_reduced_context
from src.redaction import redact_secrets
from src.model_schemas import InvalidModelOutput, validate_model_decision


class ProjectManagerAgent:
    def __init__(self, dispatcher, model, context_mode="reduced"):
        if context_mode not in ("full", "reduced"):
            raise ValueError("context_mode must be full or reduced.")
        self.context_mode = context_mode
        self.dispatcher = dispatcher
        self.state = dispatcher.state
        self.model = model
        self.trace = []
        self.active = False
        self.last_tool_result = None
        self.required_tools = ()
        self.required_writes = ()

    def _result(self, status, message="", **details):
        return redact_secrets({"status": status, "message": message,
                               "steps_used": self.state.steps_used, **deepcopy(details)})

    def _record(self, event, **details):
        self.trace.append(redact_secrets({"step": self.state.steps_used,
                                         "event": event, **deepcopy(details)}))

    # כל קריאת מודל או הפעלת כלי צורכת צעד אחד
    def _take_step(self):
        if self.state.steps_used >= self.state.max_steps:
            return False
        self.state.steps_used += 1
        return True

    def _finish(self, status, message):
        self.active = False
        self.state.add_message("assistant", message)
        self._record("stop", status=status, message=message)
        return self._result(status, message,
                            last_tool_result=self.last_tool_result)

    def _limit(self):
        # אין להשאיר פעולת כתיבה ממתינה כאשר תקציב הצעדים נגמר
        self.state.reject_action()
        return self._finish("step_limit", "Step budget exhausted.")

    def _waiting(self):
        note = get_note(self.state, "current_request", {})
        entry = note.get("latest_tool_results", {}).get("estimate_workload")
        plan = deepcopy(entry["result"]["data"]) if entry else None
        message = "User approval required."
        if plan is not None:
            rows = ["תוכנית החלוקה:", "משימה | שעות | חבר צוות"]
            rows.extend(
                f"{a['task_id']}: {a['title']} | {a['hours']} | {a['assignee'] or 'לא משויכת'}"
                for a in plan["assignments"]
            )
            message = "\n".join(rows) + "\n\n" + message
        return self._result("awaiting_approval", message,
                            pending_action=self.state.pending_action, work_plan=plan)

    def _context(self):
        # ההנחיות הקבועות נשלחות בנפרד על ידי מתאם המודל.
        builder = (build_reduced_context if self.context_mode == "reduced"
                   else build_full_context)
        context = builder(self.state, None)
        context.pop("system_prompt", None)
        context.update({
            "allowed_repo": list(self.dispatcher.allowed_repo),
            "project_id": self.dispatcher.project.get("project_id"),
            "remaining_steps": self.state.max_steps - self.state.steps_used,
            "missing_required_tools": self._missing_required_tools(),
            "missing_required_writes": self._missing_required_writes(),
        })
        return redact_secrets(context)

    def _save_tool_result(self, name, result, inputs=None):
        result = redact_secrets(result)
        inputs = redact_secrets(inputs)
        self.last_tool_result = deepcopy(result)
        self.state.add_message("tool", json.dumps(
            {"tool_name": name, "result": result}, ensure_ascii=False))
        # שומרים תוצאות מוצלחות כנתונים בלבד, ולא כהוראות או כאישורים.
        # תוצאות קריאה וחישוב נשמרות לפי שם כלי; פעולות כתיבה נשמרות ברשימה.
        if result.get("status") == "ok":
            note = get_note(self.state, "current_request", {})
            entry = {"tool_name": name, "inputs": deepcopy(inputs),
                     "result": deepcopy(result)}
            if name in WRITE_NAMES:
                note.setdefault("completed_writes", []).append(entry)
            else:
                note.setdefault("latest_tool_results", {})[name] = entry
            save_note(self.state, "current_request", note)
        self._record("tool_result", tool_name=name, result=result)

    def _missing_required_tools(self):
        # בודקים תוצאות מוצלחות של הבקשה הנוכחית בלבד.
        note = get_note(self.state, "current_request", {})
        reads = note.get("latest_tool_results", {})
        writes = note.get("completed_writes", [])
        completed = set()
        for name, entry in reads.items():
            result = entry["result"]
            if result.get("status") != "ok":
                continue
            if name == "validate_project_inputs" and result.get("data", {}).get("valid") is not True:
                continue
            completed.add(name)
        for entry in writes:
            if entry["result"].get("status") == "ok":
                completed.add(entry["tool_name"])
        return [name for name in self.required_tools if name not in completed]

    @staticmethod
    def _write_target(action):
        inputs = action["inputs"]
        identifier = (inputs["issue_number"] if action["tool_name"] == "update_github_issue"
                      else inputs["idempotency_key"])
        return (action["tool_name"], inputs["repo_owner"].casefold(),
                inputs["repo_name"].casefold(), identifier)

    def _missing_required_writes(self):
        # הפעולה האחרונה לכל יעד קובעת; שכפול עדכון אחד אינו משלים יעדים אחרים.
        note = get_note(self.state, "current_request", {})
        latest = {self._write_target(entry): entry for entry in note.get("completed_writes", [])}
        return [deepcopy(action) for action in self.required_writes
                if latest.get(self._write_target(action), {}).get("inputs") != action["inputs"]]

    # התחלת בקשה חדשה. תקציב הצעדים מתאפס רק בתחילת בקשה חדשה.
    def run(self, user_message, required_tools=None, required_writes=None):
        if self.state.pending_action is not None:
            return self._waiting()
        if self.active or self.state.approved_action is not None:
            return self._result("invalid_state", "Resolve the active request first.")
        if not isinstance(user_message, str) or not user_message.strip():
            return self._result("invalid_input", "A nonempty user message is required.")
        # רשימת הכלים הנדרשים נקבעת בממשק ההרצה, לא על ידי המודל.
        if required_tools is None:
            required_tools = ()
        if (not isinstance(required_tools, (list, tuple)) or
                any(not isinstance(name, str) or name not in TOOL_CONTRACTS
                    for name in required_tools)):
            return self._result("invalid_input", "Invalid required tools.")
        # היישום מגדיר פעולות מדויקות; אין להסיק מזהה Issue ממזהה משימה שהמודל המציא.
        if required_writes is None:
            required_writes = ()
        if not isinstance(required_writes, (list, tuple)):
            return self._result("invalid_input", "Invalid required writes.")
        try:
            targets = set()
            for action in required_writes:
                if (not isinstance(action, dict) or set(action) != {"tool_name", "inputs"}
                        or not isinstance(action["tool_name"], str)
                        or action["tool_name"] not in WRITE_NAMES):
                    return self._result("invalid_input", "Invalid required writes.")
                validate(action["inputs"], TOOL_CONTRACTS[action["tool_name"]]["input_schema"])
                target = self._write_target(action)
                if target in targets:
                    return self._result("invalid_input", "Duplicate required write target.")
                targets.add(target)
        except ValidationError:
            return self._result("invalid_input", "Invalid required writes.")
        self.required_tools = tuple(dict.fromkeys(required_tools))
        self.required_writes = tuple(redact_secrets(required_writes))
        user_message = redact_secrets(user_message)
        self.dispatcher.reset_task_sources()
        self.state.steps_used = 0
        self.trace = []
        self.last_tool_result = None
        self.active = True
        # מונעים שימוש בתוצאות של בקשה קודמת כאילו הן תוצאות הבקשה הנוכחית.
        save_note(self.state, "current_request", {
            "user_message": user_message, "latest_tool_results": {},
            "completed_writes": [],
        })
        self.state.add_message("user", user_message)
        return self._loop()

    # קבלת החלטת אישור מממשק המשתמש בלבד, ולא מתוך תשובת המודל
    def resume(self, approved):
        if not self.active or self.state.pending_action is None:
            return self._result("no_pending_action", "No action awaits approval.")
        if type(approved) is not bool:
            return self._result("invalid_input", "Approval must be a boolean.")
        pending = deepcopy(self.state.pending_action)
        self._record("human_decision", approved=approved, action=pending)
        if not approved:
            result = self.dispatcher.resolve_approval(False)
            self._save_tool_result(pending["tool_name"], result, pending["inputs"])
            return self._finish("approval_rejected", "The user rejected the action.")
        if not self._take_step():
            return self._limit()
        self._record("approved_write", action=pending)
        try:
            result = self.dispatcher.resolve_approval(True)
        except Exception:
            self.state.reject_action()
            return self._finish("tool_error", "Write execution failed; verify its outcome before retrying.")
        self._save_tool_result(pending["tool_name"], result, pending["inputs"])
        if result["status"] != "ok":
            return self._finish("tool_error", "The approved write failed; no automatic retry.")
        return self._loop()

    def _loop(self):
        while self.active:
            if self.state.pending_action is not None:
                return self._waiting()
            if not self._take_step():
                return self._limit()

            # המודל מציע פעולה בלבד. הקוד אחראי על הביצוע וההרשאות.
            try:
                decision = redact_secrets(self.model.decide(self._context(), get_tool_contracts()))

            except InvalidModelOutput:
                return self._finish("invalid_decision", "Invalid model decision.")
            except Exception as error:
                # תיעוד סוג השגיאה ללא חשיפת מידע רגיש
                self._record(
                    "model_error",
                    error_type=type(error).__name__,
                    error_code=getattr(error, "code", None)
                )

                return self._finish("model_error", "Model call failed.")
            self._record("model_decision", decision=decision)
            try:
                validate_model_decision(decision)
            except InvalidModelOutput:
                return self._finish("invalid_decision", "Invalid model decision.")
            if not isinstance(decision, dict):
                return self._finish("invalid_decision", "Invalid model decision.")
            action = decision.get("action")

            # החלטות עצירה תקינות: תשובה, בקשת הבהרה או בקשה מחוץ לתחום
            if action in ("final", "clarify", "out_of_scope"):
                message = decision.get("message")
                if set(decision) != {"action", "message"} or not isinstance(message, str) or not message.strip():
                    return self._finish("invalid_decision", "Invalid model message.")
                if action == "final":
                    missing = self._missing_required_tools()
                    missing_writes = self._missing_required_writes()
                    if missing or missing_writes:
                        self._record("completion_check_failed", missing_required_tools=missing,
                                     missing_required_writes=missing_writes)
                        message = "Required tools not completed: " + ", ".join(missing)
                        if missing_writes:
                            message += f"; required writes remaining: {len(missing_writes)}"
                        return self._finish("incomplete", message)
                statuses = {"final": "completed", "clarify": "needs_clarification",
                            "out_of_scope": "out_of_scope"}
                return self._finish(statuses[action], message)

            if (action != "tool" or set(decision) != {"action", "tool_name", "inputs"}
                    or not isinstance(decision.get("tool_name"), str)
                    or not isinstance(decision.get("inputs"), dict)):
                return self._finish("invalid_decision", "Invalid tool decision.")

            name, inputs = decision["tool_name"], decision["inputs"]
            # לכלי כתיבה נדרש צעד לבקשת האישור וצעד נפרד לביצוע לאחר אישור
            needed = 2 if name in WRITE_NAMES else 1
            if self.state.max_steps - self.state.steps_used < needed:
                return self._limit()
            self._take_step()
            self.state.add_message("assistant", json.dumps(decision, ensure_ascii=False))
            self._record("tool_call", tool_name=name, inputs=inputs)
            try:
                result = self.dispatcher.execute(name, inputs)
            except Exception:
                self.state.reject_action()
                return self._finish("tool_error", "Tool execution failed.")
            self._save_tool_result(name, result, inputs)

            if result["status"] == "ok":
                continue
            if (result["error"]["type"] == "approval_required"
                    and self.state.pending_action is not None):
                return self._waiting()
            # ניסיונות חוזרים בקריאה מטופלים בתוך הכלי; אין ניסיון חוזר אוטומטי בכתיבה
            return self._finish("tool_error", result["error"]["message"])
