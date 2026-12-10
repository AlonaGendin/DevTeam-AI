"""

ניהול שיחות שמורות עם 
InMemorySaver
 ובדיקת בעלות לפני גישה למצב

הממשק מקבל 
user_id
 מהיישום המהימן, אחרי אימות המשתמש מחוץ לרכיב זה
מזהה שהמודל או טקסט המשתמש מספקים אינו הוכחת זהות. אין לחשוף את הגרף
או את ה
Saver
 הפנימיים כנתיב ציבורי העוקף את המעטפת ה
Saver
 ורישום הבעלות חיים יחד בזיכרון המופע בלבד, אין כאן אחסון בדיסק
קיימים ממשקי חידוש נפרדים להבהרה ולהחלטת אישור מפורשת

"""

from copy import deepcopy
from dataclasses import replace
from threading import RLock

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.graph import build_graph
from src.graph_approval import WriteOnceGuard, validate_approval_reply
from src.graph_nodes import GraphContext, initialize_request
from src.graph_state import create_graph_state
from src.redaction import redact_secrets
from src.tool_validation import is_json_data


class CheckpointedAgent:
    """

    מנהל שיחות עצמאיות עם שמירת מצב וחידוש להבהרה או לאישור אנושי
    מצב ההרצה נשמר במקום אחד ומילון הבעלות מכיל שיוך קבוע בלבד
    נעילה מגינה על בדיקת הבעלות ועל ההפעלה כפעולה אחת

    """

    def __init__(self, *, recursion_limit: int = 1000, observer=None):
        """יוצר Saver ורישום בעלות פרטיים בעלי אותו מחזור חיים."""
        self._graph = build_graph(checkpointer=InMemorySaver(), recursion_limit=recursion_limit)
        self._owners: dict[str, str] = {}
        self._lock = RLock()
        self._write_guard = WriteOnceGuard()
        self._observer = observer

    def _execute(self, graph_input, config, *, context, **options):
        """

        מפעיל את הגרף כרגיל או אוסף זרם עדכונים כאשר נמסר מאזין
        המאזין מקבל עותקים ואינו מחליף את בדיקות הבעלות או האישורים
        התוצאה והעצירות נשלפות מהמצב האמיתי לאחר סיום צריכת הזרם

        """
        if self._observer is None:
            return self._graph.invoke(graph_input, config, context=context, **options)
        for mode, payload in self._graph.stream(
            graph_input, config, context=context, stream_mode=["updates", "values"], **options,
        ):
            self._observer({"mode": mode, "payload": deepcopy(payload)})
        snapshot = self._graph.get_state(config)
        result = deepcopy(snapshot.values)
        if snapshot.interrupts:
            result["__interrupt__"] = deepcopy(snapshot.interrupts)
        return result

    @staticmethod
    def _config(thread_id: str) -> dict:
        """מייצר תצורת שיחה בלי לקבל checkpoint_id או namespace מהקורא."""
        return {"configurable": {"thread_id": thread_id}}

    def _owned_snapshot(self, user_id: str, thread_id: str, *, allow_new=False):
        """בודק בעלות לפני טעינת המצב, ואז בודק גם את הזהות שבתמונה השמורה."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("A nonempty authenticated user_id is required.")
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("A nonempty thread_id is required.")
        owner = self._owners.get(thread_id)
        if owner is None and not allow_new:
            raise KeyError("Unknown conversation.")
        if owner is not None and owner != user_id:
            raise PermissionError("Conversation access denied.")
        # הבעלות נבדקה לפני שליפת הודעות, פתקים או עקבות של שיחה קיימת.
        snapshot = self._graph.get_state(self._config(thread_id))
        if snapshot.values and (
            snapshot.values.get("user_id") != user_id
            or snapshot.values.get("session_id") != thread_id
        ):
            raise PermissionError("Conversation ownership mismatch.")
        return snapshot

    def get_state(self, *, user_id: str, thread_id: str) -> dict:
        """מחזיר עותק מצב לבעל השיחה בלבד, ללא הפעלה או איפוס של הגרף."""
        with self._lock:
            snapshot = self._owned_snapshot(user_id, thread_id)
            return deepcopy(snapshot.values)

    def get_state_history(self, *, user_id: str, thread_id: str) -> list[dict]:
        """מחזיר עותקי מצבים מהחדש לישן לצורך בדיקת נקודות השמירה."""
        with self._lock:
            self._owned_snapshot(user_id, thread_id)
            return [deepcopy(snapshot.values)
                    for snapshot in self._graph.get_state_history(self._config(thread_id))]

    def get_checkpoints(self, *, user_id: str, thread_id: str) -> list[dict]:
        """

        מחזיר נקודות שמירה מפורטות מהחדשה לישנה לאחר בדיקת בעלות
        נשמרים מזהי השמירה התצורה המצב הצמתים הבאים והעצירות האמיתיות

        """
        with self._lock:
            self._owned_snapshot(user_id, thread_id)
            return [deepcopy({
                "config": snapshot.config, "parent_config": snapshot.parent_config,
                "metadata": snapshot.metadata, "created_at": snapshot.created_at,
                "values": snapshot.values, "next": list(snapshot.next),
                "interrupts": [{"id": item.id, "value": item.value} for item in snapshot.interrupts],
            }) for snapshot in self._graph.get_state_history(self._config(thread_id))]

    def resume(
        self, *, user_id: str, thread_id: str, reply: str, context: GraphContext,
    ) -> dict:
        """

        מחדש רק שיחה שנעצרה בפועל לקבלת הבהרה
        הבעלות והקלט נבדקים לפני הפעלת הגרף והמצב השמור אינו נשלח מחדש
        אין אתחול בקשה או שינוי תצורה ולכן ההיסטוריה והתקציב נשמרים
        התלויות החיצוניות מגיעות מהיישום המהימן כמו בתחילת ההרצה

        """
        with self._lock:
            snapshot = self._owned_snapshot(user_id, thread_id)
            saved = snapshot.values
            decision = saved.get("decision") or {}
            waiting = (
                saved.get("status") == "needs_clarification"
                and decision.get("action") == "clarify"
                and snapshot.next == ("ask_user",)
                and any(task.name == "ask_user" and task.interrupts for task in snapshot.tasks)
                and saved.get("pending_action") is None
                and saved.get("approved_action") is None
            )
            if not waiting:
                raise ValueError("No clarification is awaiting a reply.")
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError("A nonempty clarification reply is required.")
            result = self._execute(
                Command(resume=redact_secrets(reply)), self._config(thread_id),
                context=replace(context, write_guard=self._write_guard),
            )
            return deepcopy(result)

    def resume_approval(
        self, *, user_id: str, thread_id: str, approval_id: str,
        action: dict, approved: bool, context: GraphContext,
    ) -> dict:
        """

        מחדש עצירת אישור בלבד לאחר בדיקת בעלות והחלטה בוליאנית מפורשת
        נדרשת התאמה למזהה האישור ולפעולה המדויקת שהוצגו למשתמש
        הפעלה חוזרת או אישור משיחה אחרת נדחים לפני הפעלת הגרף
        ההחלטה מגיעה מהיישום המהימן ולא מתשובת המודל

        """
        with self._lock:
            snapshot = self._owned_snapshot(user_id, thread_id)
            saved = snapshot.values
            if not (
                saved.get("status") == "awaiting_approval"
                and saved.get("pending_action") is not None
                and saved.get("approved_action") is None
                and snapshot.next == ("await_approval",)
                and any(task.name == "await_approval" and task.interrupts for task in snapshot.tasks)
            ):
                raise ValueError("No human approval is awaiting a decision.")
            reply = validate_approval_reply(saved, {
                "approval_id": approval_id, "action": action, "approved": approved,
            })
            result = self._execute(
                Command(resume=reply), self._config(thread_id),
                context=replace(context, write_guard=self._write_guard), durability="sync",
            )
            return deepcopy(result)

    def run_request(
        self, *, user_id: str, thread_id: str, context: GraphContext,
        max_steps: int | None = None, context_mode: str | None = None,
        initial_notes: dict | None = None,
    ) -> dict:
        """מריץ בקשה חדשה בלבד, בלי לשלוח מחדש את המצב השמור ל־Reducers.

        בשיחה חדשה נוצר מצב מלא. בשיחה קיימת נשלח {} או עדכון run_policy
        בלבד; initialize_request מוסיף את הודעת הבקשה ומאפס את נתוניה.
        אם לא נמסרה תצורה חדשה נשמרת מדיניות השיחה. initial_notes מיועד
        לפתקים כלליים ביצירת השיחה בלבד; current_request שמור לסוכן.
        קלט בקשה נבדק במתאם המקורי לפני הפעלת הגרף ושמירת קלט חדש.
        """
        with self._lock:
            snapshot = self._owned_snapshot(user_id, thread_id, allow_new=True)
            saved = snapshot.values
            if saved and (
                snapshot.next or saved["status"] in ("running", "awaiting_approval")
                or saved["pending_action"] is not None or saved["approved_action"] is not None
            ):
                raise ValueError("Resolve the active request first; use clarification resume when applicable.")
            if saved and initial_notes is not None:
                raise ValueError("initial_notes is allowed only for a new conversation.")

            policy = saved.get("run_policy", {})
            # שימוש בפונקציית האתחול הקיימת גם לאימות מדיניות מפורשת חדשה.
            initial = create_graph_state(
                user_id, thread_id,
                max_steps=policy.get("max_steps", 25) if max_steps is None else max_steps,
                context_mode=policy.get("context_mode", "reduced") if context_mode is None else context_mode,
            )
            if not saved and initial_notes is not None:
                if (not isinstance(initial_notes, dict) or not is_json_data(initial_notes)
                        or any(not isinstance(key, str) for key in initial_notes)
                        or "current_request" in initial_notes):
                    raise ValueError("initial_notes must contain only general JSON notes.")
                initial["notes"] = redact_secrets(deepcopy(initial_notes))

            candidate = deepcopy(saved) if saved else initial
            candidate["run_policy"] = deepcopy(initial["run_policy"])
            # בדיקת קלט ללא תופעות חיצוניות; העדכון המוחזר אינו מוחל כאן.
            initialize_request(candidate, context)

            if saved:
                graph_input = {}
                if max_steps is not None or context_mode is not None:
                    graph_input["run_policy"] = deepcopy(initial["run_policy"])
            else:
                graph_input = initial
            self._owners[thread_id] = user_id
            result = self._execute(graph_input, self._config(thread_id),
                                        context=replace(context, write_guard=self._write_guard))
            return deepcopy(result)
