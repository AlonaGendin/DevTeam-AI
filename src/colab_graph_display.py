"""

הצגת ארכיטקטורת הגרף ותוצאות ההדגמות במחברת קולאב
ההרצות והאימות נשארים בקוד ההדגמה והתצוגה משתמשת בתצפיות שהתקבלו ממנו

"""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from IPython.display import Code, Image, display

from src.redaction import redact_secrets


SCENARIO_NAMES = {
    "success": "הצלחה", "missing_information": "מידע חסר והבהרה",
    "transient_failure": "כשל זמני והתאוששות", "step_limit": "מיצוי תקציב",
    "human_approval": "אישור אנושי וכתיבה מדומה",
}
STATUS_NAMES = {
    "idle": "טרם התחיל", "running": "פעיל", "completed": "הושלם",
    "needs_clarification": "ממתין להבהרה", "awaiting_approval": "ממתין לאישור",
    "step_limit": "התקציב מוצה", "tool_error": "כשל כלי",
    "model_error": "כשל מודל", "approval_rejected": "האישור נדחה", "incomplete": "לא הושלם",
}
OPERATION_NAMES = {"run_request": "בקשה חדשה", "resume": "חידוש הבהרה",
                   "resume_approval": "חידוש החלטת אישור"}


def _table(rows):
    """

    מציג טבלה מסוננת עם גלישת טקסט בלי לשנות את נתוני ההרצה

    """
    if rows:
        display(pd.DataFrame(redact_secrets(rows)).style.hide(axis="index").set_properties(
            **{"white-space": "pre-wrap", "max-width": "520px", "text-align": "right"}))


def _text(value):
    """

    מציג מבנה נתונים קצר כטקסט קריא בלי להמיר ערכים חסרים לתוצאות

    """
    if value is None:
        return "ללא"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def show_conversation_isolation_demo():
    """

    מריץ הדגמת בידוד ומציג מצב תקציב ותוכן לכל שיחה לצד תוצאות האימות
    ההדגמה משתמשת במודל מדומה ואינה שומרת או מחליפה קובצי עקבות

    """
    from src.demo_conversation_isolation import run_conversation_isolation_demo

    report = run_conversation_isolation_demo()
    rows = []
    for item in report["snapshots"]:
        state = item["state"]
        maximum = state["run_policy"]["max_steps"]
        rows.append({
            "שלב": item["stage"], "מזהה שיחה": item["thread_id"],
            "מזהה נקודת שמירה": item["checkpoint"]["config"]["configurable"]["checkpoint_id"],
            "מצב": STATUS_NAMES.get(state["status"], state["status"]),
            "תקרת צעדים": maximum, "צעדים שנוצלו": state["steps_used"],
            "צעדים שנותרו": maximum - state["steps_used"],
            "הודעות": _text(state["messages"]), "פתקים": _text(state["notes"]),
            "תוצאת כלי": _text(state["last_tool_result"]),
        })
    _table(rows)
    _table([{"אימות": item["אימות"], "תוצאה": "עבר" if item["עבר"] else "נכשל"}
            for item in report["checks"]])
    return report


def show_gemini_graph_demo(demo):
    """

    מציג תצפיות מהגרף עם מודל גמנאי בלי להציג את הלקוח או המפתח
    מחזיר עותק של בקשת האישור המוצגת לצורך החלטה אנושית נפרדת
    אין כתיבה לקובצי עקבות ואין אישור אוטומטי של פעולות

    """
    from src.demo_gemini_graph import USER_ID, THREAD_ID

    state = demo.get_state()
    maximum = state["run_policy"]["max_steps"]
    _table([{
        "מזהה שיחה": state["session_id"], "מודל": demo.context.model.model_name,
        "מאגר": "מדומה", "מצב": STATUS_NAMES.get(state["status"], state["status"]),
        "צעדים שנוצלו": state["steps_used"], "תקרת צעדים": maximum,
        "צעדים שנותרו": maximum - state["steps_used"],
        "תשובה או שאלת הבהרה": state["final_message"],
        "פתקים ותוצאות כלים": _text(state["notes"]),
    }])
    _table([{"תפקיד": {"user": "משתמש", "assistant": "סוכן", "tool": "כלי"}[item["role"]],
             "הודעה": item["content"]} for item in state["messages"]])
    _table([{"צומת": item["node"], "צעד": item["step"], "אירוע": _text(item)}
            for item in state["trace"]])
    if state["status"] == "awaiting_approval":
        checkpoint = demo.agent.get_checkpoints(user_id=USER_ID, thread_id=THREAD_ID)[0]
        pending = checkpoint["interrupts"][0]["value"]
        _table([{"מזהה אישור": pending["approval_id"], "פעולה לאישור": _text(pending["action"])}])
        print("הגרף ממתין להחלטה אנושית על הפעולה המוצגת ולא בוצעה הכתיבה המבוקשת")
        return pending
    if state["status"] == "needs_clarification":
        print("הגרף ממתין לתשובת הבהרה בתא ההמשך")
    return None


def show_graph_diagram():
    """

    מפיק את מקור התרשים ומציג תמונה שמורה כאשר חתימת המקור תואמת
    אחרת נעשה ניסיון לצייר את הגרף הנוכחי בלי להחליף תוצאות שמורות
    אם שירות הציור אינו זמין מוצג מקור התרשים עם הודעה מפורשת

    """
    from src.export_graph import DOCS_DIR, DESCRIPTIONS, export_graph

    topology_path = DOCS_DIR / "agent_graph_topology.json"
    image_path = DOCS_DIR / "agent_graph.png"
    source_hash = hashlib.sha256(Path(__file__).with_name("graph.py").read_bytes()).hexdigest()
    stored = json.loads(topology_path.read_text(encoding="utf-8")) if topology_path.exists() else {}
    matching_saved_image = image_path.exists() and stored.get("graph_source_sha256") == source_hash
    with TemporaryDirectory(prefix="devteam-graph-preview-") as directory:
        paths = export_graph(directory)
        topology = json.loads(paths["topology"].read_text(encoding="utf-8"))
        mermaid = paths["mermaid"].read_text(encoding="utf-8")
    if matching_saved_image:
        print("תרשים שמור מהמאגר עם חתימת מקור התואמת לקובץ בניית הגרף הנוכחי")
        display(Image(filename=str(image_path)))
    else:
        try:
            from langgraph.checkpoint.memory import InMemorySaver
            from src.graph import build_graph

            image = build_graph(checkpointer=InMemorySaver()).get_graph().draw_mermaid_png()
        except Exception as error:
            print("לא התקבלה תמונה משירות הציור ומוצג מקור התרשים שהופק מהגרף")
            print("סוג השגיאה", type(error).__name__)
            display(Code(mermaid))
        else:
            display(Image(image))
    _table([{"צומת": name, "תפקיד": DESCRIPTIONS[name]} for name in topology["nodes"]])
    print("מספר צמתים", len(topology["nodes"]))
    print("מספר קשתות", len(topology["edges"]))


def run_graph_demos():
    """

    מריץ את חמש ההדגמות באמצעות המימוש הקיים ושומר את העקבות שהתקבלו

    """
    from src.demo_graph import run_all_demos

    return run_all_demos()


def show_graph_summary(reports):
    """

    מאמת ומציג סיכום של ההרצות שהתקבלו בפועל בלי לקבע מספרי תוצאות

    """
    from src.demo_graph import OUTPUT_DIR, SCENARIOS, validate_report

    rows = []
    for name in SCENARIOS:
        report = reports[name]
        validate_report(report)
        rows.append({
            "מסלול": SCENARIO_NAMES[name], "מצב סופי": STATUS_NAMES.get(report["final_status"], report["final_status"]),
            "צעדים שנוצלו": report["budget"]["steps_used"], "תקציב": report["budget"]["max_steps"],
            "ניסיונות קריאה": len(report["read_attempts"]), "ניסיונות כתיבה": len(report["write_attempts"]),
            "נקודות שמירה": len(report["checkpoints"]),
        })
    _table(rows)
    print("תיקיית העקבות", OUTPUT_DIR)


def show_graph_scenario(report):
    """

    מציג שלבים צמתים החלטות וכלים מתוך דוח ההרצה המסוים
    כשל זמני מוצג גם ברמת ניסיונות הלקוח כדי להבחין בינו לבין תוצאת הכלי

    """
    from src.demo_graph import validate_report

    validate_report(report)
    print(SCENARIO_NAMES[report["scenario"]])
    print("שלבי ההרצה")
    _table([{
        "שלב": index + 1, "פעולה": OPERATION_NAMES[phase["operation"]], "מזהה שיחה": phase["thread_id"],
        "מצב בסיום השלב": STATUS_NAMES.get(phase["after"]["status"], phase["after"]["status"]),
        "צעדים מצטברים": phase["after"]["steps_used"],
        "מטען עצירה": _text([item["value"] for item in phase["checkpoint"]["interrupts"]]),
    } for index, phase in enumerate(report["phases"])])
    print("סדר הצמתים")
    _table([{"סדר": index + 1, "שלב": item["phase"] + 1, "צומת": item["node"],
             "תוצאה": "נעצר לקבלת קלט" if item["outcome"] == "interrupted" else "הסתיים"}
            for index, item in enumerate(report["node_executions"])])
    print("החלטות המודל המדומה")
    _table([{"צעד": event["step"], "החלטה": event["decision"]["action"],
             "כלי": event["decision"].get("tool_name", "ללא"),
             "קלט או הודעה": _text(event["decision"].get("inputs", event["decision"].get("message")))}
            for event in report["model_decisions"]])
    print("קריאות כלים ותוצאות")
    _table([{"צעד": event["step"], "אירוע": "קריאה" if event["event"] == "tool_call" else "תוצאה",
             "כלי": event["tool_name"], "נתונים": _text(event.get("inputs", event.get("result")))}
            for event in report["trace"] if event["event"] in ("tool_call", "tool_result")])
    if report["read_attempts"]:
        print("ניסיונות קריאה בפועל בלקוח המדומה")
        _table([{"ניסיון": item["attempt"], "מגבלת זמן בשניות": item["timeout_seconds"],
                 "תוצאה": "נכשל" if item["status"] == "error" else "התקבלה תשובה",
                 "סוג שגיאה": item.get("error_type", "ללא"),
                 "כשל שניתן לנסות שוב": item.get("retryable", "לא נדרש")}
                for item in report["read_attempts"]])
    if report["write_attempts"]:
        print("ניסיונות כתיבה בפועל בלקוח המדומה")
        _table([{"פעולה": item["method"], "מצב": item["status"],
                 "קלט": _text(item["inputs"]), "תשובה": _text(item.get("response"))}
                for item in report["write_attempts"]])
        print("המאגר המדומה לאחר ההרצה")
        _table([{"מזהה משימה": item["issue_number"], "נתונים": _text(item["data"])}
                for item in report["repository_after"]])


def show_graph_checkpoints(reports):
    """

    מציג נקודות שמירה ואת גבול העצירה והחידוש של מסלולי ההבהרה והאישור
    הנתונים מגיעים מהתמונות השמורות ולא מהרצה נוספת של הסוכן

    """
    from src.demo_graph import validate_report

    for name in ("missing_information", "human_approval"):
        report = reports[name]
        validate_report(report)
        print(SCENARIO_NAMES[name])
        rows = []
        for checkpoint in report["checkpoints"]:
            state = checkpoint["values"]
            note = state.get("notes", {}).get("current_request", {})
            metadata = checkpoint.get("metadata") or {}
            rows.append({
                "מספר שמירה": metadata.get("step", "לא זמין"),
                "צעדי סוכן": state.get("steps_used", "טרם אותחל"),
                "מצב": STATUS_NAMES.get(state.get("status"), state.get("status", "טרם אותחל")),
                "מספר הודעות": len(state.get("messages", [])),
                "כלים שנשמרו": ", ".join(note.get("latest_tool_results", {})),
                "כתיבות שהושלמו": len(note.get("completed_writes", [])),
                "המשך": ", ".join(checkpoint["next"]), "עצירות": len(checkpoint["interrupts"]),
            })
        _table(rows)
        first, resumed = report["phases"]
        _table([{"נקודת השוואה": label, "מזהה שיחה": state["session_id"],
                 "צעדים שנוצלו": state["steps_used"], "תקציב": state["run_policy"]["max_steps"],
                 "מספר הודעות": len(state["messages"]),
                 "פתקים": ", ".join(state["notes"])}
                for label, state in (("בסיום שלב העצירה", first["after"]),
                                     ("לפני החידוש", resumed["before"]),
                                     ("לאחר החידוש", resumed["after"]))])
