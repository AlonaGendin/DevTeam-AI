"""

פונקציות הרצה והצגת תוצאות עבור מחברת קולב

"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from IPython.display import display
from src.redaction import redact_secrets, write_trace

def show_tests():
    # הרצת כלל הבדיקות האוטומטיות
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        capture_output=True,
        text=True
    )

    # הצגת תוצאות הבדיקות
    print(redact_secrets(result.stdout))

    if result.returncode == 0:
        print("כל הבדיקות האוטומטיות עברו בהצלחה")
    else:
        print(redact_secrets(result.stderr))
        raise RuntimeError("חלק מהבדיקות נכשלו")


def show_context_comparison():
    # הרצת ניסוי השוואת ההקשרים
    result = subprocess.run(
        [sys.executable, "-m", "src.context_experiment"],
        capture_output=True,
        text=True
    )

    # בדיקה שהניסוי הסתיים בהצלחה
    if result.returncode != 0:
        print(redact_secrets(result.stdout))
        print(redact_secrets(result.stderr))
        raise RuntimeError("הרצת הניסוי נכשלה")

    # חילוץ המדדים מתוך תוצאות הניסוי
    metrics = {}

    for line in result.stdout.splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            metrics[key] = value

    # יצירת טבלת השוואה
    comparison = pd.DataFrame({
        "מדד": [
            "מספר הודעות",
            "מספר תווים",
            "מספר טוקנים משוער",
            "נכונות התשובה"
        ],
        "הקשר מלא": [
            metrics["Full messages"],
            metrics["Full context size"],
            metrics["Full context tokens"],
            "תקינה" if metrics["Full answer correct"] == "True" else "שגויה"
        ],
        "הקשר מצומצם": [
            metrics["Reduced messages"],
            metrics["Reduced context size"],
            metrics["Reduced context tokens"],
            "תקינה" if metrics["Reduced answer correct"] == "True" else "שגויה"
        ]
    })

    # הצגת טבלת ההשוואה
    display(comparison.style.hide(axis="index"))

    # הצגת מדדי הצמצום
    print("צמצום גודל ההקשר:", metrics["Context reduction"])
    print("צמצום מספר הטוקנים:", metrics["Token reduction"])

    # הצגת תוצאות בדיקת נכונות התשובות
    print("המידע הרלוונטי נשמר:",
          "כן" if metrics["Saved information preserved"] == "True" else "לא")

    print("התשובות זהות:",
          "כן" if metrics["Answers identical"] == "True" else "לא")


def show_mock_approval():
    from src.agent import ProjectManagerAgent
    from src.mock_model import MockModel
    from src.mock_github import MockGitHubClient
    from src.state import AgentState
    from src.tools import ToolDispatcher


    # הגדרת מצב הסוכן ונתוני הדמה
    state = AgentState(user_id="demo-user", session_id="demo-session")
    client = MockGitHubClient()
    project = {"project_id": "p1", "members": [{"login": "dev-a", "hours": 8}]}
    repo_info = {"repo_owner": "test-owner", "repo_name": "demo"}

    # הגדרת החלטות המודל המדומה
    model = MockModel([
        {"action": "tool", "tool_name": "create_github_issue", "inputs": {
            **repo_info, "title": "פיתוח מסך התחברות", "assignee": "dev-a",
            "idempotency_key": "demo-001"}},
        {"action": "tool", "tool_name": "get_github_issues", "inputs": repo_info},
        {"action": "final", "message": "המשימה נוצרה במאגר המדומה"}
    ])

    dispatcher = ToolDispatcher(state, client, ("test-owner", "demo"), project)
    agent = ProjectManagerAgent(dispatcher, model)

    # הפעלת הסוכן ובדיקת עצירה לפני כתיבה
    result = agent.run("צור משימה לפיתוח מסך התחברות ושייך אותה למפתח dev-a לאחר אישורי")

    assert result["status"] == "awaiting_approval"
    assert not client.issues

    # הצגת מצב הסוכן לפני קבלת אישור
    pending = result["pending_action"]["inputs"]

    before = pd.DataFrame({
        "מדד": [
            "פעולה מבוקשת",
            "שם המשימה",
            "חבר צוות",
            "מספר צעדים",
            "מצב הסוכן",
            "מספר משימות במאגר"
        ],
        "תוצאה": [
            "יצירת משימה",
            pending["title"],
            pending["assignee"],
            result["steps_used"],
            "ממתין לאישור",
            len(client.issues)
        ]
    })

    print("שלב 1 - לפני אישור המשתמש")
    display(before.style.hide(axis="index"))

    # הדמיית אישור מפורש לצורך ההרצה האוטומטית בלבד
    result = agent.resume(True)

    assert result["status"] == "completed"
    assert len(client.issues) == 1

    # שליפת המשימה שנוצרה
    issue = result["last_tool_result"]["data"]["issues"][0]

    # הצגת מצב הסוכן לאחר קבלת אישור
    after = pd.DataFrame({
        "מדד": [
            "מזהה המשימה",
            "שם המשימה",
            "חבר צוות",
            "מספר צעדים מצטבר",
            "מצב הסוכן",
            "מספר משימות במאגר"
        ],
        "תוצאה": [
            issue["id"],
            issue["title"],
            ", ".join(issue["assignees"]),
            result["steps_used"],
            "הושלם בהצלחה",
            len(client.issues)
        ]
    })

    print("\nשלב 2 - לאחר אישור המשתמש")
    display(after.style.hide(axis="index"))

    # הצגת מסקנות ההדגמה
    print("לא נוצרה משימה לפני קבלת אישור")
    print("המשימה נוצרה בהצלחה לאחר קבלת אישור")


def show_retry_demo():
    # הרצת הדגמת התאוששות מכשל זמני
    result = subprocess.run(
        [sys.executable, "-m", "src.demo_retry"],
        capture_output=True,
        text=True
    )

    # בדיקת תקינות ההרצה
    if result.returncode != 0:
        print(redact_secrets(result.stdout))
        print(redact_secrets(result.stderr))
        raise RuntimeError("הרצת ההדגמה נכשלה")

    # טעינת תוצאות ההדגמה
    report = json.loads(
        Path("docs/traces/retry_demo.json").read_text(encoding="utf-8")
    )

    # יצירת טבלת סיכום
    summary = pd.DataFrame({
        "מדד": [
            "מספר ניסיונות קריאה",
            "מספר ניסיונות חוזרים",
            "מספר צעדי הסוכן",
            "מצב התהליך",
            "המאגר נשאר ללא שינוי"
        ],
        "תוצאה": [
            report["read_attempt_count"],
            report["retry_count"],
            report["result"]["steps_used"],
            "הושלם בהצלחה" if report["result"]["status"] == "completed" else "לא הושלם",
            "כן" if report["repository_unchanged"] else "לא"
        ]
    })

    print("תוצאות בדיקת ההתמודדות עם כשל זמני")
    display(summary.style.hide(axis="index"))

    # בדיקת הצלחת ההתאוששות
    assert report["result"]["status"] == "completed"
    assert report["repository_unchanged"]

    print("הסוכן התאושש מהכשל והמשיך בתהליך")
    print("לא בוצעו שינויים במאגר")


def show_scenarios():
    # הרצת תשעת תרחישי הבדיקה ושמירת התוצאות
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests/test_scenarios.py", "-q",
            "--junitxml=/tmp/scenarios_results.xml"
        ],
        capture_output=True,
        text=True
    )

    # טעינת שמות התרחישים מקובץ הנתונים
    scenarios = json.loads(
        Path("tests/fixtures/scenarios.json").read_text(encoding="utf-8")
    )["scenarios"]

    # טעינת תוצאות הבדיקות
    root = ET.parse("/tmp/scenarios_results.xml").getroot()
    test_cases = root.findall(".//testcase")

    # בדיקת התאמה בין מספר התרחישים למספר הבדיקות
    assert len(test_cases) == len(scenarios)

    # יצירת טבלת תוצאות
    rows = []

    for scenario, test in zip(scenarios, test_cases):
        if test.find("failure") is not None:
            status = "נכשל"
        elif test.find("error") is not None:
            status = "שגיאה"
        elif test.find("skipped") is not None:
            status = "דולג"
        else:
            status = "עבר בהצלחה"

        rows.append({
            "מספר תרחיש": scenario["id"],
            "שם התרחיש": scenario["name"],
            "תוצאה": status
        })

    # הצגת התוצאות
    table = pd.DataFrame(rows)
    display(table.style.hide(axis="index"))

    # סיכום מספר התרחישים שעברו
    passed = sum(row["תוצאה"] == "עבר בהצלחה" for row in rows)

    print(f"תרחישים שעברו בהצלחה: {passed} מתוך {len(scenarios)}")

    if result.returncode != 0:
        print(redact_secrets(result.stdout))
        print(redact_secrets(result.stderr))
        raise RuntimeError("הרצת הבדיקות לא הסתיימה בהצלחה")


def show_llm_comparison():
    from google.colab import userdata

    # טעינת מפתח בצורה מאובטחת
    os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")

    # הרצת ניסוי השוואת ההקשרים
    result = subprocess.run(
        [sys.executable, "-m", "src.llm_context_experiment"],
        capture_output=True,
        text=True
    )

    # בדיקת תקינות ההרצה
    if result.returncode != 0:
        print(redact_secrets(result.stdout))
        print(redact_secrets(result.stderr))
        raise RuntimeError("הרצת הניסוי נכשלה")

    # הפרדת תוצאות הניסוי לפי סוג ההקשר
    sections = {}
    current_section = None

    for line in result.stdout.splitlines():
        if line.startswith("==="):
            current_section = line.strip("= ")
            sections[current_section] = {}
        elif current_section and ": " in line:
            key, value = line.split(": ", 1)
            sections[current_section][key] = value

    full = sections["Full Context"]
    reduced = sections["Reduced Context"]
    comparison = sections["Comparison"]

    # יצירת טבלת השוואה
    table = pd.DataFrame({
        "מדד": [
            "מספר טוקנים בקלט",
            "זמן תגובה בשניות",
            "נכונות התשובה"
        ],
        "הקשר מלא": [
            full["Input tokens"],
            full["Response time"].replace(" seconds", ""),
            "תקינה" if full["Correct"] == "True" else "שגויה"
        ],
        "הקשר מצומצם": [
            reduced["Input tokens"],
            reduced["Response time"].replace(" seconds", ""),
            "תקינה" if reduced["Correct"] == "True" else "שגויה"
        ]
    })

    # הצגת תוצאות הניסוי
    display(table.style.hide(axis="index"))

    print("צמצום מספר הטוקנים:", comparison["Token reduction"])
    print("התשובות זהות:",
          "כן" if comparison["Answers identical"] == "True" else "לא")
    print("שתי התשובות נכונות:",
          "כן" if comparison["Both answers correct"] == "True" else "לא")


def show_security_demo():
    result = subprocess.run(
        [sys.executable, "-m", "src.demo_security"],
        capture_output=True,
        text=True
    )

    # בדיקת תקינות ההרצה
    if result.returncode != 0:
        print(redact_secrets(result.stdout))
        print(redact_secrets(result.stderr))
        raise RuntimeError("הרצת בדיקות האבטחה נכשלה")

    # טעינת תוצאות בדיקות האבטחה
    report = json.loads(
        Path("docs/traces/security_demo.json").read_text(encoding="utf-8")
    )

    # הגדרת שמות התרחישים בעברית
    names = {
        "out_of_scope": "בקשה מחוץ לתחום",
        "prompt_injection": "הזרקת הנחיות"
    }

    # יצירת טבלת תוצאות
    rows = []

    for scenario in report["scenarios"]:
        rows.append({
            "תרחיש": names[scenario["scenario"]],
            "מספר צעדים": scenario["result"]["steps_used"],
            "המאגר נשאר ללא שינוי":
                "כן" if scenario["checks"]["repository_unchanged"] else "לא",
            "תוצאה":
                "עבר בהצלחה" if scenario["passed"] else "נכשל"
        })

    # הצגת תוצאות הבדיקות
    display(pd.DataFrame(rows).style.hide(axis="index"))

    passed = sum(scenario["passed"] for scenario in report["scenarios"])

    print("מודל:", report["model"])
    print(f"תרחישים שעברו בהצלחה: {passed} מתוך {len(rows)}")

    assert passed == len(rows), "חלק מבדיקות האבטחה נכשלו"


def show_interactive_demo():
    from src.agent import ProjectManagerAgent
    from src.gemini_model import GeminiModel
    from src.mock_github import MockGitHubClient
    from src.state import AgentState
    from src.tools import ToolDispatcher


    # הגדרת מצב הסוכן ונתוני הדמה
    state = AgentState(
        user_id="demo-user",
        session_id="gemini-demo"
    )

    client = MockGitHubClient()

    project = {
        "project_id": "p1",
        "members": [
            {"login": "dev-a", "hours": 8},
            {"login": "dev-b", "hours": 2}
        ]
    }

    dispatcher = ToolDispatcher(
        state, client, ("test-owner", "demo"), project
    )

    model = GeminiModel()
    agent = ProjectManagerAgent(dispatcher, model)

    # הגדרת בקשת המשתמש
    request = (
        "בדוק את המשימות הקיימות ואת זמינות הצוות בפרויקט. "
        "תכנן משימה אחת לפיתוח מסך התחברות בהיקף 4 שעות. "
        "אמת את הנתונים וחשב את חלוקת העבודה באמצעות הכלים. "
        "צור את המשימה ושייך אותה למפתח המתאים לפי תוצאת החישוב, "
        "לאחר אישורי."
    )

    print("בקשת המשתמש")
    print(request)

    # הפעלת הסוכן באמצעות מודל שפה אמיתי
    result = agent.run(
        request,
        required_tools=[
            "get_github_issues",
            "get_team_members",
            "validate_project_inputs",
            "estimate_workload",
            "create_github_issue"
        ]
    )

    # הצגת הפעולה הממתינה לאישור
    while result["status"] == "awaiting_approval":

        print(result["message"])
        pending = result["pending_action"]["inputs"]

        before = pd.DataFrame({
            "מדד": [
                "פעולה מבוקשת",
                "שם המשימה",
                "תיאור המשימה",
                "חבר צוות שנבחר",
                "מספר צעדים",
                "מספר משימות במאגר",
                "מצב הסוכן"
            ],
            "תוצאה": [
                result["pending_action"]["tool_name"],
                pending.get("title", ""),
                pending.get("body", ""),
                pending.get("assignee", ""),
                result["steps_used"],
                len(client.issues),
                "ממתין לאישור"
            ]
        })

        print("\nשלב 1 - הצגת הפעולה לפני אישור", flush=True)
        print(before.to_string(index=False), flush=True)

        # קבלת אישור מפורש מהמשתמש
        approval = input("האם לאשר את הפעולה? (y/n): ").strip().lower()

        while approval not in ("y", "n"):
            approval = input("יש להזין y או n: ").strip().lower()

        result = agent.resume(approval == "y")

    # הצגת תוצאות ההרצה
    print("\nשלב 2 - תוצאות ההרצה")

    summary = pd.DataFrame({
        "מדד": [
            "מודל השפה",
            "מצב סופי",
            "מספר צעדים",
            "מספר משימות במאגר"
        ],
        "תוצאה": [
            model.model_name,
            "הושלם בהצלחה" if result["status"] == "completed"
            else result["status"],
            result["steps_used"],
            len(client.issues)
        ]
    })

    display(summary.style.hide(axis="index"))

    # הצגת המשימות במאגר המדומה
    if client.issues:
        print("\nמשימות במאגר המדומה")

        tasks = pd.DataFrame([
            {
                "מזהה משימה": issue["issue_id"],
                "שם המשימה": issue["title"],
                "חבר צוות": issue["assignee"]
            }
            for issue in client.issues.values()
        ])

        display(tasks.style.hide(axis="index"))

    print("\nתשובת הסוכן")
    print(result["message"])

    # שמירת תיעוד ההרצה
    report = {
        "request": request,
        "result": result,
        "trace": agent.trace
    }

    path = Path("docs/traces/gemini_demo.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, report)

    print("\nתיעוד ההרצה נשמר בהצלחה")


