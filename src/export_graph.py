"""

הפקת תרשים מתוך אובייקט הגרף המלא בלי להפעיל מודל או כלים
במהלך הפיתוח הופק התרשים בקולאב בעקבות חסימת רכיב בסביבת הפיתוח המקומית באותה עת
הקבצים נוצרים מפלט הספרייה בלבד ואין כאן תרשים שהוכן ידנית

"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from langchain_core.runnables.graph import CurveStyle
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import build_graph


DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
DESCRIPTIONS = {
    "__start__": "תחילת ההרצה",
    "initialize_request": "אתחול בקשה חדשה ושימור ההיסטוריה והפתקים הכלליים",
    "check_budget": "בדיקת תקציב הפעולות",
    "call_model": "בניית הקשר וקבלת החלטה מאומתת מהמודל",
    "execute_tool": "הפעלת הנתב הקיים או בקשת אישור לכתיבה",
    "prepare_clarification": "שמירת שאלת ההבהרה לפני העצירה",
    "ask_user": "עצירה לקבלת תשובה אנושית וחידוש באותה שיחה",
    "prepare_approval": "שמירת מזהה אישור והפעולה המדויקת",
    "await_approval": "עצירה לקבלת החלטת אישור או דחייה מפורשת",
    "prepare_write": "בדיקת האישור וצריכת צעד לפני נקודת השמירה",
    "execute_write": "ניסיון כתיבה מורשה עם אימות חוזר והגבלת ניסיונות",
    "finalize": "בדיקת השלמה וסיום מבוקר",
    "__end__": "סיום ההרצה",
}


def export_graph(output_dir=None):
    """

    בונה את הגרף עם שמירת מצב ומפיק ממנו את התרשים ואת תיאור המבנה
    נבדקת נוכחות מסלולי העצירה והכתיבה לפני שמירת הפלט
    סידור הצמתים והקשתות בתרשים נקבע בידי הספרייה ואינו נכתב ידנית

    """
    compiled = build_graph(checkpointer=InMemorySaver())
    drawable = compiled.get_graph()
    edges = [{"source": edge.source, "target": edge.target,
              "label": edge.data, "conditional": edge.conditional} for edge in drawable.edges]
    if set(drawable.nodes) != set(DESCRIPTIONS):
        raise ValueError("The diagram node descriptions must match the current full graph.")
    critical = {
        ("call_model", "prepare_clarification"), ("prepare_clarification", "ask_user"),
        ("ask_user", "check_budget"), ("execute_tool", "prepare_approval"),
        ("prepare_approval", "await_approval"), ("await_approval", "prepare_write"),
        ("await_approval", "finalize"), ("prepare_write", "execute_write"),
        ("execute_write", "check_budget"), ("execute_write", "finalize"),
    }
    if not critical.issubset({(edge["source"], edge["target"]) for edge in edges}):
        raise ValueError("The full clarification and approval paths are missing.")
    if not any(edge["conditional"] for edge in edges):
        raise ValueError("The diagram is missing conditional edges.")
    mermaid = drawable.draw_mermaid(
        with_styles=True, curve_style=CurveStyle.LINEAR,
        frontmatter_config={"config": {
            "theme": "neutral", "flowchart": {"nodeSpacing": 35, "rankSpacing": 60},
        }},
    )
    if not all(name in mermaid for name in drawable.nodes):
        raise ValueError("The exported diagram does not contain every graph node.")
    source_path = Path(__file__).with_name("graph.py")
    topology = {
        "graph_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "versions": {"langgraph": version("langgraph"), "langchain-core": version("langchain-core")},
        "nodes": sorted(drawable.nodes), "edges": edges,
    }
    rows = ["| צומת | תפקיד |", "|---|---|"]
    rows.extend(f"| `{name}` | {DESCRIPTIONS[name]} |" for name in drawable.nodes)
    markdown = (
        "# תרשים גרף הסוכן\n\n"
        "התרשים הופק מאובייקט הגרף עם שמירת מצב ולא מהעתקה ידנית של הקשתות\n\n"
        "```mermaid\n" + mermaid.rstrip() + "\n```\n\n"
        + "\n".join(rows) + "\n\n"
        + "תוויות הקשתות המותנות נשמרות כפי שהן במפות הניתוב בקוד\n\n"
        + "עצירה וקבלת תשובה אינן קשת חיצונית נוספת אלא עצירה בתוך הצומת וחידושו\n\n"
        + "תרשים זה מציג את כל המסלולים האפשריים ואינו עקבה של בקשה מסוימת\n"
    )
    directory = Path(output_dir) if output_dir is not None else DOCS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "mermaid": directory / "agent_graph.mmd",
        "document": directory / "agent_graph.md",
        "topology": directory / "agent_graph_topology.json",
    }
    paths["mermaid"].write_text(mermaid.rstrip() + "\n", encoding="utf-8")
    paths["document"].write_text(markdown, encoding="utf-8")
    paths["topology"].write_text(json.dumps(topology, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths


def main():
    """

    מפיק את התרשים ומציג רק נתיבי קבצים שנוצרו בפועל

    """
    for path in export_graph().values():
        print(path)


if __name__ == "__main__":
    main()
