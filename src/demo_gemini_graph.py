"""

הדגמה אופציונלית של הגרף עם מתאם גמנאי ומאגר מדומה
המפתח מתקבל במפורש מהמחברת ואינו נכלל במצב או בתוצאות
הרצה נעצרת להבהרה או לאישור בלי לקבל החלטה בשם המשתמש

"""

from dataclasses import dataclass

from src.gemini_model import GeminiModel
from src.graph_checkpoint import CheckpointedAgent
from src.graph_nodes import GraphContext, GraphRequest
from src.mock_github import MockGitHubClient


USER_ID = "demo-user"
THREAD_ID = "gemini-graph-demo"
REQUIRED_TOOLS = (
    "get_github_issues", "get_team_members", "validate_project_inputs",
    "estimate_workload", "create_github_issue",
)
REQUEST = (
    "בדוק את המשימות הקיימות במאגר המורשה ואת זמינות הצוות בפרויקט "
    "תכנן משימה חדשה בשם מסך התחברות בהיקף ארבע שעות שהוגדר לצורך ההדגמה "
    "למשימה החדשה השתמש במזהה המשימה הקצר הבא לצורך אימות ותכנון\n"
    '{"task_id": "login"}\n'
    "השתמש באותו מזהה משימה בשני הכלים\n"
    "validate_project_inputs\n"
    "estimate_workload\n"
    "אמת את הנתונים וחשב חלוקת עבודה באמצעות הכלים "
    "בקש יצירת המשימה ושייך אותה לפי תוצאת החישוב "
    "מזהה מניעת הכפילויות נפרד ממזהה המשימה ויש להעביר אותו רק בפעולת היצירה\n"
    "create_github_issue\n"
    "בשדה הבא\n"
    '{"idempotency_key": "gemini-graph-login-001"}\n'
    "אין להשתמש במזהה מניעת הכפילויות בתור מזהה המשימה בכלי האימות או חישוב העומס "
    "המערכת תעצור לקבלת אישור אנושי לפני הכתיבה למאגר המדומה"
)


@dataclass(repr=False)
class GeminiGraphDemo:
    """

    מחזיק את תלויות ההדגמה בלבד כאשר מצב השיחה נשמר אצל הסוכן
    התלויות אינן מוצגות אוטומטית כדי שלא להציג פרטי לקוח של המודל

    """

    agent: CheckpointedAgent
    context: GraphContext

    def get_state(self):
        """

        מחזיר את המצב השמור דרך ממשק בדיקת הבעלות הקיים

        """
        return self.agent.get_state(user_id=USER_ID, thread_id=THREAD_ID)

    def resume(self, reply):
        """

        מחדש עצירת הבהרה בלבד ללא אתחול השיחה או התקציב

        """
        return self.agent.resume(user_id=USER_ID, thread_id=THREAD_ID,
                                 reply=reply, context=self.context)

    def resume_approval(self, *, approval_id, action, approved):
        """

        מעביר החלטה אנושית מפורשת עם המזהה והפעולה שהוצגו למשתמש
        אימות ההחלטה והרשאות הכתיבה מתבצעים במנגנונים הקיימים

        """
        return self.agent.resume_approval(
            user_id=USER_ID, thread_id=THREAD_ID, context=self.context,
            approval_id=approval_id, action=action, approved=approved,
        )


def start_gemini_graph_demo(*, api_key=None, model_client=None, max_steps=18):
    """

    מפעיל את הגרף עם המתאם הקיים ומחזיר שיחה שניתן להמשיך במפורש
    לקוח מודל מוזרק מיועד לבדיקות ללא רשת ואינו לקוח המאגר
    בהפעלה אמיתית נדרש מפתח מפורש ואין טעינה מקובץ או ממשתנה סביבה

    """
    if model_client is None and (not isinstance(api_key, str) or not api_key.strip()):
        raise ValueError("יש לספק מפתח מפורש מתוך הסודות של קולאב")
    context = GraphContext(
        request=GraphRequest(REQUEST, REQUIRED_TOOLS),
        model=GeminiModel(api_key=api_key, client=model_client),
        client=MockGitHubClient(), allowed_repo=("test-owner", "demo"),
        project={"project_id": "p1", "members": [
            {"login": "dev-a", "hours": 8}, {"login": "dev-b", "hours": 2},
        ]},
    )
    demo = GeminiGraphDemo(CheckpointedAgent(), context)
    demo.agent.run_request(user_id=USER_ID, thread_id=THREAD_ID, context=context,
                           max_steps=max_steps)
    return demo
