# תרשים גרף הסוכן

התרשים הופק מאובייקט הגרף עם שמירת מצב ולא מהעתקה ידנית של הקשתות

```mermaid
---
config:
  flowchart:
    curve: linear
    nodeSpacing: 35
    rankSpacing: 60
  theme: neutral
---
graph TD;
	__start__([<p>__start__</p>]):::first
	initialize_request(initialize_request)
	check_budget(check_budget)
	call_model(call_model)
	execute_tool(execute_tool)
	finalize(finalize)
	prepare_clarification(prepare_clarification)
	ask_user(ask_user)
	prepare_approval(prepare_approval)
	await_approval(await_approval)
	prepare_write(prepare_write)
	execute_write(execute_write)
	__end__([<p>__end__</p>]):::last
	__start__ --> initialize_request;
	ask_user --> check_budget;
	await_approval -. &nbsp;finish&nbsp; .-> finalize;
	await_approval -. &nbsp;write&nbsp; .-> prepare_write;
	call_model -. &nbsp;tool&nbsp; .-> execute_tool;
	call_model -. &nbsp;finish&nbsp; .-> finalize;
	call_model -. &nbsp;clarify&nbsp; .-> prepare_clarification;
	check_budget -. &nbsp;continue&nbsp; .-> call_model;
	check_budget -. &nbsp;finish&nbsp; .-> finalize;
	execute_tool -. &nbsp;continue&nbsp; .-> check_budget;
	execute_tool -. &nbsp;finish&nbsp; .-> finalize;
	execute_tool -. &nbsp;approval&nbsp; .-> prepare_approval;
	execute_write -. &nbsp;continue&nbsp; .-> check_budget;
	execute_write -. &nbsp;finish&nbsp; .-> finalize;
	initialize_request -. &nbsp;continue&nbsp; .-> check_budget;
	initialize_request -. &nbsp;finish&nbsp; .-> finalize;
	prepare_approval --> await_approval;
	prepare_clarification --> ask_user;
	prepare_write -. &nbsp;continue&nbsp; .-> execute_write;
	prepare_write -. &nbsp;finish&nbsp; .-> finalize;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| צומת | תפקיד |
|---|---|
| `__start__` | תחילת ההרצה |
| `initialize_request` | אתחול בקשה חדשה ושימור ההיסטוריה והפתקים הכלליים |
| `check_budget` | בדיקת תקציב הפעולות |
| `call_model` | בניית הקשר וקבלת החלטה מאומתת מהמודל |
| `execute_tool` | הפעלת הנתב הקיים או בקשת אישור לכתיבה |
| `finalize` | בדיקת השלמה וסיום מבוקר |
| `prepare_clarification` | שמירת שאלת ההבהרה לפני העצירה |
| `ask_user` | עצירה לקבלת תשובה אנושית וחידוש באותה שיחה |
| `prepare_approval` | שמירת מזהה אישור והפעולה המדויקת |
| `await_approval` | עצירה לקבלת החלטת אישור או דחייה מפורשת |
| `prepare_write` | בדיקת האישור וצריכת צעד לפני נקודת השמירה |
| `execute_write` | ניסיון כתיבה מורשה עם אימות חוזר והגבלת ניסיונות |
| `__end__` | סיום ההרצה |

תוויות הקשתות המותנות נשמרות כפי שהן במפות הניתוב בקוד

עצירה וקבלת תשובה אינן קשת חיצונית נוספת אלא עצירה בתוך הצומת וחידושו

תרשים זה מציג את כל המסלולים האפשריים ואינו עקבה של בקשה מסוימת
