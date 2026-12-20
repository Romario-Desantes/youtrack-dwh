# Перевірки якості даних (Data Quality). Кожна перевірка - це SQL-запит,
# який рахує "погані" рядки. Результати пишуться в meta.dq_results, щоб
# було видно історію запусків. Ідея та сама, що в Great Expectations
# (очікування до даних), але без важкої бібліотеки: правил небагато.
from datetime import datetime, timezone

from etl import db

# (назва, що перевіряє, SQL кількості поганих рядків, SQL усіх рядків,
#  поріг частки поганих: до warn - pass, до fail - warn, більше - fail)
CHECKS = [
    ("unique_issue", "задача в silver не повторюється",
     "SELECT count(*) - count(DISTINCT issue_id) FROM silver.issues",
     "SELECT count(*) FROM silver.issues", 0, 0),
    ("bronze_silver_reconcile", "усі задачі з bronze дійшли до silver",
     "SELECT (SELECT count(DISTINCT issue_id) FROM bronze.issues_raw) - (SELECT count(*) FROM silver.issues)",
     "SELECT count(DISTINCT issue_id) FROM bronze.issues_raw", 0, 0),
    ("not_null_keys", "є проєкт, тип, стан і дата створення",
     "SELECT count(*) FROM silver.issues WHERE project IS NULL OR created_at IS NULL "
     "OR issue_type = 'Unknown' OR state = 'Unknown'",
     "SELECT count(*) FROM silver.issues", 0, 0.001),
    ("resolved_after_created", "дата вирішення не раніше дати створення",
     "SELECT count(*) FROM silver.issues WHERE resolved_at < created_at",
     "SELECT count(*) FROM silver.issues WHERE resolved_at IS NOT NULL", 0, 0.001),
    ("state_consistency", "стан узгоджений з датою вирішення",
     "SELECT count(*) FROM silver.issues WHERE (state IN ('Open','Submitted','Backlog','To be discussed') "
     "AND resolved_at IS NOT NULL) OR (state IN ('Fixed','Duplicate','Obsolete') AND resolved_at IS NULL)",
     "SELECT count(*) FROM silver.issues", 0.001, 0.01),
    ("severity_filled", "серйозність заповнена (повнота)",
     "SELECT count(*) FROM silver.issues WHERE severity = 'Not set'",
     "SELECT count(*) FROM silver.issues", 0.4, 0.8),   # у джерелі поле часто порожнє
    ("subsystem_filled", "підсистема заповнена (повнота)",
     "SELECT count(*) FROM silver.issues WHERE len(subsystems) = 0",
     "SELECT count(*) FROM silver.issues", 0.05, 0.2),
    ("resolution_range", "час вирішення в межах 0..2500 днів",
     "SELECT count(*) FROM silver.issues_resolution WHERE resolution_days < 0 OR resolution_days > 2500",
     "SELECT count(*) FROM silver.issues_resolution WHERE resolution_days IS NOT NULL", 0, 0.001),
    ("fact_dimensions", "кожен рядок факту має виміри",
     "SELECT count(*) FROM gold.fact_issue WHERE project_key IS NULL OR type_key IS NULL "
     "OR state_key IS NULL OR created_date_key IS NULL",
     "SELECT count(*) FROM gold.fact_issue", 0, 0),
    ("freshness", "дані свіжі: остання зміна не старша 7 днів",
     "SELECT CASE WHEN max(updated_at) < now()::TIMESTAMP - INTERVAL 7 DAY THEN 1 ELSE 0 END FROM silver.issues",
     "SELECT 1", 0, 0),
]


def run_checks():
    con = db.connect()
    con.execute("""CREATE TABLE IF NOT EXISTS meta.dq_results (
        run_at TIMESTAMP, check_name VARCHAR, description VARCHAR,
        bad_rows BIGINT, total_rows BIGINT, bad_share DOUBLE, status VARCHAR)""")
    run_at = datetime.now(timezone.utc).replace(tzinfo=None)
    worst = "pass"
    for name, desc, bad_sql, total_sql, warn, fail in CHECKS:
        bad = con.execute(bad_sql).fetchone()[0]
        total = con.execute(total_sql).fetchone()[0]
        share = bad / total if total else 0.0
        status = "pass" if share <= warn else ("warn" if share <= fail else "fail")
        if status == "fail" or (status == "warn" and worst == "pass"):
            worst = status
        con.execute("INSERT INTO meta.dq_results VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [run_at, name, desc, bad, total, share, status])
        print(f"  {status.upper():4}  {name:24} {bad:>7,} з {total:>7,} ({share:6.2%})  {desc}")
    con.close()
    print(f"  загальний результат: {worst.upper()}")
    if worst == "fail":
        raise SystemExit("перевірка якості не пройдена: далі конвеєр не йде")
