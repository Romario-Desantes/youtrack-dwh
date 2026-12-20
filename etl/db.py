# Робота зі сховищем DuckDB: підключення, виконання SQL-файлів, водяний знак
import duckdb

import config


def connect():
    config.DATA.mkdir(exist_ok=True)
    con = duckdb.connect(str(config.DB_PATH))
    for schema in ("bronze", "silver", "gold", "meta"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    return con


def run_sql_file(path):
    """Виконує SQL-скрипт з теки проєкту і друкує кількість рядків
    у таблицях, які він створив (рядки виду -- table: схема.таблиця)."""
    sql = (config.ROOT / path).read_text(encoding="utf-8")
    con = connect()
    con.execute(sql)
    for line in sql.splitlines():
        if line.startswith("-- table:"):
            t = line.split(":", 1)[1].strip()
            n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            print(f"  {t:32} {n:>8,} рядків")
    con.close()


def watermark(con, project):
    """Час останньої зміни задачі проєкту, яка вже є в bronze."""
    try:
        return con.execute(
            "SELECT max(updated_at) FROM bronze.issues_raw WHERE project = ?",
            [project]).fetchone()[0]
    except duckdb.CatalogException:
        return None
