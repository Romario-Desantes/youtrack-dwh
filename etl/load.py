# L (у bronze): сирі json.gz файли -> таблиця bronze.issues_raw у DuckDB.
# Кожна задача зберігається як є (стовпець raw типу JSON) плюс службові
# поля: з якої партії й файлу вона прийшла. Файли, які вже завантажено,
# запам'ятовую в meta.loaded_files, тому повторний запуск нічого не дублює.
import gzip
import json
from datetime import datetime, timezone

import pandas as pd

import config
from etl import db


def load_bronze():
    con = db.connect()
    con.execute("""
        CREATE TABLE IF NOT EXISTS bronze.issues_raw (
            issue_id    VARCHAR,
            id_readable VARCHAR,
            project     VARCHAR,
            updated_at  TIMESTAMP,
            batch       VARCHAR,
            source_file VARCHAR,
            loaded_at   TIMESTAMP,
            raw         JSON)""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.loaded_files (
            source_file VARCHAR PRIMARY KEY, rows INTEGER, loaded_at TIMESTAMP)""")
    done = {r[0] for r in con.execute("SELECT source_file FROM meta.loaded_files").fetchall()}

    files = sorted(config.BRONZE_DIR.glob("batch=*/*.json.gz"))
    new = [f for f in files if f.relative_to(config.BRONZE_DIR).as_posix() not in done]
    print(f"  файлів у bronze: {len(files)}, нових: {len(new)}")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows_total = 0
    for f in new:
        rel = f.relative_to(config.BRONZE_DIR).as_posix()
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            issues = json.load(fh)
        df = pd.DataFrame({
            "issue_id": [i["id"] for i in issues],
            "id_readable": [i["idReadable"] for i in issues],
            "project": [i["project"]["shortName"] for i in issues],
            "updated_at": pd.to_datetime([i["updated"] for i in issues], unit="ms"),
            "batch": rel.split("/")[0].removeprefix("batch="),
            "source_file": rel,
            "loaded_at": now,
            "raw": [json.dumps(i, ensure_ascii=False) for i in issues],
        })
        con.execute("INSERT INTO bronze.issues_raw SELECT * FROM df")
        con.execute("INSERT INTO meta.loaded_files VALUES (?, ?, ?)", [rel, len(df), now])
        rows_total += len(df)
    n = con.execute("SELECT count(*), count(DISTINCT issue_id) FROM bronze.issues_raw").fetchone()
    print(f"  додано рядків: {rows_total}; у bronze усього {n[0]:,} рядків, {n[1]:,} різних задач")
    con.close()
