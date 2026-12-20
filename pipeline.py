# Точка входу конвеєра. Приклади:
#   python pipeline.py extract          повне завантаження з API (перший раз)
#   python pipeline.py extract --incr   лише змінені задачі (наступні рази)
#   python pipeline.py load transform quality
#   python pipeline.py features train predict
#   python pipeline.py charts           графіки для звіту з шару gold
#   python pipeline.py all --incr       увесь конвеєр одним запуском
import os
import sys
import time
from datetime import datetime, timedelta, timezone

# менше службового шуму від MLflow у консолі
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import config
from etl import db


def step_extract(incremental):
    from etl.extract import extract
    con = db.connect()
    for project in config.PROJECTS:
        since = None
        if incremental:
            last = db.watermark(con, project)
            if last is not None:
                # запас у добу: так я точно не пропущу задачі через часовий
                # пояс сервера; повтори потім відкидає шар silver
                since = (last - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
        print(f"[extract] {project}: " + ("повне" if since is None else f"зміни з {since}"))
        extract(project, since)
    con.close()


def step_load():
    from etl.load import load_bronze
    load_bronze()


def step_transform():
    db.run_sql_file("sql/silver.sql")
    db.run_sql_file("sql/gold.sql")


def step_quality():
    from quality.checks import run_checks
    run_checks()


def step_features():
    db.run_sql_file("sql/features.sql")


def step_train():
    from ml.train import train
    train()


def step_predict():
    from ml.predict import predict
    predict()


def step_charts():
    from analysis.charts import main
    main()


STEPS = ["extract", "load", "transform", "quality", "features", "train", "predict", "charts"]

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    incremental = "--incr" in sys.argv
    if args == ["all"]:
        args = STEPS
    for name in args:
        if name not in STEPS:
            sys.exit(f"невідомий крок: {name}; є {', '.join(STEPS)}")
        t = time.time()
        print(f"\n=== {name} ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)")
        if name == "extract":
            step_extract(incremental)
        else:
            globals()["step_" + name]()
        print(f"=== {name}: {time.time() - t:.1f} c")
