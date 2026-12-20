# Спільне для навчання і прогнозу: які ознаки беру і як їх готую.
# Підготовка має бути однаковою в train.py і predict.py, інакше модель
# на прогнозі побачить дані не в тому вигляді, на якому вчилась.
import json

import numpy as np
import pandas as pd

import config
from etl import db

CATEGORICAL = ["project", "issue_type", "severity", "main_subsystem"]
NUMERIC = ["n_subsystems", "n_affected_versions", "summary_len", "summary_words",
           "description_len", "has_code_block", "has_stacktrace", "created_hour",
           "created_weekday", "created_month", "reporter_prev_issues",
           "subsystem_inflow_30d", "reporter_fix_share", "subsystem_median_days_180d",
           "subsystem_fixed_180d"]
LEAK = ["leak_comments", "leak_votes", "leak_links", "leak_has_assignee"]
# Черга відкритих задач на момент створення. Задачі до 2021 року не
# завантажені, тому черга стартує з нуля і майже лінійно росте з часом:
# по суті це не навантаження команди, а дата. SHAP поставив цю ознаку
# на перше місце, після перевірки я виніс її з робочої моделі в окремий
# експеримент (розділ 3.7).
BACKLOG = ["open_in_project", "open_in_subsystem"]
TOP_SUBSYSTEMS = 40   # рідкісні підсистеми об'єдную в "Other"


def load_features():
    con = db.connect()
    df = con.execute("SELECT * FROM gold.ml_features").df()
    con.close()
    return df


def to_class(days):
    """Номер класу часу вирішення: 0 = до 7 днів, ..., 3 = понад 180."""
    return np.searchsorted(config.CLASS_BOUNDS, days, side="left")


def build_spec(train_df):
    """Опис ознак, який зберігається разом з моделлю (feature schema)."""
    top = (train_df["main_subsystem"].value_counts()
           .head(TOP_SUBSYSTEMS).index.tolist())
    levels = {c: sorted(train_df[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    levels["main_subsystem"] = sorted(top) + ["Other"]
    return {"categorical": CATEGORICAL, "numeric": NUMERIC, "levels": levels,
            "class_bounds": config.CLASS_BOUNDS, "class_names": config.CLASS_NAMES}


def prepare(df, spec, extra=()):
    """DataFrame ознак -> матриця X для моделі за описом spec."""
    X = pd.DataFrame(index=df.index)
    for c in spec["categorical"]:
        v = df[c].astype(str)
        if c == "main_subsystem":
            v = v.where(v.isin(spec["levels"][c]), "Other")
        # невідомі моделі значення (нові типи, нові підсистеми) -> NaN
        X[c] = pd.Categorical(v, categories=spec["levels"][c])
    for c in list(spec["numeric"]) + list(extra):
        X[c] = df[c].astype(float)
    return X


def save_spec(spec, path):
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")


def show(v):
    """45.0 -> 45, 15.3899 -> 15.4, 0.8214 -> 0.82: значення ознак у поясненнях читаються як текст."""
    if isinstance(v, float):
        if v != v:                      # NaN: історії ще немає
            return "немає"
        if v.is_integer():
            return int(v)
        return round(v, 2) if abs(v) < 1 else round(v, 1)
    return v
