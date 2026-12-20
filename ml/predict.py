# Прогноз для нових відкритих задач (inference): беру модель з реєстру MLflow
# за alias "champion", рахую клас і ймовірності та записую в
# gold.fact_prediction разом з поясненням: дві ознаки, які найбільше
# підштовхнули модель до її вибору (SHAP). Так прогноз видно не як
# "чорну скриньку", а з причиною, яку можна перевірити.
# Модель прогнозує час від моменту створення, тому має сенс лише для
# свіжих задач: для задачі, відкритої з 2021 року, відповідь «до 7 днів»
# вже нічого не означає. Беру відкриті задачі, створені за останні 60 днів.
import json
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
import shap

import config
from etl import db
from ml.common import load_features, prepare, show
from ml.train import LABELS

FRESH_DAYS = 60


def predict():
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(config.MODEL_NAME, "champion")
    model = mlflow.lightgbm.load_model(f"models:/{config.MODEL_NAME}@champion")
    spec_file = client.download_artifacts(mv.run_id, "feature_spec.json")
    spec = json.loads(open(spec_file, encoding="utf-8").read())

    df = load_features()
    fresh_from = df["created_at"].max() - pd.Timedelta(days=FRESH_DAYS)
    df = df[(df.split == "infer") & (df.created_at >= fresh_from)].reset_index(drop=True)
    X = prepare(df, spec)
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)

    sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
    if sv.shape[0] != len(X):
        sv = np.transpose(sv, (1, 2, 0))
    reasons = []
    for i, cls in enumerate(pred):
        c = pd.Series(sv[i, :, cls], index=X.columns).sort_values(ascending=False).head(2)
        reasons.append("; ".join(f"{LABELS.get(k, k)} = {show(X.iloc[i][k])}" for k in c.index))

    out = pd.DataFrame({
        "issue_id": df["issue_id"],
        "id_readable": df["id_readable"],
        "created_at": df["created_at"],
        "predicted_class": pred,
        "predicted_label": [spec["class_names"][k] for k in pred],
        "p_le7": proba[:, 0], "p_8_30": proba[:, 1],
        "p_31_180": proba[:, 2], "p_gt180": proba[:, 3],
        "top_reasons": reasons,
        "model_version": int(mv.version),
        "scored_at": datetime.now(timezone.utc).replace(tzinfo=None),
    })
    con = db.connect()
    con.execute("CREATE OR REPLACE TABLE gold.fact_prediction AS SELECT * FROM out")
    print(f"  прогноз для {len(out):,} відкритих задач за останні {FRESH_DAYS} днів, "
          f"модель версії {mv.version}")
    print(con.sql("SELECT predicted_label, count(*) AS issues FROM gold.fact_prediction "
                  "GROUP BY 1 ORDER BY min(predicted_class)"))
    print(con.sql("SELECT id_readable, predicted_label AS label, "
                  "round(greatest(p_le7, p_8_30, p_31_180, p_gt180), 2) AS p, top_reasons "
                  "FROM gold.fact_prediction ORDER BY created_at DESC LIMIT 5"))
    con.close()
