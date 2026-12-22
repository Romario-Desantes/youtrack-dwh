# E: збір задач з REST API YouTrack у шар bronze (сирі json.gz файли)
import gzip
import json
import time
from datetime import datetime, timezone

import requests

import config

session = requests.Session()
session.headers["User-Agent"] = "youtrack-dwh-coursework/1.0"
session.headers["Accept"] = "application/json"


def get_page(query, skip):
    """Одна сторінка задач. Якщо сервер відповів помилкою, пробую ще раз
    з наростаючою паузою (1, 2, 4, 8, 16 с)."""
    params = {"query": query, "fields": config.ISSUE_FIELDS,
              "$top": config.PAGE_SIZE, "$skip": skip}
    for attempt in range(6):
        try:
            r = session.get(config.YOUTRACK_URL + "/api/issues",
                            params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, повтор {attempt + 1}")
        except requests.RequestException as e:
            print(f"  помилка мережі: {e}, повтор {attempt + 1}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"не вдалося отримати сторінку skip={skip}")


def extract(project, since=None):
    """Повне завантаження (since=None) або інкрементне: лише задачі,
    змінені після since. Повертає теку партії та кількість задач."""
    if since is None:
        query = f"project: {project} created: {config.START_DATE} .. * sort by: created asc"
    else:
        # since уже взято з запасом у добу (pipeline.py), тому частина задач
        # прийде повторно; дублікати прибирає шар silver
        # created потрібен і тут, інакше приходять змінені задачі, старші за START_DATE
        query = (f"project: {project} created: {config.START_DATE} .. * "
                 f"updated: {since} .. Today sort by: updated asc")

    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = config.BRONZE_DIR / f"batch={batch}"
    out.mkdir(parents=True, exist_ok=True)

    skip, total, page_no = 0, 0, 0
    while True:
        issues = get_page(query, skip)
        if not issues:
            break
        page_no += 1
        name = out / f"{project}_{page_no:05d}.json.gz"
        with gzip.open(name, "wt", encoding="utf-8") as f:
            json.dump(issues, f, ensure_ascii=False)
        total += len(issues)
        skip += len(issues)
        if page_no % 20 == 0:
            print(f"  {project}: {total} задач")
        time.sleep(config.PAUSE_SEC)
    print(f"{project}: завантажено {total} задач у {out.name}")
    return out, total
