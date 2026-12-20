# Налаштування проєкту в одному місці, щоб не шукати їх по файлах
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BRONZE_DIR = DATA / "bronze"          # сирі відповіді API (json.gz)
DB_PATH = DATA / "warehouse.duckdb"   # сховище: схеми bronze, silver, gold, meta
FIGURES = ROOT / "reports" / "figures"
MLFLOW_URI = "sqlite:///" + (ROOT / "mlruns.db").as_posix()
MLFLOW_ARTIFACTS = (ROOT / "mlartifacts").as_uri()

# публічний YouTrack JetBrains, дані відкриті й доступні без токена
YOUTRACK_URL = "https://youtrack.jetbrains.com"
PROJECTS = ["KT", "KTIJ"]      # Kotlin (компілятор, мова) і Kotlin IDE plugin
START_DATE = "2021-01-01"      # беру задачі, створені з цієї дати
PAGE_SIZE = 100
PAUSE_SEC = 0.3                # пауза між запитами, щоб не навантажувати сервер

# поля, які забираю з API; votes, commentsCount і links теж беру,
# але в ознаки моделі вони не йдуть (див. ml/features.py)
ISSUE_FIELDS = (
    "id,idReadable,project(shortName),summary,description,created,updated,resolved,"
    "votes,commentsCount,reporter(id),tags(name),links(direction,linkType(name),issues(id)),"
    "customFields(name,value(name,presentation))"
)

# класи часу вирішення (днів): межі підібрані за розподілом, див. розділ 2
CLASS_BOUNDS = [7, 30, 180]
CLASS_NAMES = ["до 7 днів", "8-30 днів", "31-180 днів", "понад 180 днів"]

MODEL_NAME = "youtrack-resolution-time"
