# Навчання моделей, оцінка, пояснення (SHAP) і реєстрація в MLflow.
# Порівнюю три моделі на тому самому поділі за часом:
#   1) базова: завжди найчастіший клас (нижня межа якості);
#   2) логістична регресія: проста, коефіцієнти видно напряму;
#   3) LightGBM: градієнтний бустинг дерев, пояснюю через SHAP.
# Окремо навчаю LightGBM з ознаками-витоками і з «чергою», щоб показати,
# як SHAP допомагає помітити проблеми в даних.
import json
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config
from ml.common import BACKLOG, LEAK, build_spec, load_features, prepare, save_spec, show, to_class

warnings.filterwarnings("ignore", category=UserWarning)
BLUE = "#257de0"
LABELS = {  # підписи ознак українською для графіків
    "project": "проєкт", "issue_type": "тип задачі", "severity": "серйозність",
    "main_subsystem": "підсистема", "n_subsystems": "кількість підсистем",
    "n_affected_versions": "уражені версії", "summary_len": "довжина заголовка",
    "summary_words": "слів у заголовку", "description_len": "довжина опису",
    "has_code_block": "є блок коду", "has_stacktrace": "є стек помилки",
    "created_hour": "година створення", "created_weekday": "день тижня",
    "created_month": "місяць створення", "reporter_prev_issues": "досвід автора (задач до цього)",
    "open_in_project": "відкрито в проєкті", "open_in_subsystem": "відкрито в підсистемі",
    "subsystem_inflow_30d": "нових у підсистемі за 30 днів",
    "reporter_fix_share": "частка виправлених у автора",
    "subsystem_median_days_180d": "медіана днів у підсистемі (180 дн.)",
    "subsystem_fixed_180d": "виправлено в підсистемі (180 дн.)",
    "leak_comments": "коментарі (витік)", "leak_votes": "голоси (витік)",
    "leak_links": "зв'язки (витік)", "leak_has_assignee": "є виконавець (витік)",
}


def scores(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        # частка прогнозів, що помилились не більше ніж на один клас
        "within_one_class": float(np.mean(np.abs(np.asarray(y) - np.asarray(pred)) <= 1)),
    }


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=11)
    ticks = range(len(config.CLASS_NAMES))
    ax.set_xticks(ticks, config.CLASS_NAMES, rotation=20)
    ax.set_yticks(ticks, config.CLASS_NAMES)
    ax.set_xlabel("прогноз моделі")
    ax.set_ylabel("насправді")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


ORANGE = "#f47230"


def plot_compare(shap_imp, perm_imp, path, n=12):
    """Дві панелі з однаковим порядком ознак: SHAP і перестановочна важливість."""
    order = shap_imp.sort_values().tail(n).index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 0.36 * n + 1.3), sharey=True)
    names = [LABELS.get(i, i) for i in order]
    for ax, vals, title, xl in [(a1, shap_imp[order], "а) SHAP", "середнє |SHAP|"),
                                (a2, perm_imp[order], "б) перемішування", "падіння macro-F1")]:
        ax.barh(names, vals.values, color=BLUE)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(xl)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(0, color="black", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_experiments(panels, path, n=10):
    """Панелі «а», «б»: SHAP моделей з додатковими ознаками; додані ознаки помаранчеві."""
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 0.4 * n + 1.3))
    for ax, (title, imp, extra) in zip(axes, panels):
        s = imp.sort_values().tail(n)
        ax.barh([LABELS.get(i, i) for i in s.index], s.values,
                color=[ORANGE if i in extra else BLUE for i in s.index])
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("середнє |SHAP|")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def logreg_pipeline(spec):
    cat = spec["categorical"]
    num = spec["numeric"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        # довжини й лічильники мають довгий хвіст, тому log1p перед шкалуванням
        # пропуски (немає історії автора чи підсистеми) -> медіана навчальної вибірки
        ("num", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p),
                              StandardScaler()), num),
    ])
    # alpha = 1/C: сила L2-регуляризації (у scikit-learn 1.10 замість C)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", alpha=2.0)
    return make_pipeline(pre, clf)


def lgbm(params, n_estimators):
    return lgb.LGBMClassifier(objective="multiclass", n_estimators=n_estimators,
                              learning_rate=0.03, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced",
                              min_data_per_group=100, random_state=17, verbose=-1, **params)


def train():
    fig_dir = config.FIGURES
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load_features()
    data_snapshot = str(df["created_at"].max())
    train_df = df[df.split == "train"].sort_values("created_at").reset_index(drop=True)
    test_df = df[df.split == "test"].reset_index(drop=True)
    y_tr = to_class(train_df["resolution_days"].values)
    y_te = to_class(test_df["resolution_days"].values)
    print(f"  навчальна вибірка {len(train_df):,} (2021-2023), тестова {len(test_df):,} (2024)")
    print("  розподіл класів у навчальній:", np.bincount(y_tr, minlength=4).tolist(),
          "у тестовій:", np.bincount(y_te, minlength=4).tolist())

    spec = build_spec(train_df)
    X_tr, X_te = prepare(train_df, spec), prepare(test_df, spec)

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    exp = mlflow.get_experiment_by_name(config.MODEL_NAME)
    if exp is None:
        mlflow.create_experiment(config.MODEL_NAME, artifact_location=config.MLFLOW_ARTIFACTS)
    mlflow.set_experiment(config.MODEL_NAME)
    common_tags = {"data_snapshot": data_snapshot, "train_rows": len(train_df),
                   "test_rows": len(test_df), "split": "train<2024, test=2024"}
    results = {}

    # ---------- 1. базова модель ----------
    with mlflow.start_run(run_name="baseline_most_frequent"):
        mlflow.set_tags(common_tags)
        base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        m = scores(y_te, base.predict(X_te))
        mlflow.log_metrics(m)
        results["baseline"] = m

    # ---------- 2. логістична регресія ----------
    with mlflow.start_run(run_name="logistic_regression"):
        mlflow.set_tags(common_tags)
        lr_df_tr = train_df[spec["categorical"] + spec["numeric"]].astype(
            {c: str for c in spec["categorical"]})
        lr_df_te = test_df[spec["categorical"] + spec["numeric"]].astype(
            {c: str for c in spec["categorical"]})
        lr = logreg_pipeline(spec).fit(lr_df_tr, y_tr)
        pred_lr = lr.predict(lr_df_te)
        m = scores(y_te, pred_lr)
        mlflow.log_params({"alpha": 2.0, "class_weight": "balanced"})
        mlflow.log_metrics(m)
        results["logreg"] = m

    # ---------- 3. LightGBM: підбір параметрів на останніх 20% train ----------
    cut = int(len(X_tr) * 0.8)       # перевірка теж за часом: остання частина 2023 року
    best = None
    # від простих дерев до складніших; ознаки слабкі, тому простіші дерева
    # з більшою кількістю прикладів у листі зазвичай перенавчаються менше
    for params in [{"num_leaves": 7, "min_child_samples": 200},
                   {"num_leaves": 15, "min_child_samples": 100},
                   {"num_leaves": 31, "min_child_samples": 50}]:
        with mlflow.start_run(run_name=f"lgbm_search_leaves{params['num_leaves']}"):
            mlflow.set_tags(common_tags | {"stage": "search"})
            model = lgbm(params, 3000)
            model.fit(X_tr.iloc[:cut], y_tr[:cut], eval_X=X_tr.iloc[cut:], eval_y=y_tr[cut:],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            val = scores(y_tr[cut:], model.predict(X_tr.iloc[cut:]))
            mlflow.log_params(params | {"best_iteration": model.best_iteration_})
            mlflow.log_metrics({"val_" + k: v for k, v in val.items()})
            print(f"  пошук {params}: ітерацій {model.best_iteration_}, val macro-F1 {val['macro_f1']:.3f}")
            if best is None or val["macro_f1"] > best[2]:
                best = (params, model.best_iteration_, val["macro_f1"])
    params, n_iter = best[0], max(best[1], 50)

    with mlflow.start_run(run_name="lightgbm") as run:
        mlflow.set_tags(common_tags | {"stage": "final"})
        model = lgbm(params, n_iter).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        m = scores(y_te, pred)
        mlflow.log_params(params | {"n_estimators": n_iter, "learning_rate": 0.03})
        mlflow.log_metrics(m)
        for k, f1 in enumerate(f1_score(y_te, pred, average=None)):
            mlflow.log_metric(f"f1_class_{k}", f1)
        results["lightgbm"] = m | {"per_class_f1": f1_score(y_te, pred, average=None).tolist()}

        plot_confusion(y_te, pred, "LightGBM: матриця помилок (тест 2024)",
                       fig_dir / "confusion_lgbm.png")
        mlflow.log_artifact(fig_dir / "confusion_lgbm.png")

        # --- SHAP: глобальна важливість ---
        sample = X_te.sample(min(3000, len(X_te)), random_state=17)
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(sample))     # (рядки, ознаки, класи)
        if sv.shape[0] != len(sample):                     # старий формат: (класи, рядки, ознаки)
            sv = np.transpose(sv, (1, 2, 0))
        glob_imp = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=sample.columns)

        # beeswarm для класу "понад 180 днів": куди ознаки штовхають прогноз
        plt.figure()
        shap.summary_plot(sv[:, :, 3], sample.rename(columns=LABELS), max_display=12,
                          show=False, plot_size=(8.5, 5.5))
        plt.gca().set_xlabel("SHAP-внесок у клас «понад 180 днів»")
        cbar = plt.gcf().axes[-1]                           # шкала кольору: англійські підписи -> українські
        cbar.set_ylabel("значення ознаки")
        cbar.set_yticks(cbar.get_yticks()[[0, -1]], ["мале", "велике"])
        plt.tight_layout()
        plt.savefig(fig_dir / "shap_beeswarm_long.png", dpi=200)
        plt.close("all")

        # --- локальні пояснення для двох задач з тесту ---
        proba = model.predict_proba(sample)
        local = {}
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2))
        for ax, (name, cls, letter) in zip(axes, [("fast", 0, "а"), ("long", 3, "б")]):
            idx = int(np.argmax(proba[:, cls]))
            row = sample.iloc[idx]
            contrib = pd.Series(sv[idx, :, cls], index=sample.columns)
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(7)
            issue = test_df.loc[sample.index[idx]]
            local[name] = {"id": issue["id_readable"], "class": cls,
                           "proba": float(proba[idx, cls]),
                           "actual_days": float(issue["resolution_days"]),
                           "base_value": float(np.atleast_1d(explainer.expected_value)[cls]),
                           "top": {k: [float(v), str(row[k])] for k, v in top.items()}}
            t = top.iloc[::-1]
            ax.barh([f"{LABELS.get(k, k)} = {show(row[k])}" for k in t.index], t.values,
                    color=[BLUE if v > 0 else "#a6a6a6" for v in t.values])
            ax.axvline(0, color="black", lw=0.8)
            # підпис від лівого краю рисунка, бо довгі назви ознак займають пів ширини
            ax.set_title(" ", fontsize=11)
            ax.annotate(f"{letter}) {issue['id_readable']}: прогноз «{config.CLASS_NAMES[cls]}», "
                        f"p = {proba[idx, cls]:.2f}, насправді {issue['resolution_days']:.0f} дн.",
                        xy=(0, 1), xycoords=("figure fraction", "axes fraction"),
                        xytext=(6, 8), textcoords="offset points", ha="left", va="bottom",
                        fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("внесок у логарифм шансів класу (синій - за, сірий - проти)")
        fig.tight_layout()
        fig.savefig(fig_dir / "shap_local.png", dpi=200)
        plt.close(fig)

        # --- перестановочна важливість як незалежна перевірка SHAP ---
        perm = permutation_importance(model, X_te, y_te, scoring="f1_macro",
                                      n_repeats=5, random_state=17)
        perm_imp = pd.Series(perm.importances_mean, index=X_te.columns)
        plot_compare(glob_imp, perm_imp, fig_dir / "shap_vs_perm.png")
        for f in ["shap_vs_perm.png", "shap_beeswarm_long.png", "shap_local.png"]:
            mlflow.log_artifact(fig_dir / f)

        spec_path = config.ROOT / "reports" / "feature_spec.json"
        save_spec(spec, spec_path)
        mlflow.log_artifact(spec_path)
        info = mlflow.lightgbm.log_model(
            # приклад входу не додаю: у JSON категоріальні стовпці стають
            # рядками, і MLflow не може його перевірити; сигнатури достатньо
            model, name="model", registered_model_name=config.MODEL_NAME,
            signature=infer_signature(X_te.head(50), pred[:50]))
        client = mlflow.MlflowClient()
        version = info.registered_model_version
        client.set_registered_model_alias(config.MODEL_NAME, "champion", version)
        client.set_model_version_tag(config.MODEL_NAME, version, "macro_f1", f"{m['macro_f1']:.3f}")
        client.update_registered_model(
            config.MODEL_NAME,
            description="LightGBM: клас часу виправлення задачі YouTrack (KT, KTIJ) "
                        "за ознаками на момент створення. Класи: " + ", ".join(config.CLASS_NAMES))
        client.update_model_version(
            config.MODEL_NAME, version,
            description=f"дані до {data_snapshot[:10]}, навчання {len(train_df)} задач, "
                        f"тест {len(test_df)}, macro-F1 {m['macro_f1']:.3f}")
        results["lightgbm"]["run_id"] = run.info.run_id
        results["lightgbm"]["model_version"] = version
        results["shap_global"] = glob_imp.sort_values(ascending=False).round(4).to_dict()
        results["perm_importance"] = perm_imp.sort_values(ascending=False).round(4).to_dict()
        results["local"] = local
        results["params"] = params | {"n_estimators": n_iter}

    # ---------- 4. експерименти: ті самі параметри + додаткові ознаки ----------
    def experiment(key, extra):
        with mlflow.start_run(run_name=key):
            mlflow.set_tags(common_tags | {"stage": "experiment", "extra": ",".join(extra)})
            Xe_tr, Xe_te = prepare(train_df, spec, extra), prepare(test_df, spec, extra)
            exp_model = lgbm(params, n_iter).fit(Xe_tr, y_tr)
            m = scores(y_te, exp_model.predict(Xe_te))
            mlflow.log_metrics(m)
            sample_e = Xe_te.loc[sample.index]
            sve = np.asarray(shap.TreeExplainer(exp_model).shap_values(sample_e))
            if sve.shape[0] != len(sample_e):
                sve = np.transpose(sve, (1, 2, 0))
            imp = pd.Series(np.abs(sve).mean(axis=(0, 2)), index=sample_e.columns)
            results[key] = m
            results["shap_" + key] = imp.sort_values(ascending=False).round(4).to_dict()
            return imp

    imp_backlog = experiment("lightgbm_backlog", BACKLOG)
    imp_leak = experiment("lightgbm_leak", LEAK)
    plot_experiments([("а) з чергою відкритих задач", imp_backlog, BACKLOG),
                      ("б) з ознаками-витоками", imp_leak, LEAK)], fig_dir / "shap_experiments.png")
    # перевірка гіпотези: черга майже повністю визначається датою створення
    days = (train_df["created_at"] - train_df["created_at"].min()).dt.days
    results["backlog_check"] = {
        "corr_with_time_train": round(float(np.corrcoef(days, train_df["open_in_project"])[0, 1]), 3),
        "train_max": int(train_df["open_in_project"].max()),
        "test_min": int(test_df["open_in_project"].min()),
        "test_share_above_train_max": round(float(
            (test_df["open_in_project"] > train_df["open_in_project"].max()).mean()), 3)}
    bc = results["backlog_check"]
    print(f"  черга відкритих задач: кореляція з датою створення {bc['corr_with_time_train']:.2f}, "
          f"у тесті {bc['test_share_above_train_max']:.0%} значень більші за максимум навчальної")

    # чи різниця між LightGBM і логістичною регресією не випадкова:
    # бутстреп тестової вибірки, 95% інтервал для різниці macro-F1
    rng = np.random.default_rng(17)
    diffs = []
    for _ in range(500):
        i = rng.integers(0, len(y_te), len(y_te))
        diffs.append(f1_score(y_te[i], pred[i], average="macro")
                     - f1_score(y_te[i], pred_lr[i], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    results["lgbm_minus_logreg_f1_ci95"] = [round(float(lo), 3), round(float(hi), 3)]
    print(f"  різниця macro-F1 LightGBM - логістична регресія: 95% інтервал [{lo:+.3f}; {hi:+.3f}]")

    results["class_counts"] = {"train": np.bincount(y_tr, minlength=4).tolist(),
                               "test": np.bincount(y_te, minlength=4).tolist()}
    (config.ROOT / "reports" / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n  модель               accuracy  bal.acc  macro-F1  ±1 клас")
    for k in ["baseline", "logreg", "lightgbm", "lightgbm_leak", "lightgbm_backlog"]:
        r = results[k]
        print(f"  {k:20} {r['accuracy']:8.3f} {r['balanced_accuracy']:8.3f} "
              f"{r['macro_f1']:9.3f} {r['within_one_class']:8.3f}")
    print(f"  зареєстровано {config.MODEL_NAME} версії {results['lightgbm']['model_version']} (alias champion)")
