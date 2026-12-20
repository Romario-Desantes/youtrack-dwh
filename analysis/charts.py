# Графіки для звіту з шару gold: розподіл часу виправлення, потік задач,
# поділ вибірки за часом. Запуск: python -m analysis.charts
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import config
from etl import db

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def resolution_hist(con, out):
    days = con.sql("SELECT resolution_days FROM gold.fact_issue "
                   "WHERE resolution_kind = 'fixed' AND resolution_days > 0").fetchnumpy()["resolution_days"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.logspace(np.log10(0.01), np.log10(days.max()), 60)
    ax.hist(days, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    for b, name in zip(config.CLASS_BOUNDS, ["7 днів", "30 днів", "180 днів"]):
        ax.axvline(b, color=INK, lw=1, ls="--")
        ax.text(b, ax.get_ylim()[1], name, fontsize=9, color=INK, ha="center", va="bottom")
    ax.set_xticks([0.01, 0.1, 1, 7, 30, 180, 1000], ["0,01", "0,1", "1", "7", "30", "180", "1000"])
    ax.set_xlabel("днів від створення до виправлення (логарифмічна шкала)")
    ax.set_ylabel("кількість задач")
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "resolution_hist.png", dpi=200)
    plt.close(fig)


def monthly_flow(con, out):
    d = con.sql("SELECT year_month, sum(created) c, sum(fixed) f, sum(closed_other) o "
                "FROM gold.mart_monthly_flow GROUP BY 1 ORDER BY 1").df()
    d = d[d.year_month < d.year_month.max()]          # поточний місяць ще не завершився
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for col, color, name in [("c", BLUE, "створено"), ("f", ORANGE, "виправлено (Fixed)"),
                             ("o", AQUA, "закрито без виправлення")]:
        ax.plot(x, d[col], color=color, lw=2, label=name)
    ticks = [i for i, ym in enumerate(d.year_month) if ym.endswith("-01")]
    ax.set_xticks(ticks, [d.year_month.iloc[i][:4] for i in ticks])
    ax.set_ylabel("задач за місяць")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncols=3, loc="upper left", fontsize=9)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "monthly_flow.png", dpi=200)
    plt.close(fig)


def split_timeline(con, out):
    """Скільки виправлених задач кожного кварталу і яка серед них частка «понад 180 днів»."""
    d = con.sql("""
        SELECT strftime(created_at, '%Y') || '-Q' || quarter(created_at) AS q, split,
               count(*) AS n,
               avg(CASE WHEN resolution_days > 180 THEN 1 ELSE 0 END) AS long_share
        FROM gold.ml_features WHERE resolution_kind = 'fixed'
        GROUP BY ALL ORDER BY q""").df()
    colors = {"train": BLUE, "test": ORANGE, "censored": GREY}
    names = {"train": "навчання (до 2024)", "test": "тест (2024)",
             "censored": "не використовується (з 2025)"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1]})
    x = np.arange(len(d))
    for s in ["train", "test", "censored"]:
        m = d.split == s
        a1.bar(x[m], d.n[m], color=colors[s], width=0.8)
        a2.bar(x[m], d.long_share[m] * 100, color=colors[s], width=0.8)
    a1.set_ylabel("виправлено задач")
    handles = [Patch(color=colors[s], label=names[s]) for s in colors]
    a1.legend(handles=handles, frameon=False, fontsize=9, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.18))
    a2.set_ylabel("частка «понад\n180 днів», %")
    ticks = [i for i, q in enumerate(d.q) if q.endswith("Q1")]
    a2.set_xticks(ticks, [d.q.iloc[i][:4] for i in ticks])
    a2.set_xlabel("квартал створення задачі")
    for a in (a1, a2):
        clean_axes(a)
    fig.tight_layout()
    fig.savefig(out / "split_timeline.png", dpi=200)
    plt.close(fig)


def main():
    out = config.FIGURES
    out.mkdir(parents=True, exist_ok=True)
    con = db.connect()
    resolution_hist(con, out)
    monthly_flow(con, out)
    split_timeline(con, out)
    con.close()
    print("  графіки збережено в", out)


if __name__ == "__main__":
    main()
