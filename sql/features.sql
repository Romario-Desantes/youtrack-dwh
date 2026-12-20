-- ОЗНАКИ ДЛЯ МОДЕЛІ (gold.ml_features).
-- Головне правило: модель прогнозує час вирішення В МОМЕНТ СТВОРЕННЯ
-- задачі, тому ознаки беру лише ті, що відомі на цей момент.
-- Коментарі, голоси, зв'язки й виконавець накопичуються вже ПІСЛЯ
-- створення, тому вони з'являються тут лише з префіксом leak_: на них
-- я окремо показую витік даних (розділ 3), у робочу модель вони не йдуть.

-- table: gold.ml_features
CREATE OR REPLACE TABLE gold.ml_features AS
WITH base AS (
    SELECT i.*, r.resolution_kind, r.resolution_days,
           coalesce(i.subsystems[1], 'Not set') AS main_subsystem
    FROM silver.issues i JOIN silver.issues_resolution r USING (issue_id)
),
-- скільки задач цього проєкту / підсистеми були відкриті в момент
-- створення задачі: +1 у момент створення, -1 у момент закриття,
-- накопичена сума до моменту створення = поточна черга
ev AS (
    SELECT project, main_subsystem, created_at AS ts, 1 AS delta, issue_id FROM base
    UNION ALL
    SELECT project, main_subsystem, resolved_at, -1, NULL FROM base WHERE resolved_at IS NOT NULL
),
-- історія автора: які з його попередніх задач уже закрито на момент
-- створення поточної і яку частку з них саме виправлено (Fixed).
-- Умова j.resolved_at < i.created_at гарантує, що майбутнє не підглядаю.
rep AS (
    SELECT i.issue_id,
           count(*) FILTER (WHERE j.resolution_kind = 'fixed') AS prev_fixed,
           count(*)                                              AS prev_closed
    FROM base i
    JOIN base j ON j.reporter_key = i.reporter_key AND j.resolved_at < i.created_at
    GROUP BY i.issue_id
),
-- як швидко підсистема виправляла задачі останні 180 днів до створення
sub AS (
    SELECT i.issue_id,
           median(j.resolution_days) AS subsystem_median_days_180d,
           count(*)                  AS subsystem_fixed_180d
    FROM base i
    JOIN base j ON j.project = i.project AND j.main_subsystem = i.main_subsystem
               AND j.resolution_kind = 'fixed'
               AND j.resolved_at <  i.created_at
               AND j.resolved_at >= i.created_at - INTERVAL 180 DAY
    GROUP BY i.issue_id
),
backlog AS (
    SELECT issue_id,
           sum(delta) OVER (PARTITION BY project ORDER BY ts, delta
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) - 1 AS open_in_project,
           sum(delta) OVER (PARTITION BY project, main_subsystem ORDER BY ts, delta
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) - 1 AS open_in_subsystem
    FROM ev
)
SELECT
    b.issue_id,
    b.id_readable,
    b.created_at,
    -- ознаки, відомі в момент створення
    b.project,
    b.issue_type,
    b.severity,
    b.main_subsystem,
    len(b.subsystems)                                   AS n_subsystems,
    b.n_affected_versions,
    length(b.summary)                                   AS summary_len,
    len(string_split(b.summary, ' '))                   AS summary_words,
    b.description_len,
    b.has_code_block,
    b.has_stacktrace,
    hour(b.created_at)                                  AS created_hour,
    isodow(b.created_at)                                AS created_weekday,
    month(b.created_at)                                 AS created_month,
    count(*) OVER (PARTITION BY b.reporter_key ORDER BY b.created_at
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS reporter_prev_issues,
    CAST(bl.open_in_project AS BIGINT)                  AS open_in_project,
    CAST(bl.open_in_subsystem AS BIGINT)                AS open_in_subsystem,
    -- потік нових задач у підсистемі за останні 30 днів (без цієї задачі)
    count(*) OVER (PARTITION BY b.project, b.main_subsystem ORDER BY b.created_at
                   RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND CURRENT ROW) - 1 AS subsystem_inflow_30d,
    -- частка виправлених серед уже закритих задач автора (NULL, якщо закритих ще немає)
    rp.prev_fixed / nullif(rp.prev_closed, 0)           AS reporter_fix_share,
    sb.subsystem_median_days_180d,
    coalesce(sb.subsystem_fixed_180d, 0)                AS subsystem_fixed_180d,
    -- ознаки з витоком (лише для демонстрації)
    b.comments_count                                    AS leak_comments,
    b.votes                                             AS leak_votes,
    b.n_links                                           AS leak_links,
    b.assignee_key IS NOT NULL                          AS leak_has_assignee,
    -- ціль і поділ вибірки
    b.resolution_kind,
    b.resolution_days,
    CASE
        WHEN b.resolution_kind = 'open' THEN 'infer'                       -- прогноз для відкритих
        WHEN b.resolution_kind <> 'fixed' THEN 'excluded'                  -- закриті без виправлення
        WHEN b.created_at <  TIMESTAMP '2024-01-01' THEN 'train'
        WHEN b.created_at <  TIMESTAMP '2025-01-01' THEN 'test'
        ELSE 'censored'   -- створені з 2025 року: довгі задачі ще не встигли закритися
    END AS split
FROM base b
JOIN backlog bl USING (issue_id)
LEFT JOIN rep rp USING (issue_id)
LEFT JOIN sub sb USING (issue_id);
