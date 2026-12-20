-- GOLD: схема «зірка» для аналітики і дата-марти.
-- Gold повністю перебудовується з silver при кожному запуску: 50 тис.
-- рядків DuckDB перераховує за секунди, а інкрементність забезпечують
-- шари bronze/silver (завантажуються лише змінені задачі).

-- ---------- виміри ----------
-- table: gold.dim_date
CREATE OR REPLACE TABLE gold.dim_date AS
SELECT
    CAST(strftime(d, '%Y%m%d') AS INTEGER) AS date_key,
    CAST(d AS DATE)                        AS date,
    year(d)                                AS year,
    quarter(d)                             AS quarter,
    month(d)                               AS month,
    strftime(d, '%Y-%m')                   AS year_month,
    isodow(d)                              AS weekday,        -- 1 = понеділок
    isodow(d) IN (6, 7)                    AS is_weekend
FROM range(DATE '2015-01-01', DATE '2028-01-01', INTERVAL 1 DAY) t(d);

-- table: gold.dim_project
CREATE OR REPLACE TABLE gold.dim_project AS
SELECT row_number() OVER (ORDER BY project) AS project_key,
       project AS project_code,
       CASE project WHEN 'KT'   THEN 'Kotlin (мова і компілятор)'
                    WHEN 'KTIJ' THEN 'Kotlin IDE plugin'
                    ELSE project END AS project_name
FROM (SELECT DISTINCT project FROM silver.issues);

-- table: gold.dim_issue_type
CREATE OR REPLACE TABLE gold.dim_issue_type AS
SELECT row_number() OVER (ORDER BY issue_type) AS type_key,
       issue_type,
       CASE WHEN issue_type IN ('Bug', 'Problem', 'Performance Problem', 'Usability Problem')
            THEN 'дефект' ELSE 'розвиток' END AS type_group
FROM (SELECT DISTINCT issue_type FROM silver.issues);

-- table: gold.dim_severity
CREATE OR REPLACE TABLE gold.dim_severity AS
SELECT row_number() OVER (ORDER BY severity) AS severity_key,
       severity,
       CASE severity WHEN 'Critical' THEN 4 WHEN 'Major' THEN 3
                     WHEN 'Normal' THEN 2 WHEN 'Minor' THEN 1 ELSE 0 END AS severity_rank
FROM (SELECT DISTINCT severity FROM silver.issues);

-- table: gold.dim_state
CREATE OR REPLACE TABLE gold.dim_state AS
SELECT row_number() OVER (ORDER BY state) AS state_key, state, resolution_kind
FROM (SELECT DISTINCT i.state,
             first(r.resolution_kind ORDER BY r.resolution_kind) AS resolution_kind
      FROM silver.issues i JOIN silver.issues_resolution r USING (issue_id)
      GROUP BY i.state);

-- table: gold.dim_subsystem
CREATE OR REPLACE TABLE gold.dim_subsystem AS
SELECT row_number() OVER (ORDER BY project, subsystem) AS subsystem_key, project, subsystem
FROM (SELECT DISTINCT i.project, s.subsystem
      FROM silver.issue_subsystem s JOIN silver.issues i USING (issue_id));

-- людей зберігаю лише як псевдонім (хеш); ролі: автор і виконавець
-- table: gold.dim_person
CREATE OR REPLACE TABLE gold.dim_person AS
SELECT row_number() OVER (ORDER BY person_hash) AS person_key, person_hash
FROM (SELECT reporter_key AS person_hash FROM silver.issues WHERE reporter_key IS NOT NULL
      UNION
      SELECT assignee_key FROM silver.issues WHERE assignee_key IS NOT NULL);

-- ---------- факт ----------
-- зерно: одна задача; міри: час вирішення, коментарі, голоси, зв'язки
-- table: gold.fact_issue
CREATE OR REPLACE TABLE gold.fact_issue AS
SELECT
    row_number() OVER (ORDER BY i.created_at, i.issue_id) AS issue_key,
    i.issue_id,
    i.id_readable,
    p.project_key,
    t.type_key,
    sv.severity_key,
    st.state_key,
    CAST(strftime(i.created_at,  '%Y%m%d') AS INTEGER) AS created_date_key,
    CAST(strftime(i.resolved_at, '%Y%m%d') AS INTEGER) AS resolved_date_key,
    rp.person_key  AS reporter_key,
    ap.person_key  AS assignee_key,
    i.created_at,
    i.resolved_at,
    r.resolution_kind,
    r.resolution_days,
    i.comments_count,
    i.votes,
    i.n_links,
    i.n_affected_versions,
    len(i.subsystems) AS n_subsystems,
    i.description_len
FROM silver.issues i
JOIN silver.issues_resolution r USING (issue_id)
JOIN gold.dim_project    p  ON p.project_code = i.project
JOIN gold.dim_issue_type t  ON t.issue_type   = i.issue_type
JOIN gold.dim_severity   sv ON sv.severity    = i.severity
JOIN gold.dim_state      st ON st.state       = i.state
LEFT JOIN gold.dim_person rp ON rp.person_hash = i.reporter_key
LEFT JOIN gold.dim_person ap ON ap.person_hash = i.assignee_key;

-- міст факт-підсистема: задача може належати кільком підсистемам,
-- weight ділить задачу між ними, щоб суми не подвоювались
-- table: gold.bridge_issue_subsystem
CREATE OR REPLACE TABLE gold.bridge_issue_subsystem AS
SELECT f.issue_key, d.subsystem_key,
       1.0 / count(*) OVER (PARTITION BY f.issue_key) AS weight
FROM silver.issue_subsystem s
JOIN silver.issues i USING (issue_id)
JOIN gold.fact_issue f USING (issue_id)
JOIN gold.dim_subsystem d ON d.project = i.project AND d.subsystem = s.subsystem;

-- ---------- дата-марти ----------
-- потік задач по місяцях: скільки створено, виправлено, закрито інакше
-- table: gold.mart_monthly_flow
CREATE OR REPLACE TABLE gold.mart_monthly_flow AS
WITH created AS (
    SELECT p.project_code, d.year_month, count(*) AS created
    FROM gold.fact_issue f
    JOIN gold.dim_project p USING (project_key)
    JOIN gold.dim_date d ON d.date_key = f.created_date_key
    GROUP BY ALL),
closed AS (
    SELECT p.project_code, d.year_month,
           count(*) FILTER (WHERE f.resolution_kind = 'fixed')        AS fixed,
           count(*) FILTER (WHERE f.resolution_kind = 'closed_other') AS closed_other
    FROM gold.fact_issue f
    JOIN gold.dim_project p USING (project_key)
    JOIN gold.dim_date d ON d.date_key = f.resolved_date_key
    GROUP BY ALL)
SELECT project_code, year_month,
       coalesce(created, 0) AS created,
       coalesce(fixed, 0) AS fixed,
       coalesce(closed_other, 0) AS closed_other
FROM created FULL JOIN closed USING (project_code, year_month)
ORDER BY project_code, year_month;

-- статистика часу виправлення за типом задачі
-- table: gold.mart_resolution_by_type
CREATE OR REPLACE TABLE gold.mart_resolution_by_type AS
SELECT p.project_code, t.issue_type,
       count(*)                                         AS fixed_issues,
       round(median(f.resolution_days), 1)              AS median_days,
       round(quantile_cont(f.resolution_days, 0.75), 1) AS p75_days,
       round(quantile_cont(f.resolution_days, 0.90), 1) AS p90_days
FROM gold.fact_issue f
JOIN gold.dim_project p USING (project_key)
JOIN gold.dim_issue_type t USING (type_key)
WHERE f.resolution_kind = 'fixed'
GROUP BY ALL
ORDER BY project_code, fixed_issues DESC;
