-- SILVER: очищені задачі, одна актуальна версія кожної задачі.
-- 1) з bronze беру останню версію задачі (за updated_at), бо інкрементні
--    завантаження приносять ту саму задачу кілька разів;
-- 2) розбираю JSON: прості поля й кастомні поля (Type, State, ...);
-- 3) імена людей не переношу: замість них хеш (псевдонімізація);
-- 4) текст опису теж не переношу, лише його довжину й прості ознаки.

-- table: silver.issues
CREATE OR REPLACE TABLE silver.issues AS
WITH latest AS (
    SELECT * EXCLUDE (rn) FROM (
        SELECT *, row_number() OVER (PARTITION BY issue_id
                                     ORDER BY updated_at DESC, loaded_at DESC) AS rn
        FROM bronze.issues_raw)
    WHERE rn = 1
),
cf AS (   -- кастомні поля: один рядок на (задача, поле)
    SELECT issue_id, f.name AS name, f.value AS value
    FROM (SELECT issue_id,
                 unnest(from_json(raw -> 'customFields',
                                  '[{"name": "VARCHAR", "value": "JSON"}]')) AS f
          FROM latest)
),
cfp AS (  -- розгортаю потрібні поля в стовпці
    SELECT issue_id,
           max(CASE WHEN name = 'Type'     THEN value ->> 'name' END) AS issue_type,
           max(CASE WHEN name = 'State'    THEN value ->> 'name' END) AS state,
           max(CASE WHEN name = 'Severity' THEN value ->> 'name' END) AS severity,
           max(CASE WHEN name = 'Assignee' THEN value ->> 'name' END) AS assignee_name,
           max(CASE WHEN name = 'Subsystems' THEN CAST(value AS VARCHAR) END) AS subsystems_json,
           max(CASE WHEN name = 'Affected versions'
                    THEN json_array_length(value) END) AS n_affected_versions
    FROM cf
    GROUP BY issue_id
)
SELECT
    l.issue_id,
    l.id_readable,
    l.project,
    trim(l.raw ->> 'summary')                                   AS summary,
    length(coalesce(l.raw ->> 'description', ''))               AS description_len,
    coalesce(l.raw ->> 'description', '') LIKE '%```%'          AS has_code_block,
    regexp_matches(coalesce(l.raw ->> 'description', ''),
                   '(Exception|Error):|\n\s*at [a-zA-Z_$][\w$.]*\(')  AS has_stacktrace,
    make_timestamp(CAST(l.raw ->> 'created'  AS BIGINT) * 1000) AS created_at,
    make_timestamp(CAST(l.raw ->> 'updated'  AS BIGINT) * 1000) AS updated_at,
    make_timestamp(CAST(l.raw ->> 'resolved' AS BIGINT) * 1000) AS resolved_at,
    CAST(l.raw ->> 'votes' AS INTEGER)                          AS votes,
    CAST(l.raw ->> 'commentsCount' AS INTEGER)                  AS comments_count,
    md5(l.raw -> 'reporter' ->> 'id')                           AS reporter_key,
    CASE WHEN c.assignee_name IS NOT NULL THEN md5(c.assignee_name) END AS assignee_key,
    coalesce(c.issue_type, 'Unknown')                           AS issue_type,
    coalesce(c.state, 'Unknown')                                AS state,
    coalesce(c.severity, 'Not set')                             AS severity,
    coalesce(list_transform(from_json(c.subsystems_json, '[{"name": "VARCHAR"}]'),
                            lambda x: x.name), [])                   AS subsystems,
    coalesce(c.n_affected_versions, 0)                          AS n_affected_versions,
    coalesce(list_sum(list_transform(
        from_json(l.raw -> 'links', '[{"issues": ["JSON"]}]'),
        lambda x: len(x.issues))), 0)                                AS n_links,
    list_transform(from_json(l.raw -> 'tags', '[{"name": "VARCHAR"}]'), lambda x: x.name) AS tags
FROM latest l
LEFT JOIN cfp c USING (issue_id);

-- похідні поля: як задачу закрито і скільки днів це зайняло
-- table: silver.issues_resolution
CREATE OR REPLACE TABLE silver.issues_resolution AS
SELECT
    issue_id,
    CASE
        WHEN resolved_at IS NULL THEN 'open'
        WHEN state = 'Fixed' THEN 'fixed'
        ELSE 'closed_other'          -- Obsolete, Duplicate, Declined, ...
    END AS resolution_kind,
    CASE WHEN resolved_at IS NOT NULL
         THEN date_diff('second', created_at, resolved_at) / 86400.0 END AS resolution_days
FROM silver.issues;

-- міст задача-підсистема (у задачі може бути кілька підсистем)
-- table: silver.issue_subsystem
CREATE OR REPLACE TABLE silver.issue_subsystem AS
SELECT issue_id, unnest(subsystems) AS subsystem
FROM silver.issues
WHERE len(subsystems) > 0;
