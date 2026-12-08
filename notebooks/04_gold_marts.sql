-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 04 · Gold: analysis-ready tables
-- MAGIC Business-level aggregates for dashboards. Change the `USE` line if you used another catalog or schema.

-- COMMAND ----------

USE fda_recall_analysis.fda_recalls;

-- COMMAND ----------

-- Recall volume and severity per year (all recalls, no LLM needed)
CREATE OR REPLACE TABLE gold_recalls_by_year
COMMENT 'Drug recalls per year and FDA classification'
AS
SELECT
  recall_year,
  classification,
  count(*)                                                   AS n_recalls,
  count(DISTINCT recalling_firm)                             AS n_firms,
  round(avg(CASE WHEN voluntary_mandated LIKE 'Voluntary%' THEN 1 ELSE 0 END), 3) AS share_voluntary,
  round(avg(datediff(report_date, recall_initiation_date)), 1) AS avg_days_initiation_to_report
FROM silver_recalls
WHERE recall_year IS NOT NULL
GROUP BY recall_year, classification;

-- COMMAND ----------

-- Root causes over time (recalls that have an LLM extraction)
CREATE OR REPLACE TABLE gold_root_cause_trends
COMMENT 'Recall root causes per year and classification, from schema-validated LLM extraction'
AS
SELECT
  r.recall_year,
  r.classification,
  e.root_cause,
  count(*)                    AS n_recalls,
  round(avg(e.confidence), 3) AS avg_self_reported_confidence
FROM silver_recalls r
JOIN silver_recall_extractions e
  ON r.recall_number = e.recall_number AND r.reason_hash = e.reason_hash
GROUP BY r.recall_year, r.classification, e.root_cause;

-- COMMAND ----------

-- Per-firm profile: volume, severity and most common root cause
CREATE OR REPLACE TABLE gold_firm_profile
COMMENT 'Recall profile per recalling firm'
AS
WITH firm_causes AS (
  SELECT r.recalling_firm, e.root_cause, count(*) AS n
  FROM silver_recalls r
  JOIN silver_recall_extractions e ON r.recall_number = e.recall_number AND r.reason_hash = e.reason_hash
  GROUP BY r.recalling_firm, e.root_cause
),
top_cause AS (
  SELECT recalling_firm, max_by(root_cause, n) AS top_root_cause
  FROM firm_causes
  GROUP BY recalling_firm
)
SELECT
  r.recalling_firm,
  count(*)                                         AS n_recalls,
  sum(CASE WHEN r.classification_level = 1 THEN 1 ELSE 0 END) AS n_class_i,
  min(r.recall_initiation_date)                    AS first_recall,
  max(r.recall_initiation_date)                    AS latest_recall,
  t.top_root_cause
FROM silver_recalls r
LEFT JOIN top_cause t USING (recalling_firm)
GROUP BY r.recalling_firm, t.top_root_cause;

-- COMMAND ----------

-- Pipeline observability: how well the extraction step is doing
CREATE OR REPLACE TABLE gold_extraction_quality
COMMENT 'Extraction success rate, retries and self-reported confidence for the current extractions, per model and prompt version'
AS
WITH ok AS (
  SELECT model, prompt_version, count(*) AS n_ok,
         avg(attempts) AS avg_attempts, avg(confidence) AS avg_self_reported_confidence,
         avg(CASE WHEN root_cause = 'other' THEN 1 ELSE 0 END) AS share_other
  FROM silver_recall_extractions GROUP BY model, prompt_version
),
bad AS (
  -- failures that were later fixed by a re-run don't count
  SELECT model, prompt_version, count(DISTINCT recall_number) AS n_failed
  FROM silver_extraction_errors
  WHERE recall_number NOT IN (SELECT recall_number FROM silver_recall_extractions)
  GROUP BY model, prompt_version
)
SELECT
  coalesce(ok.model, bad.model)                   AS model,
  coalesce(ok.prompt_version, bad.prompt_version) AS prompt_version,
  coalesce(n_ok, 0)                               AS n_ok,
  coalesce(n_failed, 0)                           AS n_failed,
  round(coalesce(n_ok, 0) / (coalesce(n_ok, 0) + coalesce(n_failed, 0)), 3) AS success_rate,
  round(avg_attempts, 2)                          AS avg_attempts,
  round(avg_self_reported_confidence, 3)                        AS avg_self_reported_confidence,
  round(share_other, 3)                           AS share_other
FROM ok FULL OUTER JOIN bad
  ON ok.model = bad.model AND ok.prompt_version = bad.prompt_version;

-- COMMAND ----------

SELECT * FROM gold_extraction_quality;

-- COMMAND ----------

SELECT root_cause, sum(n_recalls) AS n
FROM gold_root_cause_trends
GROUP BY root_cause
ORDER BY n DESC;
