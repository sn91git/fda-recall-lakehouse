# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 · Silver: LLM extraction of recall root causes
# MAGIC Sends `reason_for_recall` + `product_description` to a Databricks-hosted LLM and accepts the answer only
# MAGIC if it validates against a Pydantic schema (closed categories, bounded confidence, evidence copied
# MAGIC verbatim from the source). Invalid output gets a repair retry; anything still failing goes to a
# MAGIC quarantine table with the raw response and error.
# MAGIC
# MAGIC **Incremental:** only recalls without an extraction for the current `reason_hash` + `prompt_version`
# MAGIC are sent, so re-running costs nothing unless the text or the prompt changed.

# COMMAND ----------

# MAGIC %pip install -q "openai>=1.40" "pydantic>=2.6"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql import types as T

from recalls.extractor import extract_batch
from recalls.schema import PROMPT_VERSION

dbutils.widgets.text("catalog", "fda_recall_analysis")
dbutils.widgets.text("schema", "fda_recalls")
dbutils.widgets.text("endpoint", "databricks-gpt-oss-20b")
dbutils.widgets.text("batch_size", "200")
dbutils.widgets.text("max_workers", "4")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT = dbutils.widgets.get("endpoint")
BATCH_SIZE = int(dbutils.widgets.get("batch_size"))
MAX_WORKERS = int(dbutils.widgets.get("max_workers"))

SILVER = f"{CATALOG}.{SCHEMA}.silver_recalls"
EXTRACTIONS = f"{CATALOG}.{SCHEMA}.silver_recall_extractions"
ERRORS = f"{CATALOG}.{SCHEMA}.silver_extraction_errors"

# COMMAND ----------

# MAGIC %md
# MAGIC ### Tables

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {EXTRACTIONS} (
  recall_number      STRING NOT NULL,
  reason_hash        STRING,
  root_cause         STRING,
  contaminant        STRING,
  dosage_form        STRING,
  is_sterile_product BOOLEAN,
  evidence           STRING,
  confidence         DOUBLE,
  attempts           INT,
  model              STRING,
  prompt_version     STRING,
  extracted_at       TIMESTAMP
) COMMENT 'LLM-extracted recall root causes, schema-validated (silver)'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ERRORS} (
  recall_number  STRING,
  reason_hash    STRING,
  error          STRING,
  raw_response   STRING,
  attempts       INT,
  model          STRING,
  prompt_version STRING,
  failed_at      TIMESTAMP
) COMMENT 'Quarantine: extractions that failed validation or the API call'
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### LLM client + smoke test
# MAGIC Uses the workspace's own serving endpoints, so no external API key is needed.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
try:
    client = w.serving_endpoints.get_open_ai_client()
except Exception:
    from openai import OpenAI

    token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
    client = OpenAI(api_key=token, base_url=f"{w.config.host}/serving-endpoints")

reply = client.chat.completions.create(
    model=ENDPOINT, messages=[{"role": "user", "content": "Reply with the single word OK."}], max_tokens=5
)
print(ENDPOINT, "->", reply.choices[0].message.content)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Select the next batch (newest first, not yet extracted)

# COMMAND ----------

done = spark.table(EXTRACTIONS).filter(F.col("prompt_version") == PROMPT_VERSION).select("recall_number", "reason_hash")

todo = (
    spark.table(SILVER)
    .filter(F.col("reason_for_recall").isNotNull())
    .join(done, ["recall_number", "reason_hash"], "left_anti")
    .orderBy(F.col("report_date").desc())
    .limit(BATCH_SIZE)
    .select("recall_number", "reason_hash", "reason_for_recall", "product_description")
)

rows = [r.asDict() for r in todo.collect()]
print(f"{len(rows)} recalls to extract")

# COMMAND ----------

results = extract_batch(client, ENDPOINT, rows, max_workers=MAX_WORKERS)
now = datetime.now(timezone.utc)
ok = [r for r in results if r.ok]
failed = [r for r in results if not r.ok]
print(f"valid: {len(ok)}  failed: {len(failed)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write: MERGE valid rows, append failures to quarantine

# COMMAND ----------

extraction_schema = spark.table(EXTRACTIONS).schema
error_schema = spark.table(ERRORS).schema

if ok:
    ok_rows = [
        (
            r.recall_number, r.reason_hash,
            r.extraction["root_cause"], r.extraction["contaminant"], r.extraction["dosage_form"],
            r.extraction["is_sterile_product"], r.extraction["evidence"], float(r.extraction["confidence"]),
            r.attempts, r.model, r.prompt_version, now,
        )
        for r in ok
    ]
    spark.createDataFrame(ok_rows, extraction_schema).createOrReplaceTempView("new_extractions")
    spark.sql(f"""
        MERGE INTO {EXTRACTIONS} t
        USING new_extractions s
        ON t.recall_number = s.recall_number
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)

if failed:
    err_rows = [
        (r.recall_number, r.reason_hash, r.error, r.raw_response, r.attempts, r.model, r.prompt_version, now)
        for r in failed
    ]
    spark.createDataFrame(err_rows, error_schema).write.mode("append").saveAsTable(ERRORS)

# COMMAND ----------

display(spark.table(EXTRACTIONS).orderBy(F.col("extracted_at").desc()).limit(20))

# COMMAND ----------

display(spark.table(ERRORS).orderBy(F.col("failed_at").desc()).limit(20))