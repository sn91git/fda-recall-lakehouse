# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Bronze: raw enforcement reports
# MAGIC One row per report exactly as delivered by openFDA, plus source file and ingest timestamp.
# MAGIC The bulk file is a full snapshot, so bronze is a full refresh (overwrite).

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

from recalls.transforms import read_raw

dbutils.widgets.text("catalog", "fda_recall_analysis")
dbutils.widgets.text("schema", "fda_recalls")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
RAW_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/raw"
BRONZE = f"{CATALOG}.{SCHEMA}.bronze_drug_enforcement"

# COMMAND ----------

bronze = read_raw(spark, f"{RAW_DIR}/*.json")

(
    bronze.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(BRONZE)
)

spark.sql(f"COMMENT ON TABLE {BRONZE} IS 'openFDA drug enforcement reports, raw (bronze). Full refresh from bulk download.'")
print(f"{BRONZE}: {spark.table(BRONZE).count():,} rows")

# COMMAND ----------

display(spark.table(BRONZE).limit(10))