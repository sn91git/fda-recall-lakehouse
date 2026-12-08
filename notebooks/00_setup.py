# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 · Setup
# MAGIC Creates the catalog (if allowed), the schema and a Unity Catalog volume for raw files, tries to download the
# MAGIC openFDA drug enforcement bulk file, and lists the LLM endpoints available in this workspace.

# COMMAND ----------

dbutils.widgets.text("catalog", "fda_recall_analysis")
dbutils.widgets.text("schema", "fda_recalls")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
RAW_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/raw"

# COMMAND ----------

try:
    spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
except Exception as e:
    raise RuntimeError(
        f"Catalog '{CATALOG}' does not exist and could not be created ({type(e).__name__}). "
        "Set the catalog widget to a catalog you can write to (on Free Edition: workspace)."
    ) from e
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")
print("Raw volume:", RAW_DIR)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Get the data
# MAGIC Free Edition only allows outbound traffic to some domains, so the automatic download may be blocked.
# MAGIC If it is: download `drug-enforcement-0001-of-0001.json.zip` from
# MAGIC https://open.fda.gov/apis/drug/enforcement/download/ on your laptop, unzip it, and upload the `.json`
# MAGIC via **Catalog → your catalog (default `fda_recall_analysis`) → fda_recalls → Volumes → raw → Upload to this volume**.

# COMMAND ----------

import io
import os
import zipfile

import requests

URL = "https://download.open.fda.gov/drug/enforcement/drug-enforcement-0001-of-0001.json.zip"

existing = [f for f in os.listdir(RAW_DIR) if f.endswith(".json")]
if existing:
    print("Already have:", existing)
else:
    try:
        resp = requests.get(URL, timeout=60)
        resp.raise_for_status()
        zipfile.ZipFile(io.BytesIO(resp.content)).extractall(RAW_DIR)
        print("Downloaded:", os.listdir(RAW_DIR))
    except Exception as e:
        print(f"Automatic download failed ({type(e).__name__}: {e}).\nUpload the file manually as described above.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Available LLM endpoints
# MAGIC Pick a chat model from this list for the `endpoint` widget in notebook 03.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
for ep in w.serving_endpoints.list():
    task = getattr(ep, "task", None)
    print(f"{ep.name:55s} {task or ''}")
