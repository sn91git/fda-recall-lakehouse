# FDA drug recall lakehouse

A small medallion pipeline on Databricks that turns US FDA drug recall enforcement reports into
analysis-ready Delta tables. The interesting step is in silver: free-text recall reasons are
classified by an LLM, and the output is accepted only if it passes a Pydantic schema, including a
check that the cited evidence really appears in the source text.

Personal learning project, built on Databricks Free Edition (November 2026).

```mermaid
flowchart LR
    A[openFDA bulk JSON<br/>UC volume] --> B[bronze_drug_enforcement<br/>raw reports]
    B --> C[silver_recalls<br/>typed, de-duplicated]
    C --> D{LLM extraction<br/>+ Pydantic validation}
    D -->|valid| E[silver_recall_extractions]
    D -->|invalid after retries| F[silver_extraction_errors<br/>quarantine]
    C --> G[gold tables]
    E --> G
    F --> G
```

## Tables

| Layer  | Table | What it holds |
|--------|-------|---------------|
| Bronze | `bronze_drug_enforcement` | One row per report as delivered, plus `_source_file` and `_ingested_at`. Full refresh: the bulk file is a complete snapshot. |
| Silver | `silver_recalls` | Trimmed strings, parsed dates, latest report per `recall_number`, `classification_level`, `recall_year`, `reason_hash`. |
| Silver | `silver_recall_extractions` | Root cause, contaminant, dosage form, sterility, evidence span, confidence, plus model, prompt version and attempt count. |
| Silver | `silver_extraction_errors` | Failed extractions with the error and the raw model response. |
| Gold   | `gold_recalls_by_year` | Volume, severity, share voluntary, days from initiation to report. |
| Gold   | `gold_root_cause_trends` | Root causes per year and classification. |
| Gold   | `gold_firm_profile` | Per firm: recalls, Class I count, most common root cause. |
| Gold   | `gold_extraction_quality` | Success rate, average retries, confidence and share of `other`, per model and prompt version. |

## The extraction step

`src/recalls/` holds plain Python with no Databricks dependencies, so it is unit-tested locally:

- **`schema.py`**: `RecallExtraction` with closed category sets (`Literal`), bounded confidence and
  `extra="forbid"`. A validator checks that `evidence` is a verbatim span of `reason_for_recall`.
  A cross-field rule rejects a sterility root cause on a product marked non-sterile.
- **`extractor.py`**: calls any OpenAI-compatible client. Invalid JSON or schema errors are sent back to
  the model as a repair turn. Rate limits, 5xx errors and timeouts back off exponentially. Other 4xx
  errors fail fast. Anything still invalid is returned as a failure so it can be quarantined instead of dropped.
- **Incremental and versioned**: a recall is sent only if no extraction exists for its current
  `reason_hash` and `PROMPT_VERSION`. Re-runs are free unless the text or the prompt changes, and a prompt
  change re-processes everything under the new version.
- **No external API key**: the notebook uses the workspace's own Foundation Model API endpoints.

## Run it

1. Create a Databricks Free Edition workspace and add this repo under **Workspace → Create → Git folder**.
2. Run `notebooks/00_setup`. It creates `workspace.fda_recalls` and a `raw` volume, tries to download the
   openFDA file, and lists the serving endpoints. If the download is blocked, download
   `drug-enforcement-0001-of-0001.json.zip` from [openFDA](https://open.fda.gov/apis/drug/enforcement/download/),
   unzip it and upload the JSON to the volume.
3. Run `01_bronze_ingest` and then `02_silver_clean`.
4. Run `03_silver_llm_extract`. Set the `endpoint` widget to a chat model from the list in step 2.
   `batch_size` defaults to 200, and you can re-run to process the next batch.
5. Run `04_gold_marts`.
6. Optional: chain notebooks 01 to 04 as a Databricks Job.

Local tests:

```bash
pip install -r requirements-dev.txt   # needs Java for PySpark
pytest
```

## Design notes and limits

- The LLM calls run on the driver in a small thread pool. That is fine at hundreds of rows. At larger
  scale I'd move them to `ai_query()` batch inference or a pandas UDF, and add a cost budget per run.
- Bronze is a full refresh because openFDA publishes complete snapshots. An incremental source would
  use Auto Loader and Lakeflow Declarative Pipelines with expectations instead of notebook asserts.
- The transforms use only PySpark and Delta, so they would port to a Microsoft Fabric lakehouse
  notebook. Only table names and the LLM client would need to change.
- Root-cause labels come from a model, not from FDA. They are useful for trends but are not an
  official classification. A small hand-labelled sample to measure accuracy is the obvious next step.

## Results

<!-- After running: add row counts, extraction success rate from gold_extraction_quality,
     and a screenshot of the root-cause chart. -->

## Data

[openFDA drug enforcement reports](https://open.fda.gov/apis/drug/enforcement/), public domain US
government data. `tests/fixtures/` contains synthetic records in the same shape, not real FDA data.
