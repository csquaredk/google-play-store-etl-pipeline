# Google Play Review ETL Pipeline

This Python and SQLite project supplies review data for an AI sentiment analysis platform. It preserves the original text, flags reviews for analysis, and records which reviews each ingestion run adds.

## Source selection and results

Candidate sources were assessed on accessibility, data quality, and relevance to product questions. The evaluation compared the same 20 apps across Google Play and the App Store, sampling 500 reviews per app per store. Google Play was selected for the prototype: its review IDs support repeat ingestion, and its text, ratings, and timestamps support quality checks before modeling.

- **Data quality.** In the 10,000-review Android sample, 30.2% of reviews had at most two words or repeated earlier text. Excluding them shifted the mean rating from 3.47 to 3.03, illustrating why analysts need access to the full sample alongside a filtered subset.
- **Repeat ingestion.** After a 20,000-review baseline, a second pull of 20,000 records added 13 unseen reviews and skipped 19,987 existing IDs.
- **Retail application.** A follow-up analysis of public archives covering 11 shopping apps surfaced complaints about missing size filters and delays returning to search results. Both suggest testing whether shoppers can open a product, return to their results, and continue comparing items.

---

## Pipeline

1. **Extract.** The optional Google Play adapter reads a bounded number of pages, respects the configured interval between requests, and stops on errors. Live collection requires permitted access and explicit CLI options.
2. **Transform.** The pipeline retains each first-seen review's original text and computes word count, language, and repeated normalized text within each app. The `high_information_reviews` view selects English reviews of at least three words whose normalized text is unique within the app. The `raw_reviews` view includes all stored reviews.
3. **Load.** SQLite links each review to its app and ingestion batch. A unique store review ID prevents duplicate inserts on reruns. Batch records track requested, received, inserted, and skipped counts. Repeated pulls can capture new IDs inside the requested window. They do not track edits or guarantee coverage between runs.

![Example batch telemetry](assets/telemetry_summary.png)

## Offline quick start

From the repository root, using Python 3.13:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python android_pipeline.py --help
```

The tests use fixtures and temporary databases. To inspect an existing pipeline database, run `query_database.py --db PATH`. For older databases, `android_pipeline.py --rebuild-quality --db PATH` backs up the database before recomputing quality flags.

## Feedback analysis

[feedback_poc.py](feedback_poc.py) prepares a blinded review sample and trains a TF-IDF sentiment baseline using star ratings as proxy labels. Training and evaluation use separate time periods. The [annotation guide](reports/annotation_guide.md) defines the independent text-labeling procedure. With a compatible, authorized local database containing both apps, run:

```bash
.venv/bin/python feedback_poc.py prepare --db data/play_store.db --apps Amazon eBay --out outputs/retail
.venv/bin/python feedback_poc.py train --db data/play_store.db --apps Amazon eBay --out outputs/retail
```

The [research scripts](audit/) include the [cross-store comparison](audit/source_panel.py), [retail topic analysis](audit/expanded_retail.py), and [refund and pickup classifiers](audit/aftersales_model.py). These experiments use local snapshots, annotations, and model artifacts. Only the offline test suite can be run without supplying research inputs. Historical notebooks and a batch telemetry example are included for context.
