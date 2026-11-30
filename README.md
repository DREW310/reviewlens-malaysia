# ReviewLens Malaysia

ReviewLens helps product and support teams analyse mobile app feedback, identify recurring complaints, and prioritise negative reviews.

![ReviewLens sample analysis](reports/figures/application.jpg)

## What it does

The main workflow is batch review analysis. Upload a CSV, inspect the sentiment distribution and complaint areas, review the most urgent negative feedback, then download the analysed rows. A small single-review form is available for quick checks.

The CSV accepts four fields:

| Column | Required | Description |
| --- | --- | --- |
| `text` | Yes | Review text, up to 5,000 characters |
| `app_name` | No | App or product name |
| `review_date` | No | ISO date such as `2026-11-29` |
| `thumbs_up_count` | No | Non-negative helpfulness count |

ReviewLens assigns temporary row numbers. Source review IDs and usernames are neither required nor returned.

## Architecture

```mermaid
flowchart TB
    subgraph Training["1. Offline model build"]
        direction LR
        A[Private labelled data] --> B[Group-aware split]
        B --> C[Compare three models]
        C --> D[(Saved model)]
    end

    subgraph Application["2. Batch review analysis"]
        direction LR
        E[CSV or JSON] --> F[Streamlit]
        F -->|HTTP| G[FastAPI loads saved model]
        G --> H[Predictions and summaries]
        H --> I[Dashboard and CSV]
    end

    Training ~~~ Application
```

FastAPI is the only inference source. Streamlit sends CSV and JSON requests over HTTP and does not load the model itself. For full reviews, the service predicts each sentence, averages the class probabilities, and keeps the sentence with the highest negative probability as supporting evidence.

## Verified model results

The benchmark contains 540 English review sentences from 476 original reviews. Review groups are kept intact across all partitions.

| Split | Rows | Review groups | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 345 | 305 | 115 | 115 | 115 |
| Validation | 87 | 76 | 29 | 29 | 29 |
| Test | 108 | 95 | 36 | 36 | 36 |

There are zero shared review groups between train, validation, and test.

| Test metric | Result |
| --- | ---: |
| Macro-F1 | 0.7740 |
| Review-group bootstrap 95% CI | 0.6925–0.8459 |
| Accuracy | 0.7778 |
| Negative F1 | 0.7246 |
| Neutral F1 | 0.7143 |
| Positive F1 | 0.8831 |
| Test rows | 108 |
| Test review groups | 95 |
| Model artifact size | 50,826 bytes (49.6 KiB) |
| Single-review latency, median | 0.8065 ms |
| 100-review batch latency, median | 3.1508 ms |

The selected model is TF-IDF with a Linear SVM and sigmoid calibration. On the grouped validation set, its macro-F1 was 0.8517, compared with 0.8070 for Logistic Regression and 0.1667 for the most-frequent baseline. The SVM base model and calibration data also use disjoint review groups.

![Grouped validation model comparison](reports/figures/model_comparison.png)

Latency was measured locally on Apple Silicon with Python 3.12.16. The benchmark used 100 single-review repetitions, 30 batch repetitions, and 10 model-loading repetitions. Machine-specific timings are stored in [`reports/benchmark.json`](reports/benchmark.json).

![Grouped test confusion matrix](reports/figures/confusion_matrix.png)

## Example output

For the synthetic input `Payment failed twice and support has not replied.`, the saved model returned:

```json
{
  "label": "negative",
  "confidence": 0.502952,
  "probabilities": {
    "negative": 0.502952,
    "neutral": 0.243930,
    "positive": 0.253118
  },
  "most_negative_sentence": "Payment failed twice and support has not replied."
}
```

The complaint taxonomy is rule-based. Negative reviews are assigned to payment or transaction, login or account, transfer, app performance, customer support, or other. The priority score combines negative probability with optional helpfulness and recency signals. It is a triage aid, not a measure of business impact.

## Quick start

### Docker Compose

```bash
docker compose up --build
```

- API documentation: <http://localhost:8000/docs>
- Streamlit dashboard: <http://localhost:8501>

Stop both services with:

```bash
docker compose down
```

### Local Python

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
uv run uvicorn reviewlens.api:app --host 0.0.0.0 --port 8000
```

In a second terminal:

```bash
REVIEWLENS_API_URL=http://localhost:8000 \
  uv run streamlit run src/reviewlens/dashboard.py --server.port 8501
```

## API usage

Predict one review:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Login keeps looping after verification."}'
```

Predict a small JSON batch:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"reviews":[{"text":"Payment was quick."},{"text":"The app keeps crashing."}]}'
```

Analyse a CSV:

```bash
curl -X POST http://localhost:8000/api/v1/analyse \
  -F 'file=@data/sample/reviews_example.csv'
```

## Training and verification

The private modelling table is excluded from Git. With an authorised audited source file, the local workflow is:

```bash
uv run reviewlens-prepare-data --source <private-audited-source.csv>
uv run reviewlens-train
uv run reviewlens-evaluate
uv run reviewlens-benchmark
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Model selection uses only the training and validation partitions. `reviewlens-evaluate` is the separate final test command.

## Project structure

```text
artifacts/                 Saved pipeline and safe model metadata
data/sample/               Synthetic CSV for trying the application
reports/                   Aggregate metrics, figures, and local benchmark
src/reviewlens/
  api.py                   FastAPI routes and model startup
  service.py               Batch analysis and response assembly
  inference.py             Saved-model and sentence aggregation logic
  schemas.py               Request and response contracts
  dashboard.py             Streamlit HTTP client
  data.py                  Private-table preparation and validation
  split.py                 Group-aware train/validation/test split
  train.py                 Compact model comparison and fitting
  evaluate.py              Final grouped test evaluation
  complaints.py            Rule-based complaint taxonomy
  priority.py              Transparent negative-review ordering
  benchmark.py             Local loading and inference timing
tests/                     Focused unit and API tests
```

## Data source and provenance

The model was developed from a small, balanced set of manually audited English Google Play review sentences. Raw reviews, usernames, original review IDs, audit records, and the private modelling table are not included in this repository. The public sample CSV is synthetic.

The initial manual labels were created collaboratively; the data pipeline, evaluation, model serving, dashboard, tests, and container setup in this repository were rebuilt independently.

The private modelling table replaces each original review ID with a one-way hash. That hash is used only to keep sentences from the same review in one split.

## Limitations

- The manually audited benchmark is balanced and does not represent natural review traffic.
- The labelled dataset is small, so the test confidence interval is wide.
- The model and preprocessing focus on English-language feedback.
- Complaint areas come from readable keyword rules, not a separately trained model.
