# Diabetes Risk Prediction API

A machine learning model-serving project that exposes a diabetes-risk prediction pipeline through a **FastAPI REST API**. It demonstrates how to accept structured input, validate requests, return predictions, and keep an audit record of API activity.

> **Educational project only.** This API is not a medical device and must not be used for diagnosis, screening, treatment, or health decisions.

**Tech stack:** Python · FastAPI · scikit-learn · Pydantic · SQLite · pytest

## Project overview

The API accepts a patient's age, gender, and 14 yes/no symptom responses. It sends valid input to a scikit-learn pipeline and returns a predicted class with model probabilities.

Key features:
- **ML model serving:** exposes a Random Forest classification pipeline through `POST /predict`.
- **Input validation:** checks required fields, data types, allowed values, and age range before prediction.
- **Prediction response:** returns a prediction, class probabilities, and a unique request ID.
- **Automatic audit logging:** records successful and failed prediction requests in SQLite.
- **Privacy-conscious logging:** stores request metadata, not the patient's questionnaire answers.

## How it works

```mermaid
flowchart LR
    A[Client sends JSON] --> B[FastAPI validates input]
    B -->|Valid| C[Scikit-learn pipeline]
    C --> D[Prediction response]
    B -->|Invalid| E[HTTP 422 response]
    D --> F[SQLite audit log]
    E --> F
```

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/predict` | Validate input and return a diabetes-risk prediction |
| `GET` | `/health` | Check whether the API and model are ready |

FastAPI's interactive API documentation is available at `/docs` when the application is running.

## Example request

The request contains 16 fields: `age`, `gender`, and 14 symptom responses using `Yes` or `No`.

Use the complete sample request in [`examples/valid_request.json`](examples/valid_request.json).

## Example response

The response includes a generated request ID, a predicted class, class probabilities, and an educational-use disclaimer.

```json
{
  "request_id": "<generated-request-id>",
  "prediction": "<Positive-or-Negative>",
  "probabilities": {
    "Negative": "<model probability>",
    "Positive": "<model probability>"
  },
  "disclaimer": "Educational demonstration only; not a medical diagnosis or screening tool."
}
```

The values above show the response structure only; they are not measured model results.

## Input validation and audit logging

Invalid requests are rejected before reaching the model. For example, the API rejects missing fields, unexpected fields, unsupported values, and ages outside 1–120.

| Request outcome | HTTP status | What is recorded |
| --- | ---: | --- |
| Prediction completed | `200` | Request ID, UTC timestamp, outcome, predicted class |
| Invalid input | `422` | Request ID, UTC timestamp, validation error category |
| Prediction error | `500` | Request ID, UTC timestamp, inference error category |

The SQLite audit table does **not** store raw questionnaire answers. Use `python audit_report.py` to inspect the latest audit records locally.

## Model training and evaluation

The training script uses the **Early Stage Diabetes Risk Prediction dataset (UCI dataset ID 529)**.

Training workflow:
1. Download the dataset from the UCI Machine Learning Repository.
2. Clean the feature names and prepare the input columns.
3. Apply one-hot encoding to categorical features.
4. Train a Random Forest classifier using a stratified 80/20 train-test split.
5. Save the trained pipeline and evaluation report in the `models/` folder.

Run `python train_model.py` to create:
- `models/diabetes_pipeline.joblib` — the trained preprocessing and prediction pipeline.
- `models/training_metrics.json` — test accuracy and classification metrics.

**Current results status:** the trained UCI model and its evaluation metrics are not included in this repository. No accuracy score is claimed here. The model and metrics are generated when the training script is run with internet access.

## Testing

The project includes four automated tests covering:
- Successful prediction and probability output.
- Validation errors and their audit records.
- Rejection of unexpected input fields.
- The health endpoint.

**Test note:** the four tests passed using a locally generated synthetic test model. They verify API behavior and SQLite logging; they do not measure the predictive performance of a model trained on the UCI dataset.

Run the tests with:

```bash
python -m pytest -q
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/duaajaved321/ML-Model-Served-via-FastAPI-with-Automatic-Logging.git
cd ML-Model-Served-via-FastAPI-with-Automatic-Logging
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Train the model

This step requires internet access to download UCI dataset 529.

```bash
python train_model.py
```

### 4. Start the API

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` to explore and test the API.

### 5. View the audit log

After sending requests, run:

```bash
python audit_report.py
```

## Project structure

```text
app.py                 FastAPI endpoints and prediction logic
schema.py              Request fields and validation rules
database.py            SQLite audit logging
train_model.py         Dataset download, model training, and evaluation
audit_report.py        Prints recent audit records
examples/              Sample valid and invalid requests
tests/                 Automated API tests
requirements.txt       Project dependencies
models/                Generated model and metrics (after training)
```

## Dataset

Early Stage Diabetes Risk Prediction Dataset, UCI Machine Learning Repository (dataset ID 529).

- DOI: [10.24432/C5VG8H](https://doi.org/10.24432/C5VG8H)
- License: CC BY 4.0

The dataset was collected through questionnaires at a hospital in Bangladesh. It is small and has limitations, so results from this dataset should not be treated as evidence of real-world clinical performance.

## Limitations

- This is an educational demonstration, not a validated medical or screening tool.
- The dataset is small and may not represent other populations or healthcare settings.
- A single train-test split cannot establish reliable real-world performance.
- Returned probabilities are not calibrated clinical risk estimates.
- SQLite is suitable for this small project, not a high-traffic distributed service.
- A production system would also need authentication, secure deployment, monitoring, and clear data-retention policies.