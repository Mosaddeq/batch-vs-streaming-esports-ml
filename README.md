# Real-Time Win Probability Prediction in Esports Using Batch and Streaming Machine Learning Architectures

## Project Overview

The post-dissertation Dockerized Spark standalone cluster is documented in
[the cluster runbook](infra/spark/README.cluster.md). The original host-based
`spark-submit` workflow below remains available. Current implementation and
validation status are recorded in [the development handoff](SPARK_DOCKER_HANDOFF.md).
Containerized FastAPI, Streamlit, and replay producer commands are in
[the serving runbook](infra/serving/README.md). The host commands below remain available.
The separate [Airflow batch runbook](infra/airflow/README.md) covers a manually
triggered sample DAG and explicit full Silver/Gold processing without training.
Airflow, serving, Spark, Kafka, and Cassandra use separate Compose projects.
The deployed model is mounted read only by serving and is not a batch startup output.

This project implements a real-time win probability prediction system for professional Valorant esports matches. It combines offline batch machine learning with a streaming inference architecture.

The batch layer processes historical Valorant match data, performs preprocessing and feature engineering, trains candidate machine learning models, and saves the final model artifacts. The streaming layer simulates live match events round by round, sends them through Kafka, applies the trained model using Spark Structured Streaming, stores predictions in Cassandra, and serves the results through FastAPI and a Streamlit dashboard.

The main objective is to demonstrate how a machine learning model can be integrated into a distributed real-time analytics pipeline rather than only evaluated as an offline notebook experiment.

---

## High-Level Architecture

```text
Batch Layer:
Raw SQLite Data
    -> Preprocessing
    -> Feature Engineering
    -> Model Training
    -> Saved Model Artifacts

Streaming and Serving Layer:
Python Producer
    -> Kafka
    -> Spark Structured Streaming
    -> ML Model Inference
    -> Cassandra
    -> FastAPI
    -> Streamlit Dashboard
```

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Raw data storage | SQLite | Original Valorant match dataset |
| Batch processing | Python, Pandas | Data extraction, cleaning, feature engineering |
| Machine learning | Scikit-learn, XGBoost | Model training and comparison |
| Message broker | Apache Kafka | Streams simulated match events |
| Stream processing | Apache Spark Structured Streaming | Consumes Kafka events and applies model inference |
| Serving database | Apache Cassandra | Stores live prediction outputs |
| API layer | FastAPI | Provides current match, history, custom fetch, and explanation endpoints |
| Dashboard | Streamlit | Displays live win probability updates |
| Infrastructure | Docker Compose | Runs Kafka, Cassandra, Spark, and serving as separate stacks |

---

## Repository Structure

```text
.
├── artifacts/
│   ├── winprob_pipeline.joblib
│   ├── winprob_model.joblib
│   ├── feature_cols.json
│   ├── model_metadata.json
│   ├── model_comparison.csv
│   ├── test_game_ids.json
│   └── demo_game_id.json
│
├── data/
│   ├── raw/
│   │   └── valorant_pro_matches_full_data/
│   ├── bronze/
│   ├── silver/
│   │   └── round_team_level.parquet
│   └── gold/
│       ├── round_team_features.parquet
│       ├── feature_engineered_dataset.parquet
│       └── demo_df.parquet
│
├── frontend/
│   └── streamlit_app.py
│
├── infra/
│   ├── docker-compose.yml
│   ├── kafka/
│   │   ├── docker-compose.yml
│   │   └── topic-init.sh
│   ├── cassandra/
│   │   └── docker-compose.yml
│   ├── spark/
│   │   └── docker-compose.cluster.yml
│   ├── serving/
│   │   ├── docker-compose.yml
│   │   ├── Dockerfile
│   │   └── README.md
│   ├── airflow/
│   │   ├── docker-compose.yml
│   │   └── README.md
│   └── monitoring/
│
├── notebooks/
│   ├── eda.ipynb
│   ├── eda2.ipynb
│   ├── preprocessing.ipynb
│   ├── build_featues.ipynb
│   ├── train_models.ipynb
│   ├── stream.ipynb
│   └── report_extraction.ipynb
│
├── src/
│   ├── batch/
│   │   ├── download_dataset.py
│   │   ├── extract_sqlite.py
│   │   ├── pre_process.py
│   │   ├── build_features.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── run_batch_pipeline.py
│   │
│   ├── common/
│   │   ├── config.py
│   │   ├── io_parquet.py
│   │   ├── logging.py
│   │   ├── metrics.py
│   │   ├── schemas.py
│   │   └── time.py
│   │
│   ├── serving/
│   │   ├── api.py
│   │   ├── cassandra_client.py
│   │   ├── explain.py
│   │   └── schemas.py
│   │
│   └── streaming/
│       ├── prepare_demo.py
│       ├── producer.py
│       ├── inference.py
│       └── kafka_stream_test.py
│
├── tests/
├── README.md
├── RUN_DEMO.md
├── requirements.txt
├── Makefile
├── kafka.md
├── spark.md
├── python_commands.md
├── system_requirements.txt
└── runtime.txt
```

---

## Dataset

The project uses the Kaggle dataset:

```text
visualize25/valorant-pro-matches-full-data
```

The raw dataset is stored as a SQLite database and contains professional Valorant match data. The main tables used are:

```text
Matches
Games
Game_Rounds
Game_Scoreboard
```

The key preprocessing challenge is that round-level information is stored in a nested `RoundHistory` field. This is parsed and flattened so that each row represents a single round. The data is then converted into a team-perspective format.

---

## Data Representation

The final modelling dataset is built at round-team level.

```text
One actual round
    -> Team 1 perspective row
    -> Team 2 perspective row
```

This means each round is represented twice, once from each team’s perspective.

The target variable is:

```text
Target = 1 if the team eventually wins the map
Target = 0 if the team eventually loses the map
```

This structure allows the model to estimate a team’s probability of winning the map based on the current match state.

---

## Feature Engineering

The deployed model uses the following real-time compatible features:

```text
ScoreDiff
Round
EconomyAdv
EconomyRatio
BuyAdvantage
BuyAdvRatio
TeamMapBias
PrevRoundWin
```

These features were selected because they represent information available during or before the current round. Future match outcome information is not used as model input.

### Feature Meaning

| Feature | Meaning |
|---|---|
| `ScoreDiff` | Current team score minus opponent score |
| `Round` | Current round number |
| `EconomyAdv` | Team economy minus opponent economy |
| `EconomyRatio` | Relative economy strength |
| `BuyAdvantage` | Difference in buy strength |
| `BuyAdvRatio` | Relative buy strength |
| `TeamMapBias` | Team map strength compared with opponent |
| `PrevRoundWin` | Whether the team won the previous round |

---

## Machine Learning Models

The batch layer trains and compares:

```text
Logistic Regression
Random Forest
XGBoost
```

Although ensemble models are useful for offline comparison, Logistic Regression is selected for streaming deployment because it provides:

```text
Fast inference
Stable probability progression
Direct probability output
Interpretable coefficients
Low deployment complexity
```

This makes it suitable for real-time inference and dashboard explanation.

---

## Saved Artifacts

The main saved artifacts are stored in `artifacts/`.

| File | Purpose |
|---|---|
| `winprob_pipeline.joblib` | Final Scikit-learn pipeline used for inference |
| `feature_cols.json` | Feature order used by training and streaming inference |
| `model_metadata.json` | Model information and reproducibility metadata |
| `model_comparison.csv` | Offline model comparison results |
| `test_game_ids.json` | Held-out GameIDs used for demo/testing |
| `demo_game_id.json` | Current selected demo GameID |

The streaming layer loads the saved model pipeline and feature schema rather than recreating transformations manually.

---

## Data Layers

| Layer | Description |
|---|---|
| `data/raw/` | Original SQLite dataset |
| `data/bronze/` | Reserved for extracted raw-stage data |
| `data/silver/` | Cleaned round-level dataset |
| `data/gold/` | Feature-engineered model-ready dataset and demo data |

Important files:

```text
data/silver/round_team_level.parquet
data/gold/round_team_features.parquet
data/gold/demo_df.parquet
```

---

## Main Services and Ports

| Service | Address | Purpose |
|---|---|---|
| Kafka | `localhost:29092` | Message broker for streamed match events |
| Cassandra | `localhost:9042` | Stores live prediction rows |
| FastAPI | `http://localhost:8000` | API layer |
| FastAPI Swagger | `http://localhost:8000/docs` | API testing page |
| Streamlit | `http://localhost:8501` | Dashboard |

The containerized serving stack publishes FastAPI and Streamlit on localhost
only. The API joins the existing Kafka and Cassandra networks; Streamlit calls
the API by service name. The API and standalone producer publish to Kafka by
service name. Model artifacts and source features are mounted read only, while
the `thesis-serving_replay` volume stores prepared demo output.

---

## API Endpoints

The FastAPI service exposes the following endpoints:

```text
GET  /health
GET  /ready
GET  /match/current/{game_id}
GET  /match/history/{game_id}
GET  /match/explain/{game_id}?team_id={team_id}
POST /match/custom
GET  /demo/test-games
POST /demo/start
```

The Swagger UI is available at:

```text
http://localhost:8000/docs
```

---

## Basic Setup

From the project root:

```bash
cd ~/thesis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or 3.11 is recommended.

---

## Running the Demo

Detailed commands are provided in:

```text
RUN_DEMO.md
```

For the Docker serving path, start Kafka and Cassandra, then the existing Spark
inference stack, and run from the repository root:

```bash
docker compose -f infra/serving/docker-compose.yml build
docker compose -f infra/serving/docker-compose.yml up -d api dashboard
docker compose -f infra/serving/docker-compose.yml ps
docker compose -f infra/serving/docker-compose.yml logs -f api dashboard
```

The dashboard's Start Simulation button prepares and publishes a held-out game
through the API. To replay that prepared game separately, run:

```bash
docker compose -f infra/serving/docker-compose.yml --profile producer run --rm producer
```

Stop only the serving stack with `docker compose -f infra/serving/docker-compose.yml down`.
Do not use `-v` if replay output should be retained. Starting either serving
container does not start a replay or train a model. Avoid running the host API
or dashboard simultaneously on ports 8000 and 8501.

The normal startup order is:

```text
1. Start Kafka
2. Start Cassandra
3. Clear old Cassandra prediction rows if needed
4. Prepare demo match
5. Start Spark Structured Streaming inference
6. Start FastAPI
7. Start Streamlit dashboard
8. Start producer manually or from dashboard/API
```

---

## Quick Demo Commands

### Start Spark inference

```bash
cd ~/thesis
source .venv/bin/activate

spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,com.datastax.spark:spark-cassandra-connector_2.12:3.5.1 \
  src/streaming/inference.py
```

### Start FastAPI

```bash
cd ~/thesis
source .venv/bin/activate

python -m uvicorn src.serving.api:app --reload --host 0.0.0.0 --port 8000
```

### Start Streamlit

```bash
cd ~/thesis
source .venv/bin/activate

streamlit run frontend/streamlit_app.py
```

### Start producer manually

```bash
cd ~/thesis
source .venv/bin/activate

python src/streaming/producer.py
```

or:

```bash
python -m src.streaming.producer
```

---

## Cassandra Commands

Open Cassandra shell:

```bash
docker exec -it thesis-cassandra cqlsh
```

Use the project keyspace:

```sql
USE thesis;
```

Check prediction rows:

```sql
SELECT * FROM live_predictions LIMIT 10;
```

Check selected columns for one game:

```sql
SELECT round, team, score_diff, economy_adv, win_probability, target
FROM thesis.live_predictions
WHERE game_id = '31453';
```

Clear previous prediction rows before a fresh demo:

```sql
TRUNCATE live_predictions;
```

---

## Batch Pipeline Commands

The project includes batch scripts for preprocessing, feature engineering, and model training.

From the project root:

```bash
cd ~/thesis
source .venv/bin/activate
```

Run preprocessing:

```bash
python -m src.batch.pre_process
```

Run feature engineering:

```bash
python -m src.batch.build_features
```

Run model training:

```bash
python -m src.batch.train
```

Run the full batch pipeline, if configured:

```bash
python -m src.batch.run_batch_pipeline
```

---

## Streaming Pipeline Commands

Prepare a demo match:

```bash
python -m src.streaming.prepare_demo
```

Run Spark inference:

```bash
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,com.datastax.spark:spark-cassandra-connector_2.12:3.5.1 \
  src/streaming/inference.py
```

Run producer:

```bash
python -m src.streaming.producer
```

---

## Dashboard-Based Demo

The dashboard/API can start the producer simulation through the demo endpoint, but Spark inference should already be running first.

Demo endpoints:

```text
GET  /demo/test-games
POST /demo/start
```

Example request:

```bash
curl -X POST "http://localhost:8000/demo/start" \
  -H "Content-Type: application/json" \
  -d '{"game_id": "31453", "delay": 1.0}'
```

Replace `31453` with a valid GameID from the test-games endpoint or from `artifacts/demo_game_id.json`.

---

## Common Issues

### Spark shows an empty batch

This usually means Spark started before any new Kafka messages were sent. Keep Spark running and start the producer after Spark is ready.

### Dashboard shows no data

Cassandra may not contain prediction rows for the selected GameID. Run the producer and check Cassandra.

### API returns game not found

The selected game may not have been streamed yet. Check the active demo GameID:

```bash
cat artifacts/demo_game_id.json
```

### Old predictions appear in dashboard

Clear Cassandra before a fresh demo:

```sql
TRUNCATE live_predictions;
```

### Kafka topic is missing

Create the topic manually:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --create \
  --topic valorant_stream \
  --bootstrap-server localhost:29092 \
  --partitions 1 \
  --replication-factor 1
```

---

## Submission Notes

The submitted archive includes:

```text
Source code
Processed data
Model artifacts
Notebooks
Infrastructure configuration
Documentation
```

The following folders may be excluded because they are local runtime files or large generated directories:

```text
.git/
.venv/
infra/spark/spark/
__pycache__/
.ipynb_checkpoints/
spark-warehouse/
checkpoints/
metastore_db/
```

The `infra/spark/spark/` folder holds a local Spark installation and can be
recreated. The Dockerfile, Compose file, dependency pins, and cluster runbook
under `infra/spark/` are project source files.

The `data/` folder is included because it contains processed and demo data needed to inspect and run the project.

## Containerized batch demo

Airflow 3.1.6 with LocalExecutor and PostgreSQL 16.8 runs the manually
triggered GameID 2241 DAG. Its UI is at `http://localhost:8082`; Spark Master
remains on port 8080. Copy `infra/airflow/.env.example` to the ignored
`infra/airflow/.env` and replace its placeholder secrets. Then run from the
repository root:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml build
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml up -d postgres init scheduler dag-processor api-server
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec scheduler airflow dags unpause valorant_batch_demo
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec scheduler airflow dags trigger valorant_batch_demo
```

The sample run was verified with 34 Silver and 34 Gold rows, matching unique
team-round keys, and the required feature columns. The local SQLite input is
read only; outputs and task logs persist in named volumes. Full historical
Silver/Gold processing has a separate explicit command in the Airflow runbook.
Training and research tuning remain opt-in and were not run as part of this
container stack. For logs and safe shutdown:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml logs -f scheduler dag-processor api-server
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml down
```

The `down` command preserves database, output, and log volumes. Host Python
execution options above remain available. A unified Makefile is planned but
has not yet been implemented.

---

## Git History

The `.git` directory may be excluded from the submitted archive to reduce file size. Commit history can be checked through the GitHub repository if provided.

```text
GitHub repository: [PASTE GITHUB LINK HERE]
Submitted branch: dev
```

A separate `GIT_INFO.txt` file may also be included with the latest commit hash and recent commits.

---

## Project Status

The final project demonstrates:

```text
Batch preprocessing and feature engineering
Model training and comparison
Saved model artifacts
Kafka event streaming
Spark Structured Streaming inference
Cassandra prediction storage
FastAPI serving layer
Streamlit real-time dashboard
Logistic Regression-based explainability
```
