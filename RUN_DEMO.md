# Running the Demo

This file explains how to run the real-time Valorant win probability prediction system.

The system flow is:

```text
Python Producer
    -> Kafka
    -> Spark Structured Streaming
    -> Saved ML Model
    -> Cassandra
    -> FastAPI
    -> Streamlit Dashboard
```

The producer can be started manually from the terminal, or triggered from the dashboard/API after Spark inference is already running.

---

## 1. Before Running

Open the project root:

```bash
cd ~/thesis
source .venv/bin/activate
```

Check Python environment:

```bash
python --version
which python
```

The project expects the virtual environment to be active before running Python scripts, FastAPI, Streamlit, or the producer.

---

## 2. Required Services

The full demo requires these services/components:

| Component | Required before demo? | Purpose |
|---|---:|---|
| Kafka | Yes | Receives streamed round events |
| Cassandra | Yes | Stores prediction output rows |
| Spark Structured Streaming | Yes | Reads Kafka and applies the model |
| FastAPI | Yes | Serves Cassandra data to the dashboard |
| Streamlit | Yes | Dashboard frontend |
| Producer | Last | Sends demo match events into Kafka |

Recommended order:

```text
1. Start Kafka
2. Start Cassandra
3. Clear old Cassandra rows if needed
4. Prepare demo match
5. Start Spark inference
6. Start FastAPI
7. Start Streamlit dashboard
8. Start producer manually or from dashboard/API
```

---

## 3. Start Kafka

Open a terminal:

```bash
cd ~/thesis/infra/kafka
docker compose up -d
docker ps
```

Check that the Kafka container is running.

List Kafka topics:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --list \
  --bootstrap-server localhost:29092
```

The main topic used by the project is:

```text
valorant_stream
```

If the topic does not exist, create it:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --create \
  --topic valorant_stream \
  --bootstrap-server localhost:29092 \
  --partitions 1 \
  --replication-factor 1
```

Check again:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --list \
  --bootstrap-server localhost:29092
```

---

## 4. Start Cassandra

If Cassandra is running through Docker, start it with:

```bash
cd ~/thesis/infra/cassandra
docker compose up -d
docker ps
```

Open Cassandra shell:

```bash
docker exec -it thesis-cassandra cqlsh
```

Use the project keyspace:

```sql
USE thesis;
```

Check whether the prediction table exists:

```sql
DESCRIBE TABLE live_predictions;
```

Check existing rows:

```sql
SELECT * FROM live_predictions LIMIT 10;
```

For a clean demo, clear old prediction rows:

```sql
TRUNCATE live_predictions;
```

Check row count:

```sql
SELECT COUNT(*) FROM live_predictions;
```

Exit Cassandra shell:

```sql
exit;
```

---

## 5. Cassandra Table Schema

The project expects a Cassandra keyspace called:

```text
thesis
```

and a table called:

```text
live_predictions
```

If the table needs to be recreated, open Cassandra:

```bash
docker exec -it thesis-cassandra cqlsh
```

Then run:

```sql
CREATE KEYSPACE IF NOT EXISTS thesis
WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

USE thesis;

CREATE TABLE IF NOT EXISTS live_predictions (
    game_id text,
    round int,
    team int,
    processed_at timestamp,
    opponent int,
    win_probability double,
    score_diff double,
    economy_adv double,
    economy_ratio double,
    buy_advantage double,
    buy_adv_ratio double,
    prev_round_win int,
    team_map_bias double,
    target int,
    model_version text,
    PRIMARY KEY ((game_id), round, team, processed_at)
) WITH CLUSTERING ORDER BY (round ASC, team ASC, processed_at DESC);
```

Exit:

```sql
exit;
```

---

## 6. Prepare Demo Match

The demo uses a held-out match from the test set and creates a prepared demo file.

Run:

```bash
cd ~/thesis
source .venv/bin/activate

python -m src.streaming.prepare_demo
```

Check the generated demo files:

```bash
cat artifacts/demo_game_id.json
ls -lh data/gold/demo_df.parquet
```

Expected files:

```text
artifacts/demo_game_id.json
data/gold/demo_df.parquet
```

The demo parquet contains the selected match in team-round format. Each round normally appears twice, once from each team’s perspective.

---
---

## Spark Installation Note

The submitted archive does not include the local Spark installation folder:

```text
infra/spark/
```

This folder was excluded because it contains downloaded Spark runtime binaries and makes the archive unnecessarily large. It is not project source code.

Spark must be installed separately before running `spark-submit`.

The project was tested with:

```text
Apache Spark 3.5.1
Java OpenJDK 11
```

A typical Spark setup is:

```bash
cd ~
wget https://archive.apache.org/dist/spark/spark-3.5.1/spark-3.5.1-bin-hadoop3.tgz
tar -xvzf spark-3.5.1-bin-hadoop3.tgz
mv spark-3.5.1-bin-hadoop3 spark
```

Add Spark to the shell path.

For zsh:

```bash
nano ~/.zshrc
```

Add:

```bash
export SPARK_HOME=$HOME/spark
export PATH=$PATH:$SPARK_HOME/bin
```

Reload:

```bash
source ~/.zshrc
spark-shell --version
```

For bash, add the same lines to `~/.bashrc` and run:

```bash
source ~/.bashrc
spark-shell --version
```

After Spark is installed, the demo can be started with the `spark-submit` command below.

## 7. Start Spark Streaming Inference

Open a new terminal and keep it running:

```bash
cd ~/thesis
source .venv/bin/activate

spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,com.datastax.spark:spark-cassandra-connector_2.12:3.5.1 \
  src/streaming/inference.py
```

This Spark job:

```text
1. Reads JSON events from Kafka topic valorant_stream
2. Parses the incoming round-level features
3. Loads the saved model pipeline from artifacts/
4. Generates win probability predictions
5. Writes prediction rows to Cassandra
```

Important note:

If Spark prints an empty first batch, that is normal. Spark is waiting for new Kafka messages. Keep this terminal running and start the producer later.

---

## 8. Start FastAPI

Open another terminal:

```bash
cd ~/thesis
source .venv/bin/activate

python -m uvicorn src.serving.api:app --reload --host 0.0.0.0 --port 8000
```

Check the API in a browser:

```text
http://localhost:8000/health
```

Swagger UI:

```text
http://localhost:8000/docs
```

Useful API endpoints:

```text
GET  /health
GET  /match/current/{game_id}
GET  /match/history/{game_id}
GET  /match/explain/{game_id}?team_id={team_id}
POST /match/custom
GET  /demo/test-games
POST /demo/start
```

The API reads prediction rows from Cassandra and serves them to the dashboard.

---

## 9. Start Streamlit Dashboard

Open another terminal:

```bash
cd ~/thesis
source .venv/bin/activate

streamlit run frontend/streamlit_app.py
```

Open the dashboard:

```text
http://localhost:8501
```

The dashboard reads data from FastAPI. It does not directly read Kafka or Spark.

---

# Option A: Run Producer Manually

Use this method when running the system from separate terminals.

Make sure Spark inference is already running before starting the producer.

Open a new terminal:

```bash
cd ~/thesis
source .venv/bin/activate

python src/streaming/producer.py
```

Alternative module command:

```bash
cd ~/thesis
source .venv/bin/activate

python -m src.streaming.producer
```

The producer sends round-level events into Kafka. Spark then consumes those events, applies the model, and writes the output to Cassandra.

Watch these places during the demo:

```text
Spark terminal      -> should show batches or processing progress
Cassandra           -> should receive new rows
FastAPI terminal    -> should show dashboard/API requests
Streamlit dashboard -> should update current match and history
```

---

# Option B: Start Producer from Dashboard or API

Use this option if the dashboard has a simulation start button, or if the API endpoint is used directly.

Important:

```text
Spark streaming inference must already be running before this option is used.
```

The API has demo endpoints:

```text
GET  /demo/test-games
POST /demo/start
```

Check available test games:

```bash
curl http://localhost:8000/demo/test-games
```

Start a demo game through the API:

```bash
curl -X POST "http://localhost:8000/demo/start" \
  -H "Content-Type: application/json" \
  -d '{"game_id": "31453", "delay": 1.0}'
```

Replace `31453` with a valid GameID from:

```bash
cat artifacts/demo_game_id.json
```

or from:

```text
http://localhost:8000/demo/test-games
```

The `delay` value controls the pause between emitted events.

Example:

```json
{
  "game_id": "31453",
  "delay": 1.0
}
```

---

## 10. Check Cassandra Output

Open Cassandra shell:

```bash
docker exec -it thesis-cassandra cqlsh
```

Use the keyspace:

```sql
USE thesis;
```

Check general rows:

```sql
SELECT * FROM live_predictions LIMIT 10;
```

Check selected columns:

```sql
SELECT round, team, score_diff, economy_adv, win_probability, target
FROM live_predictions
LIMIT 10;
```

Check rows for a specific GameID:

```sql
SELECT round, team, score_diff, economy_adv, win_probability, target
FROM thesis.live_predictions
WHERE game_id = '31453';
```

Replace `31453` with the active demo GameID.

Check active demo GameID:

```bash
cat artifacts/demo_game_id.json
```

For a fresh run, clear the prediction table:

```sql
TRUNCATE live_predictions;
```

Exit:

```sql
exit;
```

---

## 11. Recommended Terminal Layout

A clean demo usually uses five terminals.

```text
Terminal 1: Kafka and Cassandra checks
Terminal 2: Spark streaming inference
Terminal 3: FastAPI
Terminal 4: Streamlit dashboard
Terminal 5: Producer, if running manually
```

Recommended order:

```text
1. Start Kafka
2. Start Cassandra
3. Clear live_predictions if needed
4. Prepare demo match
5. Start Spark inference
6. Start FastAPI
7. Start Streamlit
8. Start producer
9. Watch dashboard update
```

---

## 12. Quick Full Demo Checklist

Run this checklist before demonstrating:

```text
Kafka container running
Cassandra container running
Cassandra keyspace thesis exists
Cassandra table live_predictions exists
Old live_predictions rows cleared if needed
Demo game prepared
Spark inference running
FastAPI running on port 8000
Streamlit running on port 8501
Producer started after Spark
Dashboard showing updates
```

---

## 13. Quick Commands Summary

Start Kafka:

```bash
cd ~/thesis/infra/kafka
docker compose up -d
```

Start Cassandra:

```bash
cd ~/thesis/infra/cassandra
docker compose up -d
```

Clear Cassandra predictions:

```bash
docker exec -it thesis-cassandra cqlsh
```

```sql
USE thesis;
TRUNCATE live_predictions;
exit;
```

Prepare demo:

```bash
cd ~/thesis
source .venv/bin/activate
python -m src.streaming.prepare_demo
```

Start Spark:

```bash
cd ~/thesis
source .venv/bin/activate

spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,com.datastax.spark:spark-cassandra-connector_2.12:3.5.1 \
  src/streaming/inference.py
```

Start API:

```bash
cd ~/thesis
source .venv/bin/activate

python -m uvicorn src.serving.api:app --reload --host 0.0.0.0 --port 8000
```

Start dashboard:

```bash
cd ~/thesis
source .venv/bin/activate

streamlit run frontend/streamlit_app.py
```

Start producer:

```bash
cd ~/thesis
source .venv/bin/activate

python src/streaming/producer.py
```

---

## 14. Troubleshooting

### Spark shows an empty batch

This is usually normal. Spark reads new Kafka messages after it starts. Keep Spark running and start the producer again.

### Dashboard shows no data

Cassandra may not have prediction rows for the selected game yet. Start the producer and check Cassandra.

### FastAPI returns game not found

The selected GameID has not been streamed yet, or the dashboard is using an old GameID. Check:

```bash
cat artifacts/demo_game_id.json
```

Then check Cassandra:

```sql
SELECT * FROM thesis.live_predictions LIMIT 10;
```

### Cassandra query shows old rows

Clear the table before a fresh demo:

```sql
USE thesis;
TRUNCATE live_predictions;
```

### Kafka topic is missing

Create the Kafka topic manually:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --create \
  --topic valorant_stream \
  --bootstrap-server localhost:29092 \
  --partitions 1 \
  --replication-factor 1
```

### Producer sends data but Spark does not show anything

Check that:

```text
Kafka is running
Spark was started before producer
Producer is sending to valorant_stream
Spark is subscribed to valorant_stream
Kafka bootstrap server is localhost:29092
```

List Kafka topics:

```bash
docker exec -it thesis-kafka /opt/kafka/bin/kafka-topics.sh \
  --list \
  --bootstrap-server localhost:29092
```

### Cassandra connection error

Check Cassandra container:

```bash
docker ps
```

Open CQL shell:

```bash
docker exec -it thesis-cassandra cqlsh
```

If the shell does not open, restart Cassandra:

```bash
cd ~/thesis/infra/cassandra
docker compose down
docker compose up -d
```

### Python import error

Make sure commands are run from the project root and virtual environment is active:

```bash
cd ~/thesis
source .venv/bin/activate
```

### Port already in use

If FastAPI port 8000 is already used, stop the old process or run on another port:

```bash
python -m uvicorn src.serving.api:app --reload --host 0.0.0.0 --port 8001
```

If Streamlit port 8501 is already used:

```bash
streamlit run frontend/streamlit_app.py --server.port 8502
```

---

## 15. Stop the Demo

Stop Spark, FastAPI, Streamlit, or producer:

```text
CTRL + C
```

Stop Kafka:

```bash
cd ~/thesis/infra/kafka
docker compose down
```

Stop Cassandra:

```bash
cd ~/thesis/infra/cassandra
docker compose down
```

Check remaining containers:

```bash
docker ps
```

---

## 16. Notes

The dashboard/API can start the producer simulation, but Spark inference must be running first. Kafka only transports the events. Spark is the component that applies the model and writes predictions to Cassandra.

For a clean demonstration, always clear the Cassandra `live_predictions` table before sending a new match.

```sql
USE thesis;
TRUNCATE live_predictions;
```

The intended demonstration sequence is:

```text
Start services
Start Spark inference
Start API and dashboard
Start producer
Observe live prediction updates
```