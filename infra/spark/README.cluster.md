# Dockerized Spark standalone cluster

This portfolio extension runs Spark 3.5.1 (Scala 2.12, Java 11) with one
master, two workers, and a separate client-mode PySpark driver. Kafka 3.7.0
and Cassandra 5.0 remain in their existing containers. FastAPI and Streamlit
remain host services. The original host-based command in the project README
still works because `inference.py` keeps its `localhost` defaults.

## Runtime and resources

`Dockerfile.cluster` derives from
`apache/spark:3.5.1-scala2.12-java11-python3-ubuntu` and builds Python
3.10.14. The scoring libraries are pinned in
`streaming-runtime-requirements.txt`: scikit-learn 1.7.2, pandas 2.3.3,
numpy 2.2.6, joblib 1.5.3, and pyarrow 23.0.1. Spark resolves the existing
Kafka and Cassandra Scala 2.12 connectors at version 3.5.1 with `--packages`
and distributes their JARs to executors. Initial startup therefore requires
Maven access; resolved packages are not yet baked into the image.

Each worker advertises one core and 1 GiB to Spark and has a 1.5 GiB Docker
memory limit. The master has a 768 MiB Docker memory limit. Submission sets
`spark.cores.max=2`, `spark.executor.cores=1`, `spark.executor.memory=1g`,
and `--driver-memory 1g`. The driver uses root in this container so it can
write the Docker-managed checkpoint volume.

The master and workers share `spark-cluster`; workers and submission also join
the existing external `kafka_default` and `cassandra_default` networks. These
names must exist before Compose starts. Container clients use `kafka:9092`
and `cassandra:9042`; host clients retain `localhost:29092` and
`127.0.0.1:9042`. In client mode workers call back to `spark-submit:37071`
(driver RPC) and `spark-submit:37072` (block manager). The master endpoint is
`spark://spark-master:7077`.

## Start and stop

Run from the `dev` worktree root. In this WSL installation the Linux Docker
CLI is unavailable, so the commands use Docker Desktop's Windows executable:

```bash
cd /home/shadman/thesis-dev
DOCKER='/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe'

# Start the existing data containers in place; do not recreate them.
"$DOCKER" start thesis-kafka thesis-cassandra
"$DOCKER" compose -f infra/spark/docker-compose.cluster.yml build spark-master
"$DOCKER" compose -f infra/spark/docker-compose.cluster.yml up -d --no-build --scale spark-worker=2 spark-master spark-worker
"$DOCKER" compose -f infra/spark/docker-compose.cluster.yml --profile inference up -d --no-deps --no-build spark-submit

# Optional host API, in a separate terminal. Use a compatible Python 3.10.14 environment.
/home/shadman/thesis/.venv/bin/python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Verify `valorant_stream` exists before submitting. The Kafka topic has one
partition; do not change its partition count for a repeat of the recorded
smoke test. The API uses the existing `thesis.live_predictions` table.

Graceful shutdown preserves containers and Docker volumes:

```bash
cd /home/shadman/thesis-dev
DOCKER='/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe'
"$DOCKER" compose -f infra/spark/docker-compose.cluster.yml stop spark-submit
"$DOCKER" compose -f infra/spark/docker-compose.cluster.yml stop spark-worker spark-master
# Stop the host API with Ctrl-C in its terminal.
"$DOCKER" stop thesis-kafka thesis-cassandra
```

Do not run `docker compose down -v`. The submission service mounts the
repository read-only and uses the isolated named volume
`spark_spark_checkpoints` at `/opt/checkpoints/winprob-v1`. Keep the same
checkpoint path on restart. The container sets `WINPROB_MODEL_PATH` to the
existing eight-feature `artifacts/winprob_pipeline.joblib`; feature order is
read from the model. Host execution retains its existing defaults, with the
container-only addresses and checkpoint supplied through environment variables.

## Dashboards and validation

- Master UI: <http://localhost:8080>
- Running application UI: <http://localhost:4040/jobs/> and
  <http://localhost:4040/stages/>
- API health: <http://127.0.0.1:8000/health>

The isolated two-event smoke used held-out game 2241 and the existing gold
parquet. A 15-second first run timed out at the API, although both predictions
arrived later. A second run with a 60-second observation deadline observed
both within 1.6 and 2.4 seconds. Cassandra and the API returned probabilities
0.390 and 0.616, matching the mounted model to three decimals. Spark completed
16 tasks across executors (12 on executor 0, 4 on executor 1), with no failed
tasks. Kafka remained at one partition; Cassandra write stages 8 and 11 each
ran two overlapping tasks, one on each worker. Checkpoint offsets and commits
advanced through batch 4. Local raw smoke evidence is under
`evidence/thesis-spark-smoke/` and excluded from Git.

Kafka ingestion is limited by its one partition. `foreachBatch`, `toPandas`,
and scikit-learn scoring run on the driver; Spark ingestion and output writes
use worker tasks. Cassandra writes are not an exactly-once sink under failure.
The full replay benchmark, fault recovery tests, and scalability experiments
have not been run for this container deployment.
