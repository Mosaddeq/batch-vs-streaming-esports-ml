# Spark Dockerization development handoff

Branch: `dev`. Working directory: `/home/shadman/thesis`.

The Spark 3.5.1 master, two one-core workers, and client-mode inference driver
were built and run. The application registered with two executors. Existing
Kafka and Cassandra containers were started in place. The isolated two-event
smoke passed with both API predictions matching the eight-feature deployment
model to three decimals. See [the cluster runbook](infra/spark/README.cluster.md)
for commands, versions, networking, checkpoint handling, dashboards, and the
15-second first-run timeout. Raw smoke output is preserved locally in
`evidence/thesis-spark-smoke/` and excluded from Git.

Pending: full replay benchmark, restart/fault recovery, scalability tests,
and packaging connector JARs into the image for offline startup. None of
these are claimed as complete. The `feature/airflow-batch` branch remains separate. No remote push is planned
for this handoff.

## Phase 6 serving handoff

The modular [serving Compose stack](infra/serving/README.md) runs FastAPI and
Streamlit on localhost ports 8000 and 8501, plus an on-demand producer profile.
It joins the existing Kafka and Cassandra networks and uses read-only model and
source-data mounts with a dedicated writable replay volume. Host execution
commands in `RUN_DEMO.md` remain supported. Start and inspect it from the root:

```bash
docker compose -f infra/serving/docker-compose.yml build
docker compose -f infra/serving/docker-compose.yml up -d api dashboard
docker compose -f infra/serving/docker-compose.yml ps
docker compose -f infra/serving/docker-compose.yml logs -f api dashboard
```

Both containers passed health checks. `/health` reports API liveness and
`/ready` checks Cassandra. A held-out 44-event replay triggered through the
dashboard-to-API network yielded 44 Cassandra rows, and the standalone
producer yielded another 44. The API's history, current, custom, and explanation
responses passed checks. All 44 first-run predictions matched the deployed
eight-feature model at three decimal places. The dashboard was also manually
verified. No model, feature contract, Kafka partition, Cassandra schema,
checkpoint, or research evidence was changed for Phase 6.

Future maintenance: Streamlit 1.57 emits `use_container_width` deprecation
warnings; replace those calls in a separate UI maintenance change. Spark cold
starts spend time resolving connector packages; evaluate bundling resolved
connector dependencies in the Spark image later. The serving stack leaves
Kafka, Cassandra, Spark, volumes, and checkpoints under their own lifecycle.
