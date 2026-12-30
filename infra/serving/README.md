# Containerized serving and replay

Run commands from the repository root. This stack joins the existing `kafka_default` and `cassandra_default` networks. Start Kafka and Cassandra with their own Compose files first; keep Spark inference running separately. It does not start a replay automatically. Python images use 3.10.14 and pinned runtime dependencies. Spark, Java, notebooks, and training tools are absent.

```bash
docker compose -f infra/kafka/docker-compose.yml up -d
docker compose -f infra/cassandra/docker-compose.yml up -d
docker exec thesis-cassandra cqlsh -e 'SELECT release_version FROM system.local;'
docker compose -f infra/serving/docker-compose.yml build
docker compose -f infra/serving/docker-compose.yml up -d api dashboard
docker compose -f infra/serving/docker-compose.yml ps
```

Check `http://localhost:8000/health` for API liveness, `http://localhost:8000/ready` for Cassandra readiness, `http://localhost:8000/docs` for API documentation, and `http://localhost:8501` for the dashboard. The dashboard calls `http://api:8000` inside the serving network. The API and producer connect to Kafka at `kafka:9092`; the API connects to Cassandra at `cassandra:9042`. Host Python commands retain their localhost defaults.

The API mounts `artifacts/` and `data/gold/round_team_features.parquet` read only. A named `thesis-serving_replay` volume holds `demo_df.parquet` and `demo_game_id.json`; the dashboard and optional producer read it. The dashboard Start Simulation button calls `/demo/start`, which prepares the selected game and publishes from the API process. Run the standalone producer only after a replay has been prepared:

```bash
docker compose -f infra/serving/docker-compose.yml --profile producer run --rm producer
```

To inspect or stop only the new stack:

```bash
docker compose -f infra/serving/docker-compose.yml logs -f api dashboard
docker compose -f infra/serving/docker-compose.yml ps
docker compose -f infra/serving/docker-compose.yml down
```

The `down` command leaves Kafka, Cassandra, Spark, and their volumes in place. Do not add `-v` if replay output must persist. For a rebuild, use `docker compose -f infra/serving/docker-compose.yml up -d --build api dashboard`.

If the API is unhealthy, compare `/health` and `/ready`, then check `docker compose -f infra/serving/docker-compose.yml logs api` and the Cassandra CQL command above. API startup retries Cassandra for up to 120 seconds. If a host API or Streamlit process owns port 8000 or 8501, stop that duplicate before starting this stack. If predictions do not appear, check Spark submit logs, Kafka topic `valorant_stream`, and Cassandra `thesis.live_predictions` for the selected game ID. The current Spark cold start can spend substantial time resolving connector packages; bundling resolved connectors into the Spark image is a future optimization, outside this phase.
