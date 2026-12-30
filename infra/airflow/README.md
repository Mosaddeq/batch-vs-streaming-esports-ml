# Airflow batch stack

This independent stack uses Airflow 3.1.6 on Python 3.10, LocalExecutor,
PostgreSQL 16.8 metadata storage, and the official Airflow 3.1.6 Python 3.10
constraint set. It starts no batch jobs automatically. The only DAG is a
manually triggered, one-game sample for GameID 2241. It does not download data,
train a model, or write deployed artifacts.

From the repository root, copy `infra/airflow/.env.example` to
`infra/airflow/.env`, replace both placeholder secrets with random values, and
restrict that file to your user. The `.env` file is ignored by Git. Then:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml config --quiet
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml build
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml up -d postgres init scheduler dag-processor api-server
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml ps
```

Open `http://localhost:8082` (or the localhost port in `.env`). Airflow's
SimpleAuthManager creates the local `admin` password on first startup. Read it
from the API container without printing it into shared logs:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec api-server cat /opt/airflow/home/simple_auth_manager_passwords.json.generated
```

Keep the password private. The generated file is in the persistent `airflow_home`
volume. The API server port is separate from Spark Master's 8080.

The DAG is created paused. Unpause it once, then trigger
`valorant_batch_demo` manually in the UI or with:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec scheduler airflow dags unpause valorant_batch_demo
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec scheduler airflow dags trigger valorant_batch_demo
```

It has `schedule=None`, so unpausing does not schedule automatic runs.

Its tasks are `check_sample_input → build_silver → validate_silver → build_gold`.
The local `data/raw/valorant_pro_matches_full_data/valorant.sqlite` file is
mounted read only. Airflow writes run-specific Silver and Gold Parquet under
`/opt/airflow/project/data/airflow_demo/runs/<run_id>/` in the persistent
`thesis-airflow_sample_outputs` volume. Logs and PostgreSQL data have separate
named volumes. The DAG's `BATCH_PYTHON` defaults to `.venv/bin/python` for host
use and is set to `/usr/local/bin/python` in the container.

Full historical data processing is an explicit command and writes to a
different volume. It excludes training:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml run --rm --no-deps scheduler python -m src.batch.run_data_processing --output-root /opt/airflow/project/data/batch_runs/full
```

Run model training or research tuning separately only after selecting an
isolated artifact destination; the existing full batch runner writes deployed
artifacts and is intentionally outside the Airflow stack.

Logs, health, and shutdown:

```bash
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml logs -f scheduler dag-processor api-server
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml exec scheduler airflow dags list-import-errors
docker compose --env-file infra/airflow/.env -f infra/airflow/docker-compose.yml down
```

`down` leaves the named output, log, and database volumes intact. For a failed
sample run, inspect the task log in the UI or persistent logs, check PostgreSQL
health, confirm the read-only SQLite file is mounted, then check the selected
run ID directory. Local host scripts remain available with `.venv/bin/python`
from the repository root; `python -m src.batch.run_airflow_demo` runs the sample
outside Airflow. The separate commands are suitable for future `airflow-up`,
`airflow-down`, `batch-sample`, and `batch-full` Makefile targets.

Phase 7 validation: one manually triggered sample run succeeded with 34 Silver
and 34 Gold rows, zero duplicate `(GameID, Round, Team)` keys, matching keys,
and all required deployed feature columns. An initial run failed before task
execution because the scheduler's execution API URL pointed to its own
localhost; the stack now points it to `api-server:8080` and waits for API
health. The failed run remains in Airflow metadata for diagnosis.
