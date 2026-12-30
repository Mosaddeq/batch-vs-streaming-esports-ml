"""Manual one-game batch demo for the local thesis checkout."""

from datetime import datetime, timezone
from pathlib import Path
import os

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.getenv("BATCH_PROJECT_ROOT", ROOT))
PYTHON = os.getenv("BATCH_PYTHON", ".venv/bin/python")


def stage(name):
    return BashOperator(
        task_id=name,
        cwd=str(PROJECT_ROOT),
        bash_command=f'exec {PYTHON} -m src.batch.run_airflow_demo {name} --run-id="$DEMO_RUN_ID"',
        env={"DEMO_RUN_ID": "{{ run_id }}"},
        append_env=True,
        do_xcom_push=False,
        skip_on_exit_code=None,
    )


with DAG(
    dag_id="valorant_batch_demo",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
) as dag:
    check_sample_input = stage("check_sample_input")
    build_silver = stage("build_silver")
    validate_silver = stage("validate_silver")
    build_gold = stage("build_gold")

    check_sample_input >> build_silver >> validate_silver >> build_gold
