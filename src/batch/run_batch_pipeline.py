from __future__ import annotations

import time
from pathlib import Path

from src.batch import pre_process
from src.batch import build_features
from src.batch import train


# ------------------------------------------------------------
# RUN BATCH PIPELINE
# ------------------------------------------------------------
# goal:
# - run full batch workflow in correct order
# - preprocess raw data → silver
# - build features → gold
# - train models → artifacts
#
# run with:
# python -m src.batch.run_batch_pipeline
# ------------------------------------------------------------


def get_project_root() -> Path:
    """Return thesis project root."""
    return Path(__file__).resolve().parents[2]


def print_stage(stage: str) -> None:
    print("\n" + "=" * 60)
    print(stage)
    print("=" * 60)


def run_stage(stage_name: str, func) -> None:
    print_stage(stage_name)

    start = time.time()
    func()
    elapsed = time.time() - start

    print(f"\n{stage_name} completed in {elapsed:.2f} seconds.")


def main() -> None:
    project_root = get_project_root()

    print("=" * 60)
    print("STARTING BATCH PIPELINE")
    print("=" * 60)
    print(f"project root: {project_root}")

    total_start = time.time()

    # --------------------------------------------------------
    # STEP 1: RAW → SILVER
    # --------------------------------------------------------
    run_stage(
        "STEP 1: PREPROCESS DATA (RAW → SILVER)",
        pre_process.main,
    )

    # --------------------------------------------------------
    # STEP 2: SILVER → GOLD
    # --------------------------------------------------------
    run_stage(
        "STEP 2: BUILD FEATURES (SILVER → GOLD)",
        build_features.main,
    )

    # --------------------------------------------------------
    # STEP 3: GOLD → MODEL
    # --------------------------------------------------------
    run_stage(
        "STEP 3: TRAIN MODELS (GOLD → ARTIFACTS)",
        train.main,
    )

    total_time = time.time() - total_start

    print("\n" + "=" * 60)
    print("BATCH PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"total time: {total_time:.2f} seconds")

    print("\nOutputs generated:")
    print("✔ data/silver/round_team_level.parquet")
    print("✔ data/gold/round_team_features.parquet")
    print("✔ artifacts/winprob_pipeline.joblib")
    print("✔ artifacts/feature_cols.json")
    print("✔ artifacts/model_metadata.json")
    print("✔ artifacts/model_comparison.csv")


if __name__ == "__main__":
    main()