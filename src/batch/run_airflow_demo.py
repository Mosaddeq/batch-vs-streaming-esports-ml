"""Run the isolated one-game batch sample without downloading or training."""

import argparse
import re

import pandas as pd

from src.batch import build_features
from src.batch.extract_sqlite import DEFAULT_DB, extract_sqlite
from src.batch.pre_process import SILVER_KEY, preprocess, validate_silver

GAME_ID = "2241"
DEMO = build_features.get_project_root() / "data/airflow_demo"
STAGES = ("check_sample_input", "build_silver", "validate_silver", "build_gold")


def check_sample_input():
    rounds = extract_sqlite(db_path=DEFAULT_DB, game_id=GAME_ID)
    if rounds is None or len(rounds) != 1 or rounds["RoundHistory"].isna().any():
        raise ValueError(f"Expected one round history for game {GAME_ID}")
    return rounds


def read_valid_silver(path):
    silver = pd.read_parquet(path)
    validate_silver(silver)
    if len(silver) != 34 or set(silver["GameID"]) != {GAME_ID}:
        raise ValueError(f"Expected 34 Silver rows for game {GAME_ID}")
    return silver


def build_gold(silver_path, gold_path):
    # Also guard direct CLI execution and manually cleared Gold tasks.
    silver = read_valid_silver(silver_path)
    build_features.main(silver_path=silver_path, db_path=DEFAULT_DB, output_path=gold_path)
    gold = pd.read_parquet(gold_path)
    required = {
        "ScoreDiff", "Round", "EconomyAdv", "EconomyRatio",
        "BuyAdvantage", "BuyAdvRatio", "TeamMapBias", "PrevRoundWin", "Target",
    }
    if missing := required.difference(gold.columns):
        raise ValueError(f"Gold missing required columns: {sorted(missing)}")
    if len(gold) != len(silver) or gold.duplicated(SILVER_KEY).any():
        raise ValueError("Gold has missing or duplicate team-round rows")
    if not gold.set_index(SILVER_KEY).index.sort_values().equals(
        silver.set_index(SILVER_KEY).index.sort_values()
    ):
        raise ValueError("Gold keys differ from Silver")
    if set(gold["Target"]) != {0, 1}:
        raise ValueError("Expected both winner and loser labels")
    print(f"Game {GAME_ID}: {len(silver)} Silver and {len(gold)} Gold rows, unique matching keys")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=STAGES)
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    root = DEMO
    if args.stage or args.run_id is not None:
        if not args.stage or not re.fullmatch(r"[A-Za-z0-9_.:+~-]+", args.run_id or ""):
            parser.error("provide a stage and a valid Airflow --run-id")
        if args.run_id in {".", ".."}:
            parser.error("invalid run directory")
        root = DEMO / "runs" / args.run_id

    silver = root / "silver/round_team_level.parquet"
    gold = root / "gold/round_team_features.parquet"
    if args.stage == "check_sample_input":
        check_sample_input()
    elif args.stage == "validate_silver":
        read_valid_silver(silver)
    else:
        if args.stage in (None, "build_silver"):
            preprocess(check_sample_input(), output_path=silver)
        if args.stage in (None, "build_gold"):
            build_gold(silver, gold)


if __name__ == "__main__":
    main()
