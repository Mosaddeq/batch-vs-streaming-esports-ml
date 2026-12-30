"""Explicit full historical Silver and Gold processing without model training."""

import argparse
from pathlib import Path

from src.batch.extract_sqlite import DEFAULT_DB, extract_sqlite
from src.batch.pre_process import preprocess, validate_silver
from src.batch.build_features import main as build_gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-root", type=Path, default=Path("data/batch_runs/full"))
    args = parser.parse_args()
    silver = args.output_root / "silver/round_team_level.parquet"
    gold = args.output_root / "gold/round_team_features.parquet"
    rounds = extract_sqlite(db_path=args.db_path)
    if rounds is None:
        raise FileNotFoundError(args.db_path)
    validate_silver(preprocess(rounds, output_path=silver))
    build_gold(silver_path=silver, db_path=args.db_path, output_path=gold)
    print(f"Silver: {silver}\nGold: {gold}")


if __name__ == "__main__":
    main()
