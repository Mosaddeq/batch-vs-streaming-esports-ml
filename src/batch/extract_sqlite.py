from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd


DEFAULT_DB = Path(__file__).resolve().parents[2] / "data/raw/valorant_pro_matches_full_data/valorant.sqlite"


def extract_sqlite(db_path=DEFAULT_DB, game_id=None):
    db_path = Path(db_path)
    if db_path.exists() is False:
        print("database not found, run download_dataset.py first")
        return None

    query = "SELECT * FROM Game_Rounds"
    params = ()
    if game_id is not None:
        query += " WHERE GameID = ?"
        params = (str(game_id),)

    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        rounds_df = pd.read_sql(query, conn, params=params)

    print("finished extraction")
    return rounds_df


if __name__ == "__main__":
    extract_sqlite()