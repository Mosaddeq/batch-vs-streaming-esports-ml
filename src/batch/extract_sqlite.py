from pathlib import Path
import sqlite3
import pandas as pd


def extract_sqlite():
    project_root = Path(__file__).resolve().parents[2]
    db_path = project_root / "data/raw/valorant_pro_matches_full_data/valorant.sqlite"

    if db_path.exists() is False:
        print("database not found, run download_dataset.py first")
        return None

    conn = sqlite3.connect(db_path)

    rounds_df = pd.read_sql("SELECT * FROM Game_Rounds", conn)

    print("finished extraction")
    #print(rounds_df.head())

    conn.close()

    return rounds_df


if __name__ == "__main__":
    extract_sqlite()