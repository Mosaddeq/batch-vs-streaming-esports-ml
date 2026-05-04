import json
import numpy as np
import pandas as pd
from pathlib import Path


GOLD_PATH = Path("data/gold/round_team_features.parquet")
TEST_IDS_PATH = Path("artifacts/test_game_ids.json")
DEMO_ID_PATH = Path("artifacts/demo_game_id.json")
DEMO_DF_PATH = Path("data/gold/demo_df.parquet")


def prepare_demo(game_id: str | None = None) -> str:
    print("preparing demo game...")

    gold_df = pd.read_parquet(GOLD_PATH)
    gold_df["GameID"] = gold_df["GameID"].astype(str)

    with open(TEST_IDS_PATH, "r") as f:
        test_game_ids = json.load(f)

    test_game_ids = [str(gid) for gid in test_game_ids]

    gold_ids_set = set(gold_df["GameID"].unique())
    valid_ids = [gid for gid in test_game_ids if gid in gold_ids_set]

    print("valid test games:", len(valid_ids))

    if not valid_ids:
        raise ValueError("No valid test GameIDs found in gold dataset.")

    if game_id is not None:
        game_id = str(game_id)

        if game_id not in valid_ids:
            raise ValueError(f"GameID {game_id} is not a valid test game.")

        demo_game_id = game_id
    else:
        demo_game_id = str(np.random.choice(valid_ids))

    print("selected game:", demo_game_id)

    with open(DEMO_ID_PATH, "w") as f:
        json.dump({"demo_game_id": demo_game_id}, f, indent=4)

    demo_df = gold_df[gold_df["GameID"] == demo_game_id].copy()
    demo_df = demo_df.sort_values(["Round", "Team"])

    demo_df.to_parquet(DEMO_DF_PATH, index=False)

    print("rows:", len(demo_df))
    print("rounds:", demo_df["Round"].nunique())
    print("done.")

    return demo_game_id


if __name__ == "__main__":
    prepare_demo()