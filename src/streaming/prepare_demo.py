import json
import numpy as np
import pandas as pd

print("preparing demo game...")

# load gold data
gold_df = pd.read_parquet("data/gold/round_team_features.parquet")

# fix type (IMPORTANT)
gold_df["GameID"] = gold_df["GameID"].astype(str)

# load test game ids
with open("artifacts/test_game_ids.json", "r") as f:
    test_game_ids = json.load(f)

# convert to string
test_game_ids = [str(gid) for gid in test_game_ids]

print("loaded gold df")

# build set ONCE (fast)
gold_ids_set = set(gold_df["GameID"].unique())
print("built gold id set")

# now filter
valid_ids = [gid for gid in test_game_ids if gid in gold_ids_set]
print("filtered valid ids")
print("valid ids:", len(valid_ids))

# pick ONE random game
demo_game_id = np.random.choice(valid_ids)

print("selected game:", demo_game_id)

# save game id
with open("artifacts/demo_game_id.json", "w") as f:
    json.dump({"demo_game_id": demo_game_id}, f)

# build demo_df
demo_df = gold_df[gold_df["GameID"] == demo_game_id].copy()
demo_df = demo_df.sort_values(["Round", "Team"])

# save demo_df (VERY IMPORTANT)
demo_df.to_parquet("data/gold/demo_df.parquet", index=False)

print("rows:", len(demo_df))
print("rounds:", demo_df["Round"].nunique())

print("done.")

