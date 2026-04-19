import json
import time
import pandas as pd
import numpy as np
from kafka import KafkaProducer

print("starting producer...")

# load demo match
demo_df = pd.read_parquet("data/gold/demo_df.parquet")

print("rows loaded:", len(demo_df))

# kafka producer
producer = KafkaProducer(
    bootstrap_servers="localhost:29092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

print("sending match data...")

feature_cols = [
    "GameID",
    "Round",
    "Team",
    "Opponent",
    "ScoreDiff",
    "EconomyAdv",
    "EconomyRatio",
    "BuyAdvantage",
    "BuyAdvRatio",
    "PrevRoundWin",
    "TeamMapBias",
    "Target"
]

for _, row in demo_df.iterrows():
    message = {}

    for col in feature_cols:
        val = row[col]

        if pd.isna(val):
            val = None
        elif isinstance(val, (int, np.integer)):
            val = int(val)
        elif isinstance(val, (float, np.floating)):
            val = float(val)
        else:
            val = str(val)

        message[col] = val

    producer.send("valorant_stream", value=message)
    producer.flush()

    print(f"sent → round {message['Round']} | team {message['Team']}")

    time.sleep(1)

print("done streaming match.")