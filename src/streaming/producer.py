import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from kafka import KafkaProducer


DEMO_DF_PATH = Path(os.getenv("REPLAY_OUTPUT_PATH", "data/gold/demo_df.parquet"))
TOPIC_NAME = os.getenv("KAFKA_TOPIC", "valorant_stream")
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")


FEATURE_COLS = [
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
    "Target",
]


def clean_value(val):
    if pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    return str(val)


def make_payload(row):
    return {column: clean_value(row[column]) for column in FEATURE_COLS}


def run_producer(delay: float = 1.0):
    print("starting producer...")

    demo_df = pd.read_parquet(DEMO_DF_PATH)
    demo_df = demo_df.sort_values(["Round", "Team"])

    print("rows loaded:", len(demo_df))

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print("sending match data...")

    for _, row in demo_df.iterrows():
        message = make_payload(row)

        producer.send(TOPIC_NAME, value=message)
        producer.flush()

        print(f"sent → round {message['Round']} | team {message['Team']}")

        time.sleep(delay)

    producer.close()
    print("done streaming match.")


if __name__ == "__main__":
    run_producer(delay=1.0)
