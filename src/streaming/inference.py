import joblib
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType
)

# --------------------------------------------------
# Create Spark session
# Added Cassandra host + port config
# --------------------------------------------------
spark = (
    SparkSession.builder
    .appName("WinProbStreaming")
    .config("spark.cassandra.connection.host", "localhost")
    .config("spark.cassandra.connection.port", "9042")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# --------------------------------------------------
# Define schema of incoming Kafka JSON messages
# --------------------------------------------------
schema = StructType([
    StructField("GameID", StringType(), True),
    StructField("Round", IntegerType(), True),
    StructField("Team", IntegerType(), True),
    StructField("Opponent", IntegerType(), True),
    StructField("ScoreDiff", IntegerType(), True),
    StructField("EconomyAdv", DoubleType(), True),
    StructField("EconomyRatio", DoubleType(), True),
    StructField("BuyAdvantage", IntegerType(), True),
    StructField("BuyAdvRatio", DoubleType(), True),
    StructField("PrevRoundWin", IntegerType(), True),
    StructField("TeamMapBias", DoubleType(), True),
    StructField("Target", IntegerType(), True)
])

# --------------------------------------------------
# Read stream from Kafka topic
# --------------------------------------------------
df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "localhost:29092")
    .option("subscribe", "valorant_stream")
    .option("startingOffsets", "latest")
    .load()
)

# --------------------------------------------------
# Convert Kafka binary value into JSON string
# --------------------------------------------------
json_df = df.selectExpr("CAST(value AS STRING) as json_value")

# --------------------------------------------------
# Parse JSON into structured columns
# --------------------------------------------------
parsed_df = json_df.select(
    from_json(col("json_value"), schema).alias("data")
).select("data.*")

# --------------------------------------------------
# Load trained ML pipeline
# --------------------------------------------------
model = joblib.load("artifacts/winprob_pipeline.joblib")

# --------------------------------------------------
# Final feature list used by the model
# Must match training order exactly
# --------------------------------------------------
feature_cols = [
    "ScoreDiff",
    "Round",
    "EconomyAdv",
    "EconomyRatio",
    "BuyAdvantage",
    "BuyAdvRatio",
    "PrevRoundWin",
    "TeamMapBias"
]

# --------------------------------------------------
# Process each micro-batch:
# 1. predict probabilities
# 2. print to console
# 3. write to Cassandra
# --------------------------------------------------
def predict_batch(batch_df, epoch_id):
    if batch_df.isEmpty():
        return

    pdf = batch_df.toPandas()

    # create model input
    X = pdf[feature_cols]

    # predict probability of Target = 1
    probs = model.predict_proba(X)[:, 1]
    pdf["WinProbability"] = probs.round(3)

    # add metadata for Cassandra
    pdf["model_version"] = "logreg_v1"
    pdf["processed_at"] = pd.Timestamp.utcnow()

    # ----------------------------------------------
    # Console output for live demo
    # ----------------------------------------------
    print("\n===== LIVE PREDICTIONS =====")

    for _, r in pdf.iterrows():
        print(
            f"Game {r['GameID']} | "
            f"R{int(r['Round'])} | "
            f"Team {int(r['Team'])} vs {int(r['Opponent'])} | "
            f"ScoreDiff {int(r['ScoreDiff'])} | "
            f"EconAdv {r['EconomyAdv']:.0f} | "
            f"BuyAdv {int(r['BuyAdvantage'])} | "
            f"PrevWin {int(r['PrevRoundWin'])} | "
            f"Prob {r['WinProbability']:.3f} | "
            f"Target {int(r['Target'])}"
        )

    # ----------------------------------------------
    # Keep only columns that match Cassandra table
    # ----------------------------------------------
    out_pdf = pdf[[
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
        "WinProbability",
        "Target",
        "model_version",
        "processed_at"
    ]].copy()

    # rename columns to match Cassandra table exactly
    out_pdf = out_pdf.rename(columns={
        "GameID": "game_id",
        "Round": "round",
        "Team": "team",
        "Opponent": "opponent",
        "ScoreDiff": "score_diff",
        "EconomyAdv": "economy_adv",
        "EconomyRatio": "economy_ratio",
        "BuyAdvantage": "buy_advantage",
        "BuyAdvRatio": "buy_adv_ratio",
        "PrevRoundWin": "prev_round_win",
        "TeamMapBias": "team_map_bias",
        "WinProbability": "win_probability",
        "Target": "target"
    })

    # convert back to Spark dataframe
    out_spark = spark.createDataFrame(out_pdf)

    # write predictions into Cassandra
    (
        out_spark.write
        .format("org.apache.spark.sql.cassandra")
        .mode("append")
        .options(keyspace="thesis", table="live_predictions")
        .save()
    )

# --------------------------------------------------
# Start streaming query
# --------------------------------------------------
query = (
    parsed_df.writeStream
    .foreachBatch(predict_batch)
    .outputMode("append")
    .start()
)

query.awaitTermination()