import joblib
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType
)

spark = SparkSession.builder \
    .appName("WinProbStreaming") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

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

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:29092") \
    .option("subscribe", "valorant_stream") \
    .option("startingOffsets", "latest") \
    .load()

json_df = df.selectExpr("CAST(value AS STRING) as json_value")

parsed_df = json_df.select(
    from_json(col("json_value"), schema).alias("data")
).select("data.*")

model = joblib.load("artifacts/winprob_pipeline.joblib")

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

def predict_batch(batch_df, epoch_id):
    if batch_df.isEmpty():
        return

    pdf = batch_df.toPandas()
    X = pdf[feature_cols]

    probs = model.predict_proba(X)[:, 1]
    pdf["WinProbability"] = probs
    pdf["WinProbability"] = pdf["WinProbability"].round(3)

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

query = parsed_df.writeStream \
    .foreachBatch(predict_batch) \
    .outputMode("append") \
    .start()

query.awaitTermination()