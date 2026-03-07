from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# create Spark session
spark = SparkSession.builder \
    .appName("KafkaStreamTest") \
    .getOrCreate()

# read stream from Kafka
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:29092") \
    .option("subscribe", "test-topic") \
    .option("startingOffsets", "latest") \
    .load()

# convert Kafka binary value to string
messages = df.selectExpr("CAST(value AS STRING)")

# print stream to console
query = messages.writeStream \
    .format("console") \
    .outputMode("append") \
    .start()

query.awaitTermination()
