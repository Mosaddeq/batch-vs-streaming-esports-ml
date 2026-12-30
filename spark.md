# Spark Setup (WSL) – Thesis Pipeline

For the Dockerized Spark 3.5.1 standalone master, two workers, and client-mode
streaming submission, see [the cluster runbook](infra/spark/README.cluster.md).
This page documents the existing host-based Spark workflow.

This document explains how Apache Spark was installed and connected to Kafka for the MSc Thesis project.

Architecture used in this project:

Producer → Kafka (Docker) → Spark Structured Streaming (WSL) → Console / Storage

Spark runs on the WSL host.  
Kafka runs inside Docker.

---

# 1. Navigate to Thesis Directory

Move to the thesis project root.

```bash
cd ~/thesis
```

---

# 2. Install Java (Required for Spark)

Spark requires Java.

```bash
sudo apt update
sudo apt install openjdk-11-jdk -y
```

Verify installation:

```bash
java -version
```

Expected output should show Java 11.

---

# 3. Create Spark Infrastructure Folder

Spark is stored inside the infrastructure directory.

```bash
cd ~/thesis
mkdir -p infra/spark
cd infra/spark
```

---

# 4. Download Spark

Spark 3.5.1 is downloaded from the Apache archive.

```bash
wget https://archive.apache.org/dist/spark/spark-3.5.1/spark-3.5.1-bin-hadoop3.tgz
```

---

# 5. Extract Spark

```bash
tar -xvzf spark-3.5.1-bin-hadoop3.tgz
```

---

# 6. Rename Extracted Folder

Rename the folder for a cleaner structure.

```bash
mv spark-3.5.1-bin-hadoop3 spark
```

Final structure:

```
thesis
 └── infra
      └── spark
           ├── spark
           └── spark-3.5.1-bin-hadoop3.tgz
```

---

# 7. Add Spark to PATH

Since this environment uses zsh, update `.zshrc`.

```bash
nano ~/.zshrc
```

Add these lines at the bottom:

```bash
# Spark
export SPARK_HOME=$HOME/thesis/infra/spark/spark
export PATH=$PATH:$SPARK_HOME/bin
```

Reload configuration:

```bash
source ~/.zshrc
```

Verify Spark path:

```bash
echo $SPARK_HOME
```

Expected output:

```
/home/shadman/thesis/infra/spark/spark
```

---

# 8. Test Spark Installation

Run Spark shell:

```bash
spark-shell
```

You should see something like:

```
Spark context Web UI available at http://localhost:4040
```

Exit Spark shell:

```
:quit
```

---

# 9. Create Streaming Source Folder

Streaming scripts are stored in `src/streaming`.

```bash
cd ~/thesis
mkdir -p src/streaming
cd src/streaming
```

---

# 10. Create Spark Streaming Test Script

Create a Python file.

```bash
nano kafka_stream_test.py
```

Paste the following code:

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("KafkaStreamTest") \
    .getOrCreate()

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:29092") \
    .option("subscribe", "test-topic") \
    .option("startingOffsets", "latest") \
    .load()

messages = df.selectExpr("CAST(value AS STRING)")

query = messages.writeStream \
    .format("console") \
    .outputMode("append") \
    .start()

query.awaitTermination()
```

---

# 11. Run Spark with Kafka Connector

Spark requires the Kafka connector package.

Run from thesis root:

```bash
cd ~/thesis
```

Start Spark streaming job:

```bash
spark-submit \
--packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
src/streaming/kafka_stream_test.py
```

Spark will wait for incoming Kafka messages.

---

# 12. Enter Kafka Container

Kafka runs inside Docker.

```bash
docker exec -it thesis-kafka bash
```

---

# 13. Check Existing Topics

```bash
/opt/kafka/bin/kafka-topics.sh --list --bootstrap-server localhost:9092
```

---

# 14. Create Test Topic

```bash
/opt/kafka/bin/kafka-topics.sh \
--create \
--topic test-topic \
--bootstrap-server localhost:9092 \
--partitions 1 \
--replication-factor 1
```

Verify topic creation:

```bash
/opt/kafka/bin/kafka-topics.sh \
--list \
--bootstrap-server localhost:9092
```

---

# 15. Send Test Messages

Start Kafka console producer:

```bash
/opt/kafka/bin/kafka-console-producer.sh \
--topic test-topic \
--bootstrap-server localhost:9092
```

Type messages:

```
hello
valorant
streaming test
```

Spark should print these messages in the console.

---

# 16. Daily Startup Workflow

Start Kafka:

```bash
cd ~/thesis/infra/kafka
docker compose up -d
```

Run Spark streaming job:

```bash
cd ~/thesis

spark-submit \
--packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
src/streaming/kafka_stream_test.py
```

---


